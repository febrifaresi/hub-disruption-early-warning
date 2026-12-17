"""Decision layer: turn misconnect probabilities into rebooking actions.

Cost assumptions (per connecting passenger; documented and varied in the sensitivity table):
  C_MISS   cost of a misconnect handled reactively: rebooking at the transfer desk,
           meal/hotel vouchers on late banks, care and goodwill.            default 300 USD
  C_ACT    cost of a proactive rebooking, paid whether or not it was needed: agent time,
           the seat held on the later flight, inconvenience if it was not needed. default 40 USD
  SAVE     share of the misconnect cost avoided when a real misconnect is rebooked early
           (seat on the best alternative, no queue, no hotel).                 default 0.6

Expected value of acting on a connection with probability p:  p*SAVE*C_MISS - C_ACT,
so act when p > C_ACT / (SAVE*C_MISS)  (= 0.22 at the defaults).
The threshold is picked on the validation months and reported on test.
Desk capacity: the desk can act on at most CAP connections per day; take the highest p first.
Units are sampled connections (K outbound options per inbound), not passengers.
"""
import numpy as np
import polars as pl

from config import GOLD, REPORTS

C_MISS, C_ACT, SAVE = 300.0, 40.0, 0.6
MODELS = {"p_slack_rule": "Controller rule (slack)", "p_logistic": "Logistic", "p_lgbm": "LightGBM (calibrated)"}


def value(y, p, thr, c_miss=C_MISS, c_act=C_ACT, save=SAVE):
    act = p >= thr
    tp = (act & (y == 1)).sum(); fp = (act & (y == 0)).sum()
    return {"flagged": int(act.sum()), "tp": int(tp), "fp": int(fp),
            "precision": tp / max(act.sum(), 1), "recall": tp / max(y.sum(), 1),
            "net_saving": tp * save * c_miss - act.sum() * c_act}


def curve(df, col):
    y = df["misconnect"].to_numpy(); p = df[col].to_numpy()
    rows = [{"threshold": t, **value(y, p, t)} for t in np.round(np.arange(0.02, 0.96, 0.02), 2)]
    return pl.DataFrame(rows).with_columns(pl.lit(col).alias("model"))


def capacity(df, col, cap):
    top = (df.with_columns(pl.col(col).rank("ordinal", descending=True).over("flight_date").alias("r"))
             .filter(pl.col("r") <= cap))
    v = value(top["misconnect"].to_numpy(), top[col].to_numpy(), -1)
    v["recall"] = top["misconnect"].sum() / df["misconnect"].sum()
    return v


def main():
    s = pl.read_parquet(GOLD / "scores.parquet")
    va, te = s.filter(pl.col("split") == "valid"), s.filter(pl.col("split") == "test")
    days = te["flight_date"].n_unique()
    theory = C_ACT / (SAVE * C_MISS)

    curves, summary = [], []
    for col, label in MODELS.items():
        cv = curve(va, col); curves.append(curve(te, col).with_columns(pl.lit("test").alias("split")))
        best = float(cv.sort("net_saving", descending=True)["threshold"][0])
        v = value(te["misconnect"].to_numpy(), te[col].to_numpy(), best)
        summary.append({"model": label, "threshold_from_valid": best, **v,
                        "net_saving_per_day": v["net_saving"] / days})
    curves = pl.concat(curves); curves.write_csv(REPORTS / "savings_curve.csv")
    summ = pl.DataFrame(summary); summ.write_csv(REPORTS / "decision_summary.csv")
    print(f"theoretical threshold {theory:.3f}; test days {days}")
    print(summ.with_columns(pl.col(pl.Float64).round(3)))

    cap_rows = []
    for cap in [50, 100, 200, 300, 500, 800]:
        for col, label in MODELS.items():
            cap_rows.append({"cap_per_day": cap, "model": label, **capacity(te, col, cap)})
    cap = pl.DataFrame(cap_rows); cap.write_csv(REPORTS / "capacity.csv")
    print(cap.filter(pl.col("cap_per_day").is_in([100, 300])).with_columns(pl.col(pl.Float64).round(3)))

    sens = []
    for c_miss in [150, 300, 600]:
        for c_act in [20, 40, 80]:
            for col, label in MODELS.items():
                y = te["misconnect"].to_numpy(); p = te[col].to_numpy()
                thr = c_act / (SAVE * c_miss)
                v = value(y, p, thr, c_miss, c_act)
                sens.append({"c_miss": c_miss, "c_act": c_act, "threshold": thr, "model": label,
                             "net_saving_per_day": v["net_saving"] / days, "precision": v["precision"]})
    pl.DataFrame(sens).write_csv(REPORTS / "sensitivity.csv")
    print("[ok] decision tables written")


if __name__ == "__main__":
    main()
