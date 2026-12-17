"""Export the small tables the Streamlit dashboard reads -> dashboard/data/

Keeps the dashboard light enough to deploy from GitHub (no raw data, all files < 25 MB).
Run after the pipeline:  python src/export_dashboard_data.py
"""
import json

import numpy as np
import polars as pl
from sklearn.calibration import calibration_curve
from sklearn.metrics import precision_recall_curve

from config import GOLD, REPORTS, ROOT
from decision import C_ACT, C_MISS, SAVE

OUT = ROOT / "dashboard" / "data"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    live = pl.read_parquet(GOLD / "scores_monitor.parquet")
    inb = pl.read_parquet(GOLD / "inbound.parquet", columns=["flight_id", "flight_no", "sched_arr", "actual_arr", "arr_delay", "diverted"])
    pairs = pl.read_parquet(GOLD / "connections.parquet", columns=["in_id", "out_id", "out_sched_dep"])
    out_no = pl.scan_parquet(ROOT / "data" / "silver" / "flights_*.parquet").filter(pl.col("carrier") == "DL").select(
        pl.col("flight_id").alias("out_id"), pl.col("flight_no").alias("out_flight_no")).collect()

    # 1. replay table: every connection with any real risk, plus every actual misconnect
    rep = (live.filter((pl.col("p_lgbm") >= 0.02) | (pl.col("p_rule") >= 0.02) | pl.col("misconnect"))
               .join(inb.rename({"flight_id": "in_id"}), on="in_id", how="left")
               .join(pairs, on=["in_id", "out_id"], how="left")
               .join(out_no, on="out_id", how="left")
               .select("flight_date", "origin", "flight_no", "sched_arr", "out_dest", "out_flight_no", "out_sched_dep",
                       "sched_gap", "dep_delay", "naive_slack", "arr_delay", "diverted",
                       pl.col("p_lgbm").cast(pl.Float32), pl.col("p_rule").cast(pl.Float32), "misconnect")
               .sort("flight_date", "sched_arr"))
    rep.write_parquet(OUT / "replay.parquet", compression="zstd", compression_level=19)

    # 2. daily totals over all connections (denominators the replay table does not carry)
    daily = live.group_by("flight_date").agg(pl.len().alias("connections"), pl.col("misconnect").sum().alias("misconnects"),
                                             pl.col("in_id").n_unique().alias("inbound_flights")).sort("flight_date")
    daily.write_parquet(OUT / "daily.parquet")

    # 3. score histograms for the what-if cost calculator (test months, 1000 bins per model)
    s = pl.read_parquet(GOLD / "scores.parquet").filter(pl.col("split") == "test")
    rows = []
    for col, name in {"p_slack_rule": "Controller rule", "p_logistic": "Logistic", "p_lgbm": "LightGBM"}.items():
        b = np.minimum((s[col].to_numpy() * 1000).astype(int), 999)
        y = s["misconnect"].to_numpy()
        pos = np.bincount(b, weights=y, minlength=1000); tot = np.bincount(b, minlength=1000)
        rows.append(pl.DataFrame({"model": name, "bin": np.arange(1000), "n": tot, "pos": pos}))
    pl.concat(rows).write_parquet(OUT / "score_hist.parquet")

    # 4. PR curves (thinned) and calibration points
    pr, cal = [], []
    grey = ((s["naive_slack"] > -15) & (s["naive_slack"] < 30)).to_numpy()
    for col, name in {"p_slack_rule": "Controller rule", "p_logistic": "Logistic", "p_lgbm": "LightGBM"}.items():
        for subset, mask in [("All test connections", np.ones(s.height, bool)), ("Grey zone", grey)]:
            p_, r_, _ = precision_recall_curve(s["misconnect"].to_numpy()[mask], s[col].to_numpy()[mask])
            idx = np.unique(np.linspace(0, len(p_) - 1, 300).astype(int))
            pr.append(pl.DataFrame({"model": name, "subset": subset, "precision": p_[idx], "recall": r_[idx]}))
        if col != "p_slack_rule":
            fr, mp = calibration_curve(s["misconnect"].to_numpy(), s[col].to_numpy(), n_bins=15, strategy="quantile")
            cal.append(pl.DataFrame({"model": name, "predicted": mp, "observed": fr}))
    pl.concat(pr).write_parquet(OUT / "pr_curves.parquet")
    pl.concat(cal).write_parquet(OUT / "calibration.parquet")

    # 5. report tables as-is
    for f in ["metrics", "decision_summary", "capacity", "sensitivity", "monitor_monthly", "monitor_psi", "feature_importance"]:
        pl.read_csv(REPORTS / f"{f}.csv").write_parquet(OUT / f"{f}.parquet")
    eda = json.loads((REPORTS / "eda_tables.json").read_text())
    thr = float(pl.read_csv(REPORTS / "decision_summary.csv").filter(pl.col("model") == "LightGBM (calibrated)")["threshold_from_valid"][0])
    meta = {"threshold": thr, "c_miss": C_MISS, "c_act": C_ACT, "save": SAVE,
            "test_days": int(s["flight_date"].n_unique()), "first_day": str(live["flight_date"].min()),
            "last_day": str(live["flight_date"].max()), "eda": eda,
            "n_inbound": pl.read_parquet(GOLD / "inbound.parquet", columns=["flight_id"]).height,
            "n_pairs": pl.read_parquet(GOLD / "connections.parquet", columns=["in_id"]).height}
    (OUT / "meta.json").write_text(json.dumps(meta, indent=2, default=float))
    for p in sorted(OUT.iterdir()):
        print(f"{p.name:28s} {p.stat().st_size/1e6:7.2f} MB")


if __name__ == "__main__":
    main()
