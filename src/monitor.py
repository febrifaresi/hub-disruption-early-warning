"""Production simulation: score months the model never saw and watch it age.

The model and its threshold are frozen as trained (train 2025-01..09, valid 2025-10..12).
For every month from Jan 2026 onwards (test + monitoring months) we report:
  - performance  : PR-AUC, ROC-AUC, Brier, misconnect base rate, calibration (mean p vs rate)
  - decision     : net saving per day at the frozen threshold
  - drift        : Population Stability Index of each feature against the training months
PSI < 0.10 stable, 0.10-0.25 watch, > 0.25 act (retrain / investigate).
Outputs: reports/monitor_monthly.csv, reports/monitor_psi.csv, data/gold/scores_monitor.parquet
"""
import pickle

import lightgbm as lgb
import numpy as np
import polars as pl
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from config import GOLD, MODELS, REPORTS
from decision import C_ACT, C_MISS, SAVE, value
from features import FEATURES, load


def psi(ref, cur, bins=10):
    ref, cur = ref[~np.isnan(ref)], cur[~np.isnan(cur)]
    if len(ref) == 0 or len(cur) == 0:
        return np.nan
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    r = np.histogram(ref, edges)[0] / len(ref); c = np.histogram(cur, edges)[0] / len(cur)
    r, c = np.clip(r, 1e-4, None), np.clip(c, 1e-4, None)
    return float(np.sum((c - r) * np.log(c / r)))


def main():
    with open(MODELS / "lightgbm.pkl", "rb") as f:
        art = pickle.load(f)
    gbm = lgb.Booster(model_str=art["booster"])
    ds = pl.read_csv(REPORTS / "decision_summary.csv")
    thr = float(ds.filter(pl.col("model") == "LightGBM (calibrated)")["threshold_from_valid"][0])
    thr_rule = float(ds.filter(pl.col("model") == "Controller rule (slack)")["threshold_from_valid"][0])

    df = load()
    train = df.filter(pl.col("split") == "train")
    live = df.filter(pl.col("split").is_in(["test", "monitor"])).with_columns(
        pl.col("flight_date").dt.strftime("%Y-%m").alias("ym"))
    X = live.select(FEATURES).to_numpy().astype(np.float32)
    p = art["isotonic"].predict(gbm.predict(X, num_iteration=art["best_iteration"]))
    with open(MODELS / "slack_rule.pkl", "rb") as f:
        rule = pickle.load(f)
    p_rule = rule.predict_proba(X[:, [FEATURES.index("naive_slack")]])[:, 1]
    live = live.with_columns(pl.Series("p_lgbm", p), pl.Series("p_rule", p_rule))
    live.select("in_id", "out_id", "flight_date", "ym", "split", "origin", "out_dest", "sched_gap",
                "dep_delay", "naive_slack", "misconnect", "p_lgbm", "p_rule").write_parquet(
        GOLD / "scores_monitor.parquet", compression="zstd")

    rows, prow = [], []
    Xtr = train.sample(n=min(500_000, train.height), seed=7).select(FEATURES).to_numpy().astype(float)
    for ym in sorted(live["ym"].unique()):
        m = live.filter(pl.col("ym") == ym)
        y, pm = m["misconnect"].to_numpy().astype(int), m["p_lgbm"].to_numpy()
        v = value(y, pm, thr)
        vr = value(y, m["p_rule"].to_numpy(), thr_rule)
        rows.append({"month": ym, "split": m["split"][0], "n": m.height, "base_rate": y.mean(),
                     "mean_p": pm.mean(), "pr_auc": average_precision_score(y, pm),
                     "roc_auc": roc_auc_score(y, pm), "brier": brier_score_loss(y, pm),
                     "precision": v["precision"], "recall": v["recall"],
                     "net_saving_per_day": v["net_saving"] / m["flight_date"].n_unique(),
                     "rule_pr_auc": average_precision_score(y, m["p_rule"].to_numpy()),
                     "rule_net_saving_per_day": vr["net_saving"] / m["flight_date"].n_unique()})
        Xm = m.select(FEATURES).to_numpy().astype(float)
        for j, f in enumerate(FEATURES):
            if f in ("dow",):  # calendar feature: shifts by design
                continue
            prow.append({"month": ym, "feature": f, "psi": psi(Xtr[:, j], Xm[:, j])})
    mon = pl.DataFrame(rows); mon.write_csv(REPORTS / "monitor_monthly.csv")
    ps = pl.DataFrame(prow); ps.write_csv(REPORTS / "monitor_psi.csv")
    print(f"frozen threshold {thr}  (costs miss={C_MISS}, act={C_ACT}, save={SAVE})")
    print(mon.with_columns(pl.col(pl.Float64).round(3)))
    print(ps.filter(pl.col("psi") > 0.1).sort("psi", descending=True).head(15))


if __name__ == "__main__":
    main()
