"""Train and evaluate misconnect models on a time split.

    train  2025-01 .. 2025-09   fit
    valid  2025-10 .. 2025-12   early stopping, calibration, threshold choice
    test   2026-01 .. 2026-06   reported once

Models: (1) schedule-only baseline = misconnect rate by scheduled-gap bucket in train,
(2) logistic regression on standardised features, (3) LightGBM; LightGBM is then
calibrated with isotonic regression on the validation months.
Outputs: models/*.pkl, reports/metrics.csv, data/gold/scores.parquet
"""
import json
import pickle

import lightgbm as lgb
import numpy as np
import polars as pl
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

from config import GOLD, MODELS, REPORTS
from features import FEATURES, LABEL, load


def metrics(y, p, name, split):
    order = np.argsort(-p)
    top = order[: max(1, int(0.05 * len(p)))]
    return {"model": name, "split": split, "n": len(y), "base_rate": float(y.mean()),
            "roc_auc": roc_auc_score(y, p), "pr_auc": average_precision_score(y, p),
            "brier": brier_score_loss(y, p),
            "precision_top5pct": float(y[top].mean()),
            "recall_top5pct": float(y[top].sum() / y.sum())}


def main():
    MODELS.mkdir(exist_ok=True)
    df = load()
    parts = {s: df.filter(pl.col("split") == s) for s in ["train", "valid", "test"]}
    X = {s: parts[s].select(FEATURES).to_numpy().astype(np.float32) for s in parts}
    y = {s: parts[s][LABEL].to_numpy().astype(int) for s in parts}
    rows, scores = [], {}

    # 1. schedule-only baseline
    gap_rate = (parts["train"].group_by((pl.col("sched_gap") // 15).alias("b"))
                .agg(pl.col(LABEL).mean().alias("rate")))
    for s in ["valid", "test"]:
        p = parts[s].with_columns((pl.col("sched_gap") // 15).alias("b")).join(gap_rate, on="b", how="left")["rate"].to_numpy()
        rows.append(metrics(y[s], p, "schedule_baseline", s)); scores[("schedule_baseline", s)] = p

    # 1b. controller's rule: slack after the inbound's departure delay (one-feature logistic)
    j = FEATURES.index("naive_slack")
    rule = LogisticRegression().fit(X["train"][:, [j]], y["train"])
    for s in ["valid", "test"]:
        p = rule.predict_proba(X[s][:, [j]])[:, 1]
        rows.append(metrics(y[s], p, "slack_rule", s)); scores[("slack_rule", s)] = p

    # 2. logistic regression
    lr = make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(),
                       LogisticRegression(max_iter=300, C=1.0))
    lr.fit(X["train"], y["train"])
    for s in ["valid", "test"]:
        p = lr.predict_proba(X[s])[:, 1]
        rows.append(metrics(y[s], p, "logistic", s)); scores[("logistic", s)] = p

    # 3. LightGBM
    params = dict(objective="binary", learning_rate=0.05, num_leaves=63, min_child_samples=200,
                  feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0,
                  verbose=-1, num_threads=2, seed=7)
    dtr = lgb.Dataset(X["train"], y["train"], feature_name=FEATURES)
    dva = lgb.Dataset(X["valid"], y["valid"], reference=dtr)
    gbm = lgb.train(params, dtr, num_boost_round=2000, valid_sets=[dva],
                    callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(0)])
    raw = {s: gbm.predict(X[s], num_iteration=gbm.best_iteration) for s in ["valid", "test"]}
    iso = IsotonicRegression(out_of_bounds="clip").fit(raw["valid"], y["valid"])
    for s in ["valid", "test"]:
        rows.append(metrics(y[s], raw[s], "lightgbm", s)); scores[("lightgbm", s)] = raw[s]
        p = iso.predict(raw[s])
        rows.append(metrics(y[s], p, "lightgbm_calibrated", s)); scores[("lightgbm_calibrated", s)] = p

    # grey zone: connections where the rule is unsure (slack -15..+30 min)
    for s in ["test"]:
        g = (parts[s]["naive_slack"].to_numpy() > -15) & (parts[s]["naive_slack"].to_numpy() < 30)
        for name in ["schedule_baseline", "slack_rule", "logistic", "lightgbm_calibrated"]:
            r = metrics(y[s][g], scores[(name, s)][g], name, "test_greyzone"); rows.append(r)
    m = pl.DataFrame(rows)
    m.write_csv(REPORTS / "metrics.csv")
    print(m.with_columns(pl.col(pl.Float64).round(4)))

    imp = pl.DataFrame({"feature": FEATURES, "gain": gbm.feature_importance("gain")}).sort("gain", descending=True)
    imp.write_csv(REPORTS / "feature_importance.csv")
    print(imp.head(12))

    with open(MODELS / "lightgbm.pkl", "wb") as f:
        pickle.dump({"booster": gbm.model_to_string(), "best_iteration": gbm.best_iteration,
                     "isotonic": iso, "features": FEATURES}, f)
    with open(MODELS / "slack_rule.pkl", "wb") as f:
        pickle.dump(rule, f)
    with open(MODELS / "logistic.pkl", "wb") as f:
        pickle.dump(lr, f)
    (REPORTS / "lightgbm_params.json").write_text(json.dumps({**params, "best_iteration": gbm.best_iteration}, indent=2))

    out = []
    for s in ["valid", "test"]:
        keep = parts[s].select("in_id", "out_id", "flight_date", "origin", "out_dest", "sched_gap",
                               "dep_delay", "naive_slack", LABEL)
        out.append(keep.with_columns(
            pl.Series("p_schedule", scores[("schedule_baseline", s)]),
            pl.Series("p_slack_rule", scores[("slack_rule", s)]),
            pl.Series("p_logistic", scores[("logistic", s)]),
            pl.Series("p_lgbm", scores[("lightgbm_calibrated", s)]),
            pl.lit(s).alias("split")))
    pl.concat(out).write_parquet(GOLD / "scores.parquet", compression="zstd")
    print("[ok] scores written")


if __name__ == "__main__":
    main()
