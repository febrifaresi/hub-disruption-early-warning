"""All figures for notebooks, dashboard and deck -> reports/figures/*.png, reports/eda_tables.json

Run after the pipeline:  python src/figures.py
"""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from sklearn.calibration import calibration_curve
from sklearn.metrics import precision_recall_curve

from config import GOLD, HUB, HUB_CARRIER, REPORTS, SILVER

FIG = REPORTS / "figures"
INK, INK2, GRID, NEUTRAL = "#191919", "#666666", "#e6e6e6", "#9c9c9c"
BLUE, ORANGE, GREEN, YELLOW, PINK = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"
MODEL_COLOR = {"Schedule only": "#c8c8c8", "Controller rule": NEUTRAL, "Logistic": ORANGE, "LightGBM": BLUE}
SRC = "Source: US DOT BTS On-Time Performance, Delta Air Lines at Atlanta (ATL). Connections are sampled, not booked itineraries."


def style(ax, title, subtitle=None, grid="y"):
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9, length=0)
    if grid:
        ax.grid(axis=grid, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_title(title, loc="left", fontsize=12, color=INK, pad=22 if subtitle else 10, fontweight="bold")
    if subtitle:
        ax.text(0, 1.02, subtitle, transform=ax.transAxes, fontsize=9, color=INK2)


def save(fig, name, source=SRC, y=-0.04):
    fig.text(0.01, y, source, fontsize=7.5, color=INK2)
    fig.savefig(FIG / name, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def flights():
    return pl.scan_parquet(SILVER / "flights_*.parquet").filter(pl.col("carrier") == HUB_CARRIER)


# ------------------------------------------------------------------ EDA
def fig_hour(tables):
    d = (flights().filter((pl.col("dest") == HUB) & ~pl.col("cancelled") & ~pl.col("diverted"))
         .group_by(pl.col("sched_arr").dt.hour().alias("h"))
         .agg((pl.col("arr_delay") >= 15).mean().alias("late"), pl.len().alias("n")).sort("h").collect()
         .filter(pl.col("n") > 1000))
    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.bar(d["h"], d["late"] * 100, width=0.75, color=BLUE)
    ax.set_xticks(range(6, 24, 2)); ax.set_xlabel("Scheduled arrival hour at ATL (local)", fontsize=9, color=INK2)
    ax.set_ylabel("Arrivals 15+ min late, %", fontsize=9, color=INK2)
    lo, hi = d.row(d["late"].arg_min(), named=True), d.row(d["late"].arg_max(), named=True)
    for r in (lo, hi):
        ax.text(r["h"], r["late"] * 100 + 0.6, f"{r['late']*100:.0f}%", ha="center", fontsize=8.5, color=INK)
    style(ax, "Delay builds up through the day", "Share of Delta arrivals into Atlanta at least 15 minutes late, Jan 2025 - latest month")
    save(fig, "eda_late_by_hour.png")
    tables["late_by_hour"] = {"min_hour": lo["h"], "min": lo["late"], "max_hour": hi["h"], "max": hi["late"]}


def fig_propagation(tables):
    d = (flights().filter(pl.col("prev_arr_delay").is_not_null() & ~pl.col("cancelled"))
         .with_columns(pl.col("prev_arr_delay").clip(-20, 180).alias("x"))
         .with_columns(((pl.col("x") // 10) * 10).alias("b"))
         .group_by("b").agg(pl.col("dep_delay").median().alias("med"), pl.col("dep_delay").quantile(0.75).alias("q75"),
                            pl.col("dep_delay").quantile(0.25).alias("q25"), pl.len().alias("n"))
         .sort("b").collect().filter(pl.col("n") > 300))
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.fill_between(d["b"], d["q25"], d["q75"], color=BLUE, alpha=0.15, linewidth=0, label="Middle 50% of flights")
    ax.plot(d["b"], d["med"], color=BLUE, linewidth=2, label="Median")
    ax.plot([0, 180], [0, 180], color=INK2, linewidth=1, linestyle=(0, (4, 3)))
    ax.text(118, 140, "delay passed on 1:1", fontsize=8, color=INK2, ha="right")
    ax.set_xlabel("Arrival delay of the aircraft's previous leg, min", fontsize=9, color=INK2)
    ax.set_ylabel("Departure delay of the next leg, min", fontsize=9, color=INK2)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    style(ax, "Late aircraft pass most of their delay to the next flight",
          "Same tail number, same day, all Delta legs; the scheduled turn absorbs only a few minutes", grid="both")
    save(fig, "eda_delay_propagation.png")
    r60 = d.filter(pl.col("b") == 60)["med"][0] if d.filter(pl.col("b") == 60).height else None
    tables["propagation"] = {"median_dep_delay_when_prev_60_late": r60}
    share = (flights().filter((pl.col("dest") == HUB) & (pl.col("arr_delay") >= 15))
             .select([pl.col(c).sum() for c in ["carrier_delay", "weather_delay", "nas_delay", "security_delay", "late_aircraft_delay"]])
             .collect())
    tot = sum(share.row(0))
    tables["cause_share"] = {c: v / tot for c, v in zip(share.columns, share.row(0))}


def fig_causes(tables):
    labels = {"late_aircraft_delay": "Late inbound aircraft", "carrier_delay": "Airline (crew, maintenance, ops)",
              "nas_delay": "Air traffic system", "weather_delay": "Extreme weather", "security_delay": "Security"}
    s = sorted(tables["cause_share"].items(), key=lambda kv: kv[1])
    fig, ax = plt.subplots(figsize=(8, 3.2))
    y = np.arange(len(s))
    ax.barh(y, [v * 100 for _, v in s], color=[BLUE if k == "late_aircraft_delay" else NEUTRAL for k, _ in s], height=0.6)
    for i, (_, v) in enumerate(s):
        ax.text(v * 100 + 0.8, i, f"{v*100:.0f}%", va="center", fontsize=9, color=INK)
    ax.set_yticks(y, [labels[k] for k, _ in s], fontsize=9, color=INK)
    ax.set_xlabel("Share of delay minutes on late Delta arrivals into ATL, %", fontsize=9, color=INK2)
    style(ax, "Where the delay minutes come from", "Airline-reported causes on arrivals 15+ min late", grid="x")
    save(fig, "eda_delay_causes.png")


def fig_gap_and_slack(tables):
    p = pl.read_parquet(GOLD / "connections.parquet", columns=["in_id", "sched_gap", "misconnect"])
    inb = pl.read_parquet(GOLD / "inbound.parquet", columns=["flight_id", "dep_delay", "flight_date"])
    p = p.join(inb.rename({"flight_id": "in_id"}), on="in_id")
    g = p.group_by((pl.col("sched_gap") // 15 * 15).alias("b")).agg(pl.col("misconnect").mean().alias("r"), pl.len().alias("n")).sort("b").filter(pl.col("n") > 5000)
    s = (p.with_columns((pl.col("sched_gap") - 35 - pl.col("dep_delay")).clip(-90, 150).alias("slack"))
          .group_by((pl.col("slack") // 5 * 5).alias("b")).agg(pl.col("misconnect").mean().alias("r"), pl.len().alias("n"))
          .sort("b").filter(pl.col("n") > 500))
    fig, axs = plt.subplots(1, 2, figsize=(11, 4), gridspec_kw={"wspace": 0.3})
    ax = axs[0]
    ax.bar(g["b"] + 7.5, g["r"] * 100, width=13, color=BLUE)
    for b, r in zip(g["b"], g["r"]):
        if b in (45, 165):
            ax.text(b + 7.5, r * 100 + 0.3, f"{r*100:.1f}%", ha="center", fontsize=8.5, color=INK)
    ax.set_xlabel("Scheduled connection time, min", fontsize=9, color=INK2); ax.set_ylabel("Misconnect rate, %", fontsize=9, color=INK2)
    style(ax, "Tight connections fail more", "Known from the schedule alone")
    ax = axs[1]
    ax.axvspan(-15, 30, color=YELLOW, alpha=0.15, linewidth=0)
    ax.text(7.5, 96, "grey zone", ha="center", fontsize=8.5, color=INK2)
    ax.plot(s["b"], s["r"] * 100, color=BLUE, linewidth=2)
    ax.set_xlabel("Slack after inbound departure delay, min\n(scheduled gap - 35 min MCT - departure delay)", fontsize=9, color=INK2)
    ax.set_ylabel("Misconnect rate, %", fontsize=9, color=INK2); ax.set_ylim(0, 100)
    style(ax, "Once the inbound departs, slack tells most of it", "The hard cases sit between -15 and +30 min", grid="both")
    save(fig, "eda_gap_and_slack.png", y=-0.08)
    tables["misconnect_by_gap"] = {int(b): r for b, r in zip(g["b"], g["r"])}
    grey = p.with_columns((pl.col("sched_gap") - 35 - pl.col("dep_delay")).alias("slack")).filter(pl.col("slack").is_between(-15, 30, closed="none"))
    tables["grey_zone"] = {"share_of_pairs": grey.height / p.height, "share_of_misconnects": grey["misconnect"].sum() / p["misconnect"].sum(),
                           "rate": grey["misconnect"].mean()}


def fig_monthly(tables):
    p = pl.read_parquet(GOLD / "connections.parquet", columns=["in_id", "misconnect"])
    inb = pl.read_parquet(GOLD / "inbound.parquet", columns=["flight_id", "flight_date", "late15", "diverted"])
    m = (p.join(inb.rename({"flight_id": "in_id"}), on="in_id")
          .group_by(pl.col("flight_date").dt.truncate("1mo").alias("m")).agg(pl.col("misconnect").mean().alias("r")).sort("m"))
    fig, ax = plt.subplots(figsize=(9, 3.6))
    x = np.arange(m.height)
    ax.plot(x, m["r"] * 100, color=BLUE, linewidth=2, marker="o", markersize=4)
    bounds = {"Train": ("2025-01", "2025-09"), "Valid": ("2025-10", "2025-12"), "Test": ("2026-01", "2026-06"), "Monitor": ("2026-07", "2026-12")}
    lab = [d.strftime("%Y-%m") for d in m["m"]]
    for name, (a, b) in bounds.items():
        idx = [i for i, l in enumerate(lab) if a <= l <= b]
        if not idx:
            continue
        if name in ("Valid", "Monitor"):
            ax.axvspan(idx[0] - 0.5, idx[-1] + 0.5, color=GRID, alpha=0.5, linewidth=0)
        ax.text((idx[0] + idx[-1]) / 2, ax.get_ylim()[1] if False else 0.3, name, ha="center", fontsize=8.5, color=INK2)
    ax.set_xticks(x[::2], [d.strftime("%b %y") for d in m["m"]][::2], fontsize=8.5)
    ax.set_ylim(0, max(m["r"]) * 100 * 1.2); ax.set_ylabel("Misconnect rate, %", fontsize=9, color=INK2)
    style(ax, "Misconnect risk swings with the season", "Monthly misconnect rate of sampled Delta connections at ATL, with the time split")
    save(fig, "eda_monthly_misconnect.png")
    tables["monthly"] = {d.strftime("%Y-%m"): r for d, r in zip(m["m"], m["r"])}


# ------------------------------------------------------------------ models
def fig_pr(tables):
    s = pl.read_parquet(GOLD / "scores.parquet").filter(pl.col("split") == "test")
    cols = {"Controller rule": "p_slack_rule", "Logistic": "p_logistic", "LightGBM": "p_lgbm"}
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"wspace": 0.25})
    for ax, (title, sub, mask) in zip(axs, [
            ("All test connections", "Jan - Jun 2026", np.ones(s.height, bool)),
            ("Grey zone only", "Slack between -15 and +30 min", ((s["naive_slack"] > -15) & (s["naive_slack"] < 30)).to_numpy())]):
        y = s["misconnect"].to_numpy()[mask]
        for name, c in cols.items():
            pr, rc, _ = precision_recall_curve(y, s[c].to_numpy()[mask])
            ax.plot(rc, pr, color=MODEL_COLOR[name], linewidth=2, label=name)
        ax.axhline(y.mean(), color=INK2, linewidth=1, linestyle=(0, (4, 3)))
        ax.text(0.98, y.mean() + 0.02, f"base rate {y.mean()*100:.1f}%", ha="right", fontsize=8, color=INK2)
        ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
        ax.set_xlabel("Recall (share of misconnects caught)", fontsize=9, color=INK2)
        ax.set_ylabel("Precision (share of flags that were real)", fontsize=9, color=INK2)
        style(ax, title, sub, grid="both")
    axs[0].legend(frameon=False, fontsize=8.5, loc="center left")
    save(fig, "model_pr_curves.png", y=-0.06)


def fig_calibration(tables):
    s = pl.read_parquet(GOLD / "scores.parquet").filter(pl.col("split") == "test")
    fig, ax = plt.subplots(figsize=(5.5, 4.6))
    ax.plot([0, 1], [0, 1], color=INK2, linewidth=1, linestyle=(0, (4, 3)))
    for name, c in {"Logistic": "p_logistic", "LightGBM": "p_lgbm"}.items():
        fr, mp = calibration_curve(s["misconnect"].to_numpy(), s[c].to_numpy(), n_bins=15, strategy="quantile")
        ax.plot(mp, fr, color=MODEL_COLOR[name], linewidth=2, marker="o", markersize=3.5, label=name)
    ax.set_xscale("symlog", linthresh=0.01); ax.set_yscale("symlog", linthresh=0.01)
    ax.set_xlabel("Predicted probability", fontsize=9, color=INK2); ax.set_ylabel("Observed misconnect rate", fontsize=9, color=INK2)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    style(ax, "Probabilities can be taken at face value", "Test months, 15 equal-size bins, log scale", grid="both")
    save(fig, "model_calibration.png", y=-0.06)


def fig_importance(tables):
    labels = {"naive_slack": "Slack after departure delay", "prev_arr_delay": "Inbound aircraft's previous leg delay",
              "taxi_out": "Taxi-out time at origin", "out_aircraft_delay_known": "Outbound aircraft delay (if airborne)",
              "hub_arr_delay_30m": "ATL arrival delays, last 30 min", "sched_gap": "Scheduled connection time",
              "out_sched_turn": "Outbound aircraft scheduled turn", "in_arr_hour": "Scheduled arrival hour",
              "hub_arrivals_30m": "ATL arrivals, last 30 min", "dep_delay": "Inbound departure delay",
              "orig_dep_delay_30m": "Origin departure delays, last 30 min", "out_dep_hour": "Outbound departure hour",
              "hist_origin_enroute_gain": "Route: typical time made up en route", "sched_block": "Scheduled block time",
              "out_aircraft_not_yet_airborne": "Outbound aircraft not yet airborne", "distance": "Distance"}
    imp = pl.read_csv(REPORTS / "feature_importance.csv").with_columns((pl.col("gain") / pl.col("gain").sum()).alias("share")).head(10)
    fig, ax = plt.subplots(figsize=(8, 4))
    y = np.arange(imp.height)[::-1]
    ax.barh(y, imp["share"] * 100, color=BLUE, height=0.6)
    for yi, v in zip(y, imp["share"]):
        ax.text(v * 100 + 0.5, yi, f"{v*100:.0f}%", va="center", fontsize=8.5, color=INK)
    ax.set_yticks(y, [labels.get(f, f) for f in imp["feature"]], fontsize=9, color=INK)
    ax.set_xlabel("Share of LightGBM split gain, %", fontsize=9, color=INK2)
    style(ax, "What the model looks at", "Top 10 features by gain; slack dominates, the rest sharpen the grey zone", grid="x")
    save(fig, "model_importance.png")


def fig_savings(tables):
    c = pl.read_csv(REPORTS / "savings_curve.csv")
    days = pl.read_parquet(GOLD / "scores.parquet").filter(pl.col("split") == "test")["flight_date"].n_unique()
    names = {"p_slack_rule": "Controller rule", "p_logistic": "Logistic", "p_lgbm": "LightGBM"}
    fig, ax = plt.subplots(figsize=(8, 4))
    for col, name in names.items():
        d = c.filter(pl.col("model") == col)
        ax.plot(d["threshold"], d["net_saving"] / days / 1000, color=MODEL_COLOR[name], linewidth=2, label=name)
    summ = pl.read_csv(REPORTS / "decision_summary.csv")
    thr = summ.filter(pl.col("model") == "LightGBM (calibrated)")["threshold_from_valid"][0]
    ax.axvline(thr, color=BLUE, linewidth=1, linestyle=(0, (4, 3)))
    ax.text(thr + 0.01, ax.get_ylim()[0] + 1, f"threshold {thr:.2f}\n(chosen on validation)", fontsize=8, color=INK2)
    ax.set_xlabel("Act when predicted misconnect probability is above", fontsize=9, color=INK2)
    ax.set_ylabel("Net saving per day, USD thousand", fontsize=9, color=INK2)
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")
    style(ax, "Net saving by threshold, test months",
          "Misconnect \\$300, proactive rebooking \\$40, 60% of misconnect cost avoided when acted on early")
    save(fig, "decision_savings_curve.png")


def fig_capacity(tables):
    c = pl.read_csv(REPORTS / "capacity.csv")
    names = {"Controller rule (slack)": "Controller rule", "Logistic": "Logistic", "LightGBM (calibrated)": "LightGBM"}
    fig, ax = plt.subplots(figsize=(8, 4))
    for m, name in names.items():
        d = c.filter(pl.col("model") == m).sort("cap_per_day")
        ax.plot(d["cap_per_day"], d["recall"] * 100, color=MODEL_COLOR[name], linewidth=2, marker="o", markersize=4, label=name)
    ax.set_xlabel("Connections the desk can act on per day", fontsize=9, color=INK2)
    ax.set_ylabel("Misconnects caught, %", fontsize=9, color=INK2)
    ax.legend(frameon=False, fontsize=8.5, loc="lower right")
    style(ax, "With a fixed desk, rank by probability", "Desk works the highest-risk connections first each day, test months")
    save(fig, "decision_capacity.png")


def fig_monitor(tables):
    m = pl.read_csv(REPORTS / "monitor_monthly.csv")
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.8), gridspec_kw={"wspace": 0.28})
    x = np.arange(m.height)
    import calendar
    lab = [calendar.month_abbr[int(s[5:])] + ("\n" + s[:4] if s.endswith("-01") or i == 0 else "") for i, s in enumerate(m["month"])]
    mon = (m["split"] == "monitor").to_numpy()
    ax = axs[0]
    ax.plot(x, m["pr_auc"], color=BLUE, linewidth=2, marker="o", markersize=4, label="LightGBM")
    if "rule_pr_auc" in m.columns:
        ax.plot(x, m["rule_pr_auc"], color=NEUTRAL, linewidth=2, marker="o", markersize=4, label="Controller rule")
    ax.set_ylim(0.6, 1.0); ax.set_ylabel("PR-AUC", fontsize=9, color=INK2)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left", ncol=2)
    style(ax, "Model quality by month", "Frozen model and rule, never retrained")
    ax = axs[1]
    ax.plot(x, m["base_rate"] * 100, color=INK, linewidth=2, marker="o", markersize=4, label="Observed")
    ax.plot(x, m["mean_p"] * 100, color=BLUE, linewidth=2, marker="o", markersize=4, linestyle=(0, (4, 2)), label="Predicted (mean p)")
    ax.set_ylabel("Misconnect rate, %", fontsize=9, color=INK2); ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    style(ax, "Calibration by month", "Predicted vs observed misconnect rate")
    for ax in axs:
        if mon.any():
            ax.axvspan(np.where(mon)[0][0] - 0.5, x[-1] + 0.5, color=GRID, alpha=0.5, linewidth=0)
            ax.text(np.where(mon)[0].mean(), ax.get_ylim()[0] + 0.02 * (ax.get_ylim()[1] - ax.get_ylim()[0]), "monitoring", ha="center", fontsize=8, color=INK2)
        ax.set_xticks(x, lab, fontsize=8.5)
    save(fig, "monitor_monthly.png", y=-0.06)


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    plt.rcParams["font.family"] = "DejaVu Sans"
    t = {}
    for f in [fig_hour, fig_propagation, fig_causes, fig_gap_and_slack, fig_monthly,
              fig_pr, fig_calibration, fig_importance, fig_savings, fig_capacity, fig_monitor]:
        f(t); print("[ok]", f.__name__)
    (REPORTS / "eda_tables.json").write_text(json.dumps(t, indent=2, default=float))
