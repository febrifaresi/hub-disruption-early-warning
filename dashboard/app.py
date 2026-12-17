"""Hub Disruption Early Warning: Streamlit ops dashboard.

Run locally:   streamlit run dashboard/app.py
Data:          dashboard/data/ (exported by src/export_dashboard_data.py)
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

DATA = Path(__file__).parent / "data"
REPO_URL = "https://github.com/febrifaresi/hub-disruption-early-warning"
INK, INK2, GRID, NEUTRAL = "#191919", "#666666", "#e6e6e6", "#9c9c9c"
BLUE, ORANGE, YELLOW, RED, GREEN = "#257de0", "#f47230", "#f2a600", "#d03b3b", "#1e8a5a"
MODEL_COLOR = {"Controller rule": NEUTRAL, "Logistic": ORANGE, "LightGBM": BLUE}

st.set_page_config(page_title="Hub Disruption Early Warning", page_icon="✈️", layout="wide")


@st.cache_data
def load():
    t = {p.stem: pd.read_parquet(p) for p in DATA.glob("*.parquet")}
    t["meta"] = json.loads((DATA / "meta.json").read_text(encoding="utf-8"))
    for k in ("replay", "daily"):
        t[k]["flight_date"] = pd.to_datetime(t[k]["flight_date"]).dt.date
    return t


T = load()
META = T["meta"]
DS = T["decision_summary"].set_index("model")
THR = float(META["threshold"])
THR_RULE = float(DS.loc["Controller rule (slack)", "threshold_from_valid"])


def layout(fig, title=None, height=360, legend=True):
    fig.update_layout(template="plotly_white", height=height, margin=dict(l=10, r=10, t=50 if title else 20, b=10),
                      title=dict(text=title, x=0, font=dict(size=15, color=INK)) if title else None,
                      font=dict(color=INK, size=12), showlegend=legend,
                      legend=dict(orientation="h", y=-0.2, x=0), hoverlabel=dict(bgcolor="white"))
    fig.update_xaxes(gridcolor=GRID, zeroline=False)
    fig.update_yaxes(gridcolor=GRID, zeroline=False)
    return fig


def usd(x):
    return f"${x:,.0f}"


# ------------------------------------------------------------------ header
st.title("Hub Disruption Early Warning")
st.caption("Which connecting passengers will miss their onward flight, known at the moment the inbound flight takes off, "
           "and which ones should the transfer desk rebook now? Delta Air Lines at Atlanta as a public stand-in for a "
           "single-hub carrier such as Emirates at Dubai. "
           f"[Code and notebooks]({REPO_URL})")

c = st.columns(4)
mt = T["metrics"].set_index(["model", "split"])
c[0].metric("Connections modelled", f"{META['n_pairs']/1e6:.1f} M", help="Sampled Delta→Delta connections at ATL, 45–180 min scheduled gap")
c[1].metric("Warning time (median)", f"{META.get('lead_min', 97):.0f} min", help="From inbound wheels-off to scheduled arrival at ATL")
g_m = mt.loc[("lightgbm_calibrated", "test_greyzone"), "pr_auc"]; g_r = mt.loc[("slack_rule", "test_greyzone"), "pr_auc"]
c[2].metric("Grey-zone PR-AUC", f"{g_m:.2f}", f"{g_m/g_r:.1f}× the controller rule", help="Connections with slack between −15 and +30 min, test months Jan–Jun 2026")
lg, cr = DS.loc["LightGBM (calibrated)"], DS.loc["Controller rule (slack)"]
c[3].metric("Net saving vs rule", f"+{lg['net_saving']/cr['net_saving']-1:.0%}", f"+{int(lg['tp']-cr['tp']):,} misconnects caught",
            help="Test months, misconnect $300, proactive rebooking $40, 60% of cost avoided")

tab_ops, tab_cost, tab_model, tab_mon, tab_about = st.tabs(
    ["Ops replay", "Threshold & cost", "Model", "Monitoring", "Method"])

# ------------------------------------------------------------------ ops replay
with tab_ops:
    rep, daily = T["replay"], T["daily"].set_index("flight_date")
    worst = daily["misconnects"].idxmax()
    l, r = st.columns([1, 3])
    with l:
        day = st.date_input("Operating day", value=worst, min_value=daily.index.min(), max_value=daily.index.max(),
                            help="Test months Jan–Jun 2026 and monitoring months after that. Defaults to the most disrupted day.")
        thr = st.slider("Act when misconnect probability ≥", 0.05, 0.90, THR, 0.01, help=f"Default {THR:.2f}, set from costs on the validation months")
        st.caption(f"Controller rule shown at its own validated threshold ({THR_RULE:.2f} on the slack-only model).")
    d = rep[rep["flight_date"] == day].copy()
    if day not in daily.index:
        st.info("No data for this day.")
    else:
        tot = daily.loc[day]
        d["flag"] = d["p_lgbm"] >= thr
        d["rule_flag"] = d["p_rule"] >= THR_RULE
        caught, fa = int((d["flag"] & d["misconnect"]).sum()), int((d["flag"] & ~d["misconnect"]).sum())
        r_caught, r_fa = int((d["rule_flag"] & d["misconnect"]).sum()), int((d["rule_flag"] & ~d["misconnect"]).sum())
        with r:
            k = st.columns(5)
            k[0].metric("Inbound flights", f"{int(tot['inbound_flights']):,}")
            k[1].metric("Connections", f"{int(tot['connections']):,}")
            k[2].metric("Actual misconnects", f"{int(tot['misconnects']):,}", f"{tot['misconnects']/tot['connections']:.1%} of connections", delta_color="off")
            k[3].metric("Caught by model", f"{caught:,}", f"{caught - r_caught:+,} vs rule")
            k[4].metric("False alarms", f"{fa:,}", f"{fa - r_fa:+,} vs rule", delta_color="inverse")
        d["hour"] = pd.to_datetime(d["sched_arr"]).dt.hour
        h = d.groupby("hour").agg(miss=("misconnect", "sum"), caught=("misconnect", lambda s: int((s & d.loc[s.index, "flag"]).sum())),
                                  fa=("flag", lambda s: int((s & ~d.loc[s.index, "misconnect"]).sum()))).reset_index()
        fig = go.Figure()
        fig.add_bar(x=h["hour"], y=h["caught"], name="Misconnects caught", marker_color=BLUE)
        fig.add_bar(x=h["hour"], y=h["miss"] - h["caught"], name="Misconnects missed", marker_color="#a9cbf2")
        fig.add_scatter(x=h["hour"], y=h["fa"], name="False alarms", mode="lines+markers", line=dict(color=ORANGE, width=2))
        fig.update_layout(barmode="stack")
        fig.update_xaxes(title="Scheduled arrival hour at ATL", dtick=2)
        fig.update_yaxes(title="Connections")
        st.plotly_chart(layout(fig, f"How the day unfolded, {day:%a %d %b %Y}", 320), width="stretch")

        st.markdown("**Desk worklist**: connections flagged by the model")
        show = st.radio("Show", ["Judgement calls (slack −15 to +30 min)", "All flagged"], horizontal=True,
                        help="Connections with very negative slack are obvious to everyone; the judgement calls are where the model adds value")
        w = d[d["flag"]]
        if show.startswith("Judgement"):
            w = w[(w["naive_slack"] > -15) & (w["naive_slack"] < 30)]
        w = w.sort_values(["p_lgbm"], ascending=False)
        view = pd.DataFrame({
            "Inbound": "DL" + w["flight_no"].astype(str) + " from " + w["origin"],
            "Sched. arr": pd.to_datetime(w["sched_arr"]).dt.strftime("%H:%M"),
            "Dep. delay": w["dep_delay"].round(0).astype("Int64"),
            "Onward": "DL" + w["out_flight_no"].astype("Int64").astype(str) + " to " + w["out_dest"],
            "Gap (min)": w["sched_gap"],
            "Slack (min)": w["naive_slack"].round(0).astype("Int64"),
            "Risk": (w["p_lgbm"] * 100).round(0).astype(int).astype(str) + "%",
            "Rule flags it": np.where(w["rule_flag"], "yes", "no"),
            "Outcome": np.where(w["misconnect"], "missed", "made it"),
        })
        st.dataframe(view, hide_index=True, width="stretch", height=380)
        st.caption("Outcome is what actually happened (hindsight, for evaluation only). Gap = scheduled connection time; "
                   "slack = gap − 35 min MCT − inbound departure delay.")

# ------------------------------------------------------------------ threshold & cost
with tab_cost:
    st.markdown("Set the costs; the rule is **act when p × share avoided × misconnect cost > action cost**. Numbers are for the test months (Jan–Jun 2026).")
    a, b, c3, d4 = st.columns(4)
    c_miss = a.number_input("Cost of a misconnect (USD)", 50, 2000, int(META["c_miss"]), 25)
    c_act = b.number_input("Cost of a proactive rebooking (USD)", 5, 500, int(META["c_act"]), 5)
    save = c3.slider("Share of misconnect cost avoided by acting early", 0.1, 1.0, float(META["save"]), 0.05)
    auto = c_act / (save * c_miss)
    d4.metric("Break-even probability", f"{auto:.2f}")
    hist = T["score_hist"]
    days = META["test_days"]
    rows, curves = [], []
    for name in ["Controller rule", "Logistic", "LightGBM"]:
        hh = hist[hist["model"] == name].sort_values("bin")
        n_ge = hh["n"][::-1].cumsum()[::-1].to_numpy(); p_ge = hh["pos"][::-1].cumsum()[::-1].to_numpy()
        thr_grid = hh["bin"].to_numpy() / 1000
        net = (p_ge * save * c_miss - n_ge * c_act) / days
        curves.append((name, thr_grid, net))
        i = min(int(np.ceil(auto * 1000)), 999)
        rows.append({"Model": name, "Flagged / day": n_ge[i] / days, "Misconnects caught / day": p_ge[i] / days,
                     "Precision": p_ge[i] / max(n_ge[i], 1), "Recall": p_ge[i] / hh["pos"].sum(), "Net saving / day": net[i]})
    tbl = pd.DataFrame(rows)
    st.dataframe(tbl.style.format({"Flagged / day": "{:,.0f}", "Misconnects caught / day": "{:,.0f}", "Precision": "{:.0%}",
                                   "Recall": "{:.0%}", "Net saving / day": "${:,.0f}"}), hide_index=True, width="stretch")
    fig = go.Figure()
    for name, x, y in curves:
        fig.add_scatter(x=x[10:960], y=y[10:960], name=name, mode="lines", line=dict(color=MODEL_COLOR[name], width=2.5))
    fig.add_vline(x=auto, line=dict(color=INK2, dash="dash", width=1))
    fig.update_xaxes(title="Act when probability ≥"); fig.update_yaxes(title="Net saving per day, USD", tickprefix="$")
    st.plotly_chart(layout(fig, "Net saving by threshold", 360), width="stretch")
    best = tbl.sort_values("Net saving / day", ascending=False).iloc[0]
    st.caption(f"At these costs the best model is **{best['Model']}** with {usd(best['Net saving / day'])} a day on this sample. "
               "Units are sampled connection options, not passengers; scale by connecting passengers per option for a real hub.")

# ------------------------------------------------------------------ model
with tab_model:
    l, r = st.columns(2)
    with l:
        subset = st.radio("Connections", ["All test connections", "Grey zone"], horizontal=True,
                          help="Grey zone = slack between −15 and +30 min, where the controller rule is weakest")
        pr = T["pr_curves"]; pr = pr[pr["subset"] == subset]
        fig = go.Figure()
        for name in ["Controller rule", "Logistic", "LightGBM"]:
            q = pr[pr["model"] == name]
            fig.add_scatter(x=q["recall"], y=q["precision"], name=name, mode="lines", line=dict(color=MODEL_COLOR[name], width=2.5))
        fig.update_xaxes(title="Recall", range=[0, 1]); fig.update_yaxes(title="Precision", range=[0, 1.02])
        st.plotly_chart(layout(fig, "Precision–recall, test months", 380), width="stretch")
    with r:
        cal = T["calibration"]
        fig = go.Figure()
        fig.add_scatter(x=[0.001, 1], y=[0.001, 1], mode="lines", line=dict(color=INK2, dash="dash", width=1), showlegend=False)
        for name in ["Logistic", "LightGBM"]:
            q = cal[cal["model"] == name]
            fig.add_scatter(x=q["predicted"], y=q["observed"], name=name, mode="lines+markers", line=dict(color=MODEL_COLOR[name], width=2.5))
        fig.update_xaxes(title="Predicted probability", type="log"); fig.update_yaxes(title="Observed rate", type="log")
        st.plotly_chart(layout(fig, "Calibration, test months (log scale)", 380), width="stretch")
    m = T["metrics"]
    names = {"schedule_baseline": "Schedule only", "slack_rule": "Controller rule", "logistic": "Logistic",
             "lightgbm": "LightGBM (raw)", "lightgbm_calibrated": "LightGBM (calibrated)"}
    m = m[m["split"].isin(["test", "test_greyzone"])].assign(model=lambda x: x["model"].map(names))
    st.dataframe(m[["split", "model", "n", "base_rate", "roc_auc", "pr_auc", "brier", "precision_top5pct", "recall_top5pct"]]
                 .style.format({"n": "{:,}", "base_rate": "{:.1%}", "roc_auc": "{:.3f}", "pr_auc": "{:.3f}", "brier": "{:.4f}",
                                "precision_top5pct": "{:.1%}", "recall_top5pct": "{:.1%}"}), hide_index=True, width="stretch")
    st.caption("Train Jan–Sep 2025 · validation Oct–Dec 2025 (early stopping, isotonic calibration, threshold) · test Jan–Jun 2026, reported once.")

# ------------------------------------------------------------------ monitoring
with tab_mon:
    mon = T["monitor_monthly"]
    st.markdown("The model and threshold are **frozen** as trained; every month after training is scored as if live.")
    l, r = st.columns(2)
    with l:
        fig = go.Figure()
        fig.add_scatter(x=mon["month"], y=mon["pr_auc"], name="LightGBM", mode="lines+markers", line=dict(color=BLUE, width=2.5))
        fig.add_scatter(x=mon["month"], y=mon["rule_pr_auc"], name="Controller rule", mode="lines+markers", line=dict(color=NEUTRAL, width=2.5))
        first_mon = mon.loc[mon["split"] == "monitor", "month"]
        if len(first_mon):
            fig.add_vrect(x0=first_mon.iloc[0], x1=mon["month"].iloc[-1], fillcolor=GRID, opacity=0.5, line_width=0,
                          annotation_text="monitoring", annotation_position="bottom left")
        fig.update_yaxes(title="PR-AUC")
        st.plotly_chart(layout(fig, "Quality by month", 340), width="stretch")
    with r:
        fig = go.Figure()
        fig.add_scatter(x=mon["month"], y=mon["base_rate"] * 100, name="Observed", mode="lines+markers", line=dict(color=INK, width=2.5))
        fig.add_scatter(x=mon["month"], y=mon["mean_p"] * 100, name="Predicted", mode="lines+markers", line=dict(color=BLUE, width=2.5, dash="dash"))
        fig.update_yaxes(title="Misconnect rate, %")
        st.plotly_chart(layout(fig, "Calibration by month", 340), width="stretch")
    psi = T["monitor_psi"].pivot(index="feature", columns="month", values="psi")
    psi = psi.loc[psi.max(axis=1).sort_values(ascending=False).index].head(12).iloc[::-1]
    fig = go.Figure(go.Heatmap(z=psi.values, x=psi.columns, y=psi.index, zmin=0, zmax=0.3,
                               colorscale=[[0, "#f4f8fd"], [0.33, "#a9cbf2"], [0.83, "#257de0"], [1, "#0b3f7a"]],
                               text=np.round(psi.values, 2), texttemplate="%{text}", colorbar=dict(title="PSI")))
    st.plotly_chart(layout(fig, "Input drift vs training months (PSI; >0.10 watch, >0.25 act)", 420, legend=False), width="stretch")
    mt_ = mon[["month", "split", "n", "base_rate", "mean_p", "pr_auc", "rule_pr_auc", "precision", "recall", "net_saving_per_day", "rule_net_saving_per_day"]].rename(columns={
        "month": "Month", "split": "Period", "n": "Connections", "base_rate": "Observed rate", "mean_p": "Predicted rate",
        "pr_auc": "PR-AUC", "rule_pr_auc": "PR-AUC (rule)", "precision": "Precision", "recall": "Recall",
        "net_saving_per_day": "Net saving / day", "rule_net_saving_per_day": "Net saving / day (rule)"})
    st.dataframe(mt_.style.format({"Connections": "{:,}", "Observed rate": "{:.1%}", "Predicted rate": "{:.1%}", "PR-AUC": "{:.3f}",
                                   "PR-AUC (rule)": "{:.3f}", "Precision": "{:.0%}", "Recall": "{:.0%}",
                                   "Net saving / day": "${:,.0f}", "Net saving / day (rule)": "${:,.0f}"}),
                 hide_index=True, width="stretch")

# ------------------------------------------------------------------ method
with tab_about:
    st.markdown(f"""
**Question.** At the moment an inbound flight takes off, which of its passengers' onward connections at the hub will fail, and which should the transfer desk rebook proactively?

**Data.** US DOT BTS Reporting Carrier On-Time Performance, every US domestic flight, Jan 2025 – latest month. Delta Air Lines at Atlanta (ATL) stands in for a single-hub carrier; no flight-level public data exists for Gulf carriers.

**Pipeline.** Bronze (monthly files as received) → silver (typed timestamps, overnight and time-zone handling, de-duplication, aircraft rotation by tail number, 8 data tests that fail the build) → gold (inbound flights with features at prediction time; sampled connections with the label).

**Prediction time.** Inbound wheels-off at the origin, a median of about 97 minutes before scheduled arrival. Only information available then is used: departure delay and taxi-out, the aircraft's previous leg, congestion buckets that closed before take-off, the outbound aircraft's delay only if it is already airborne, route history from training months.

**Label.** For each inbound flight, up to 8 Delta departures from ATL scheduled 45–180 min after its arrival are sampled. Misconnect = inbound diverted, or actual arrival + 35 min MCT later than the outbound's actual departure. Pairs with a cancelled flight are excluded.

**Models.** Schedule-only baseline, controller rule (slack after departure delay), logistic regression, LightGBM with isotonic calibration. Time split: train Jan–Sep 2025, validation Oct–Dec 2025, test Jan–Jun 2026, monitoring afterwards.

**Decision.** Act when p > action cost ÷ (share avoided × misconnect cost) = {THR:.2f} at $40 / (0.6 × $300); with a fixed desk, work the list by probability.

**Limitations.** Connections are sampled from the schedule, not booked itineraries; one MCT for the whole airport; domestic flights only; costs are assumptions (see the sensitivity table in the notebooks).
""")
