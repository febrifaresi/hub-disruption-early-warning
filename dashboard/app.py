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
DECK_URL = REPO_URL + "/blob/main/deck/Hub%20Disruption%20Early%20Warning.pdf"
NOTEBOOKS_URL = REPO_URL + "/tree/main/notebooks"

NAVY, INK, INK2, MUTED, GRID, LINE = "#14213D", "#14213D", "#4A5568", "#6B7686", "#E8EDF3", "#DCE3EC"
BLUE, BLUE_LIGHT, ORANGE, NEUTRAL = "#257DE0", "#A9CBF2", "#F47230", "#9AA4B2"
GOOD, BAD = "#1E7B4F", "#B42318"
MODEL_COLOR = {"Controller rule": NEUTRAL, "Logistic": ORANGE, "LightGBM": BLUE}
FONT = "Inter, -apple-system, Segoe UI, Arial, sans-serif"

st.set_page_config(page_title="Hub Disruption Early Warning", page_icon="✈️", layout="wide")

# ------------------------------------------------------------------ style
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');
html, body, [class*="css"], .stMarkdown, .stText, p, li, label, input, textarea, button, [data-testid="stWidgetLabel"] {
  font-family: Inter, -apple-system, "Segoe UI", Arial, sans-serif !important;
}
.stApp { background: #F5F7FA; }
header[data-testid="stHeader"] { background: transparent; }
[data-testid="stMainBlockContainer"], .block-container { padding-top: 1.2rem; padding-bottom: 3rem; max-width: 1440px; }
footer { visibility: hidden; }

/* hero */
.hero { background: linear-gradient(120deg, #14213D 0%, #1B2F57 100%); border-radius: 18px; padding: 34px 40px 30px; margin-bottom: 18px; position: relative; overflow: hidden; }
.hero:before { content: ""; position: absolute; left: 0; top: 0; bottom: 0; width: 6px; background: #F47230; }
.hero .eyebrow { color: #F6A06B; font-size: 12px; font-weight: 600; letter-spacing: .12em; text-transform: uppercase; margin: 0 0 10px; }
.hero h1 { font-family: "Space Grotesk", Inter, sans-serif !important; color: #FBFBF8; font-size: 40px; font-weight: 600; line-height: 1.1; margin: 0 0 10px; padding: 0; letter-spacing: -0.01em; }
.hero .sub { color: #BFCCE0; font-size: 16px; line-height: 1.55; max-width: 980px; margin: 0 0 18px; }
.hero .links a { display: inline-block; color: #FBFBF8 !important; text-decoration: none; font-size: 13px; font-weight: 600; border: 1px solid #3A4E78; border-radius: 999px; padding: 6px 14px; margin: 0 8px 6px 0; }
.hero .links a:hover { background: #24395F; }
.hero-kpis { display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px; margin-top: 22px; }
.hk { background: rgba(255,255,255,0.06); border: 1px solid rgba(255,255,255,0.10); border-radius: 12px; padding: 14px 16px; }
.hk .l { color: #9FB0CC; font-size: 12px; font-weight: 600; letter-spacing: .06em; text-transform: uppercase; }
.hk .v { font-family: "Space Grotesk", Inter, sans-serif; color: #FBFBF8; font-size: 30px; font-weight: 600; line-height: 1.15; margin-top: 4px; }
.hk .n { color: #BFCCE0; font-size: 13px; margin-top: 2px; }
.hk .n b { color: #F6A06B; font-weight: 600; }

/* tabs */
.stTabs [data-baseweb="tab-list"] { gap: 4px; border-bottom: 1px solid #DCE3EC; }
.stTabs [data-baseweb="tab"] { height: 44px; padding: 0 18px; font-weight: 600; color: #4A5568; }
.stTabs [data-baseweb="tab"] p { font-size: 15px; font-weight: 600; }
.stTabs [aria-selected="true"] { color: #14213D; }
.stTabs [data-baseweb="tab-highlight"] { background-color: #257DE0; height: 3px; }

/* bordered containers as white cards */
[data-testid="stVerticalBlockBorderWrapper"] { background: #FFFFFF; border-color: #E2E8F0 !important; border-radius: 14px !important; }

/* KPI cards */
.kpis { display: grid; gap: 12px; margin: 4px 0 14px; }
.kpi { background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 14px; padding: 16px 18px; }
.kpi .l { color: #6B7686; font-size: 12px; font-weight: 600; letter-spacing: .06em; text-transform: uppercase; }
.kpi .v { font-family: "Space Grotesk", Inter, sans-serif; color: #14213D; font-size: 30px; font-weight: 600; line-height: 1.15; margin-top: 4px; }
.kpi .n { color: #4A5568; font-size: 13px; margin-top: 4px; line-height: 1.4; }
.kpi .good { color: #1E7B4F; font-weight: 600; }
.kpi .bad { color: #B42318; font-weight: 600; }
.kpi.accent { border-left: 4px solid #257DE0; }

/* section headings */
.sec { font-family: "Space Grotesk", Inter, sans-serif; color: #14213D; font-size: 18px; font-weight: 600; margin: 2px 0 2px; }
.secsub { color: #6B7686; font-size: 13px; margin: 0 0 8px; }
.note { color: #6B7686; font-size: 12.5px; line-height: 1.5; }
.pill { display: inline-block; font-size: 12px; font-weight: 600; padding: 3px 10px; border-radius: 999px; background: #EAF2FD; color: #1B65BA; margin-right: 6px; }

/* method cards */
.mcard { background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 14px; padding: 18px 20px; margin-bottom: 12px; }
.mcard h4 { font-family: "Space Grotesk", Inter, sans-serif; color: #14213D; font-size: 16px; margin: 0 0 6px; }
.mcard p { color: #4A5568; font-size: 14px; line-height: 1.55; margin: 0; }

.foot { color: #6B7686; font-size: 12px; text-align: center; margin-top: 28px; }
</style>
""", unsafe_allow_html=True)


# ------------------------------------------------------------------ data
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
MT = T["metrics"].set_index(["model", "split"])
THR = float(META["threshold"])
THR_RULE = float(DS.loc["Controller rule (slack)", "threshold_from_valid"])


def layout(fig, title=None, subtitle=None, height=360, legend=True):
    """Style a figure. The title is drawn as HTML above the chart (see chart()), so Plotly gets none."""
    fig.update_layout(
        template="plotly_white", height=height, paper_bgcolor="#FFFFFF", plot_bgcolor="#FFFFFF",
        margin=dict(l=8, r=8, t=12, b=8), title=None,
        font=dict(color=INK2, size=12, family=FONT), showlegend=legend,
        legend=dict(orientation="h", y=-0.2, x=0, font=dict(size=12)),
        hoverlabel=dict(bgcolor="white", font=dict(family=FONT, size=12)),
    )
    fig.update_xaxes(gridcolor=GRID, zeroline=False, linecolor=LINE, tickfont=dict(color=MUTED))
    fig.update_yaxes(gridcolor=GRID, zeroline=False, linecolor=LINE, tickfont=dict(color=MUTED))
    return fig


def chart(fig, title=None, subtitle=None, height=360, legend=True):
    if title:
        section(title, subtitle)
    st.plotly_chart(layout(fig, height=height, legend=legend), width="stretch", config={"displayModeBar": False})


def kpis(items, cols=None):
    cols = cols or len(items)
    html = "".join(f"<div class='kpi{' accent' if it.get('accent') else ''}'><div class='l'>{it['l']}</div>"
                   f"<div class='v'>{it['v']}</div><div class='n'>{it.get('n', '')}</div></div>" for it in items)
    st.markdown(f"<div class='kpis' style='grid-template-columns:repeat({cols},1fr)'>{html}</div>", unsafe_allow_html=True)


def signed(x, good_if_positive=True, unit=""):
    if x == 0:
        return f"same as rule{unit}"
    good = (x > 0) == good_if_positive
    return f"<span class='{'good' if good else 'bad'}'>{x:+,}{unit}</span> vs rule"


def section(title, sub=None):
    st.markdown(f"<div class='sec'>{title}</div>" + (f"<div class='secsub'>{sub}</div>" if sub else ""), unsafe_allow_html=True)


# ------------------------------------------------------------------ hero
g_m = MT.loc[("lightgbm_calibrated", "test_greyzone"), "pr_auc"]
g_r = MT.loc[("slack_rule", "test_greyzone"), "pr_auc"]
lg, cr = DS.loc["LightGBM (calibrated)"], DS.loc["Controller rule (slack)"]
st.markdown(f"""
<div class="hero">
  <div class="eyebrow">Operations decision support · Connecting-hub disruption</div>
  <h1>Hub Disruption Early Warning</h1>
  <p class="sub">Which connecting passengers will miss their onward flight, known the moment the inbound flight takes off,
  and which ones should the transfer desk rebook now. Delta Air Lines at Atlanta stands in for a single-hub carrier such as
  Emirates at Dubai or Etihad at Abu Dhabi.</p>
  <div class="links"><a href="{REPO_URL}" target="_blank">GitHub repository</a><a href="{NOTEBOOKS_URL}" target="_blank">Notebooks</a><a href="{DECK_URL}" target="_blank">Executive deck (PDF)</a></div>
  <div class="hero-kpis">
    <div class="hk"><div class="l">Connections modelled</div><div class="v">{META['n_pairs']/1e6:.1f} M</div><div class="n">from 12.9 M US flights, Jan 2025 – Oct 2026</div></div>
    <div class="hk"><div class="l">Warning time</div><div class="v">{META.get('lead_min', 97):.0f} min</div><div class="n">median, from inbound take-off to landing</div></div>
    <div class="hk"><div class="l">Grey-zone PR-AUC</div><div class="v">{g_m:.2f}</div><div class="n"><b>{g_m/g_r:.1f}×</b> the controller’s slack rule ({g_r:.2f})</div></div>
    <div class="hk"><div class="l">Net saving vs rule</div><div class="v">+{lg['net_saving']/cr['net_saving']-1:.0%}</div><div class="n"><b>+{int(lg['tp']-cr['tp']):,}</b> misconnects caught, <b>{int(lg['fp']-cr['fp']):,}</b> false alarms</div></div>
  </div>
</div>
""", unsafe_allow_html=True)

tab_ops, tab_cost, tab_model, tab_mon, tab_about = st.tabs(
    ["Ops replay", "Threshold & cost", "Model performance", "Monitoring", "Method"])

# ------------------------------------------------------------------ ops replay
with tab_ops:
    rep, daily = T["replay"], T["daily"].set_index("flight_date")
    worst = daily["misconnects"].idxmax()
    with st.container(border=True):
        c1, c2, c3 = st.columns([1.1, 1.4, 1.5], gap="large")
        day = c1.date_input("Operating day", value=worst, min_value=daily.index.min(), max_value=daily.index.max(),
                            help="Test months Jan–Jun 2026 and monitoring months Jul–Oct 2026. Opens on the most disrupted day.")
        thr = c2.slider("Act when misconnect probability is at least", 0.05, 0.90, THR, 0.01,
                        help=f"Default {THR:.2f}: the break-even point at $40 per proactive rebooking, $300 per misconnect, 60% avoided")
        c3.markdown(f"<div class='note' style='padding-top:6px'><span class='pill'>Model</span>calibrated LightGBM at your threshold<br>"
                    f"<span class='pill' style='background:#F1F3F6;color:#4A5568'>Rule</span>controller’s slack rule at its validated threshold ({THR_RULE:.2f})<br>"
                    f"Outcomes are hindsight, shown for evaluation.</div>", unsafe_allow_html=True)

    if day not in daily.index:
        st.info("No data for this day.")
    else:
        tot = daily.loc[day]
        d = rep[rep["flight_date"] == day].copy()
        d["flag"] = d["p_lgbm"] >= thr
        d["rule_flag"] = d["p_rule"] >= THR_RULE
        caught, fa = int((d["flag"] & d["misconnect"]).sum()), int((d["flag"] & ~d["misconnect"]).sum())
        r_caught, r_fa = int((d["rule_flag"] & d["misconnect"]).sum()), int((d["rule_flag"] & ~d["misconnect"]).sum())
        miss = int(tot["misconnects"])
        kpis([
            {"l": "Inbound flights", "v": f"{int(tot['inbound_flights']):,}", "n": f"{day:%A %d %B %Y}"},
            {"l": "Connections", "v": f"{int(tot['connections']):,}", "n": "sampled Delta→Delta, 45–180 min"},
            {"l": "Actual misconnects", "v": f"{miss:,}", "n": f"{miss/tot['connections']:.1%} of connections"},
            {"l": "Caught by model", "v": f"{caught:,}", "n": f"{caught/max(miss,1):.0%} recall · {signed(caught-r_caught)}", "accent": True},
            {"l": "False alarms", "v": f"{fa:,}", "n": f"{caught/max(caught+fa,1):.0%} precision · {signed(fa-r_fa, good_if_positive=False)}"},
        ])

        with st.container(border=True):
            d["hour"] = pd.to_datetime(d["sched_arr"]).dt.hour
            h = d.groupby("hour").agg(miss=("misconnect", "sum"),
                                      caught=("misconnect", lambda s: int((s & d.loc[s.index, "flag"]).sum())),
                                      fa=("flag", lambda s: int((s & ~d.loc[s.index, "misconnect"]).sum()))).reset_index()
            fig = go.Figure()
            fig.add_bar(x=h["hour"], y=h["caught"], name="Misconnects caught", marker_color=BLUE,
                        hovertemplate="%{x}:00 · caught %{y}<extra></extra>")
            fig.add_bar(x=h["hour"], y=h["miss"] - h["caught"], name="Misconnects missed", marker_color=BLUE_LIGHT,
                        hovertemplate="%{x}:00 · missed %{y}<extra></extra>")
            fig.add_scatter(x=h["hour"], y=h["fa"], name="False alarms", mode="lines+markers",
                            line=dict(color=ORANGE, width=2.5), marker=dict(size=7),
                            hovertemplate="%{x}:00 · false alarms %{y}<extra></extra>")
            fig.update_layout(barmode="stack", bargap=0.25)
            fig.update_xaxes(title="Scheduled arrival hour at ATL (local)", dtick=2)
            fig.update_yaxes(title="Connections")
            chart(fig, "How the day unfolded", "Misconnects by scheduled arrival hour of the inbound flight", 340)

        with st.container(border=True):
            top_l, top_r = st.columns([2, 1.2])
            with top_l:
                section("Desk worklist", "Connections the model flags, highest risk first")
            with top_r:
                show = st.segmented_control("Show", ["Judgement calls", "All flagged"], default="Judgement calls",
                                            label_visibility="collapsed",
                                            help="Judgement calls: slack between −15 and +30 min, where the controller’s rule is weakest")
            w = d[d["flag"]]
            if show != "All flagged":
                w = w[(w["naive_slack"] > -15) & (w["naive_slack"] < 30)]
            w = w.sort_values("p_lgbm", ascending=False)
            view = pd.DataFrame({
                "Inbound": "DL" + w["flight_no"].astype(str) + " · " + w["origin"],
                "Sched. arrival": pd.to_datetime(w["sched_arr"]).dt.strftime("%H:%M"),
                "Dep. delay (min)": w["dep_delay"].round(0).astype("Int64"),
                "Onward": "DL" + w["out_flight_no"].astype("Int64").astype(str) + " · " + w["out_dest"],
                "Gap (min)": w["sched_gap"].astype("Int64"),
                "Slack (min)": w["naive_slack"].round(0).astype("Int64"),
                "Risk": (w["p_lgbm"] * 100).round(0),
                "Rule flags it": np.where(w["rule_flag"], "Yes", "No"),
                "Outcome": np.where(w["misconnect"], "Missed", "Made it"),
            })
            st.dataframe(view, hide_index=True, width="stretch", height=400, column_config={
                "Risk": st.column_config.ProgressColumn("Risk", min_value=0, max_value=100, format="%d%%"),
            })
            st.markdown(f"<div class='note'>{len(view):,} connections shown. Gap = scheduled connection time; "
                        "slack = gap − 35 min minimum connection time − inbound departure delay.</div>", unsafe_allow_html=True)

# ------------------------------------------------------------------ threshold & cost
with tab_cost:
    with st.container(border=True):
        section("Your cost assumptions", "Act when p × share avoided × misconnect cost is larger than the action cost. Results on the test months, Jan–Jun 2026.")
        a, b, c3 = st.columns(3, gap="large")
        c_miss = a.number_input("Cost of a misconnect (USD)", 50, 2000, int(META["c_miss"]), 25,
                                help="Reactive rebooking, meal and hotel vouchers, care and goodwill")
        c_act = b.number_input("Cost of a proactive rebooking (USD)", 5, 500, int(META["c_act"]), 5,
                               help="Agent time, a held seat, inconvenience when it was not needed")
        save = c3.slider("Share of misconnect cost avoided by acting early", 0.1, 1.0, float(META["save"]), 0.05)
    auto = c_act / (save * c_miss)
    hist, days = T["score_hist"], META["test_days"]
    rows, curves = [], []
    for name in ["Controller rule", "Logistic", "LightGBM"]:
        hh = hist[hist["model"] == name].sort_values("bin")
        n_ge = hh["n"][::-1].cumsum()[::-1].to_numpy(); p_ge = hh["pos"][::-1].cumsum()[::-1].to_numpy()
        net = (p_ge * save * c_miss - n_ge * c_act) / days
        curves.append((name, hh["bin"].to_numpy() / 1000, net))
        i = min(int(np.ceil(auto * 1000)), 999)
        rows.append({"Model": name, "Flagged / day": n_ge[i] / days, "Caught / day": p_ge[i] / days,
                     "Precision": p_ge[i] / max(n_ge[i], 1), "Recall": p_ge[i] / hh["pos"].sum(), "Net saving / day": net[i]})
    tbl = pd.DataFrame(rows).set_index("Model")
    best = tbl["Net saving / day"].idxmax()
    lift = tbl.loc["LightGBM", "Net saving / day"] / tbl.loc["Controller rule", "Net saving / day"] - 1 if tbl.loc["Controller rule", "Net saving / day"] > 0 else np.nan
    kpis([
        {"l": "Break-even probability", "v": f"{auto:.2f}", "n": "act on connections above this"},
        {"l": "Best model", "v": best, "n": "highest net saving at these costs", "accent": True},
        {"l": "Net saving / day", "v": f"${tbl.loc['LightGBM', 'Net saving / day']:,.0f}", "n": "LightGBM, on this sample of connections"},
        {"l": "Lift vs rule, same threshold", "v": f"{lift:+.0%}" if np.isfinite(lift) else "n/a",
         "n": "headline +10% uses each model’s own validated threshold"},
    ])
    l, r = st.columns([1.35, 1], gap="medium")
    with l:
        with st.container(border=True):
            fig = go.Figure()
            for name, x, y in curves:
                fig.add_scatter(x=x[10:960], y=y[10:960], name=name, mode="lines", line=dict(color=MODEL_COLOR[name], width=2.5),
                                hovertemplate=name + " · p ≥ %{x:.2f}: $%{y:,.0f}/day<extra></extra>")
            fig.add_vline(x=auto, line=dict(color=INK2, dash="dash", width=1))
            fig.add_annotation(x=auto, y=1, yref="paper", text=f"break-even {auto:.2f}", showarrow=False, xanchor="left",
                               xshift=6, font=dict(size=11, color=MUTED))
            fig.update_xaxes(title="Act when probability ≥"); fig.update_yaxes(title="Net saving per day (USD)", tickprefix="$")
            chart(fig, "Net saving by threshold", "Each model scored at every threshold", 380)
    with r:
        with st.container(border=True):
            section("At the break-even threshold")
            show_tbl = pd.DataFrame({
                "Model": tbl.index,
                "Flagged / day": tbl["Flagged / day"].map("{:,.0f}".format).values,
                "Caught / day": tbl["Caught / day"].map("{:,.0f}".format).values,
                "Precision": tbl["Precision"].map("{:.0%}".format).values,
                "Recall": tbl["Recall"].map("{:.0%}".format).values,
                "Net saving / day": tbl["Net saving / day"].map("${:,.0f}".format).values,
            })
            st.dataframe(show_tbl, hide_index=True, width="stretch")
            st.markdown("<div class='note'>Units are sampled connection options, not passengers. Scale by connecting passengers per option "
                        "for a real hub. Across nine cost scenarios in the notebooks, LightGBM ranks first in all nine.</div>",
                        unsafe_allow_html=True)

# ------------------------------------------------------------------ model
with tab_model:
    m = T["metrics"]
    names = {"schedule_baseline": "Schedule only", "slack_rule": "Controller rule", "logistic": "Logistic",
             "lightgbm": "LightGBM (raw)", "lightgbm_calibrated": "LightGBM (calibrated)"}
    kpis([
        {"l": "PR-AUC, all test connections", "v": f"{MT.loc[('lightgbm_calibrated', 'test'), 'pr_auc']:.2f}",
         "n": f"rule {MT.loc[('slack_rule', 'test'), 'pr_auc']:.2f} · schedule only {MT.loc[('schedule_baseline', 'test'), 'pr_auc']:.2f}"},
        {"l": "PR-AUC, grey zone", "v": f"{g_m:.2f}", "n": f"rule {g_r:.2f} · <span class='good'>{g_m/g_r:.1f}× sharper</span>", "accent": True},
        {"l": "ROC-AUC", "v": f"{MT.loc[('lightgbm_calibrated', 'test'), 'roc_auc']:.3f}", "n": "test months Jan–Jun 2026"},
        {"l": "Brier score", "v": f"{MT.loc[('lightgbm_calibrated', 'test'), 'brier']:.4f}",
         "n": f"rule {MT.loc[('slack_rule', 'test'), 'brier']:.4f} · lower is better"},
    ])
    l, r = st.columns(2, gap="medium")
    with l:
        with st.container(border=True):
            section("Precision–recall", "Test months · switch between all connections and the grey zone")
            subset = st.segmented_control("Connections", ["All test connections", "Grey zone"], default="Grey zone",
                                          help="Grey zone = slack between −15 and +30 min, where the controller rule is weakest")
            subset = subset or "Grey zone"
            pr = T["pr_curves"]; pr = pr[pr["subset"] == subset]
            fig = go.Figure()
            for name in ["Controller rule", "Logistic", "LightGBM"]:
                q = pr[pr["model"] == name]
                fig.add_scatter(x=q["recall"], y=q["precision"], name=name, mode="lines", line=dict(color=MODEL_COLOR[name], width=2.5),
                                hovertemplate=name + " · recall %{x:.0%}, precision %{y:.0%}<extra></extra>")
            fig.update_xaxes(title="Recall (share of misconnects caught)", range=[0, 1], tickformat=".0%")
            fig.update_yaxes(title="Precision (share of flags that were real)", range=[0, 1.02], tickformat=".0%")
            chart(fig, None, None, 380)
    with r:
        with st.container(border=True):
            cal = T["calibration"]
            fig = go.Figure()
            fig.add_scatter(x=[0.001, 1], y=[0.001, 1], mode="lines", line=dict(color=NEUTRAL, dash="dash", width=1),
                            showlegend=False, hoverinfo="skip")
            for name in ["Logistic", "LightGBM"]:
                q = cal[cal["model"] == name]
                fig.add_scatter(x=q["predicted"], y=q["observed"], name=name, mode="lines+markers",
                                line=dict(color=MODEL_COLOR[name], width=2.5), marker=dict(size=6),
                                hovertemplate=name + " · predicted %{x:.1%}, observed %{y:.1%}<extra></extra>")
            tv = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1]
            tt = ["0.1%", "0.3%", "1%", "3%", "10%", "30%", "100%"]
            fig.update_xaxes(title="Predicted probability", type="log", tickvals=tv, ticktext=tt, minor=dict(showgrid=False))
            fig.update_yaxes(title="Observed misconnect rate", type="log", tickvals=tv, ticktext=tt, minor=dict(showgrid=False))
            chart(fig, "Calibration", "On the diagonal = probabilities can be taken at face value (log scale)", 424)
    with st.container(border=True):
        section("All models, test months", "Train Jan–Sep 2025 · validation Oct–Dec 2025 (early stopping, isotonic calibration, threshold) · test Jan–Jun 2026, reported once")
        mm = m[m["split"].isin(["test", "test_greyzone"])].assign(
            model=lambda x: x["model"].map(names), split=lambda x: x["split"].map({"test": "All", "test_greyzone": "Grey zone"}))
        mm = mm[["split", "model", "n", "base_rate", "roc_auc", "pr_auc", "brier", "precision_top5pct", "recall_top5pct"]].rename(columns={
            "split": "Connections", "model": "Model", "n": "N", "base_rate": "Misconnect rate", "roc_auc": "ROC-AUC", "pr_auc": "PR-AUC",
            "brier": "Brier", "precision_top5pct": "Precision, top 5%", "recall_top5pct": "Recall, top 5%"})
        for c, f in {"N": "{:,}", "Misconnect rate": "{:.1%}", "ROC-AUC": "{:.3f}", "PR-AUC": "{:.3f}", "Brier": "{:.4f}",
                     "Precision, top 5%": "{:.0%}", "Recall, top 5%": "{:.0%}"}.items():
            mm[c] = mm[c].map(f.format)
        st.dataframe(mm, hide_index=True, width="stretch")

# ------------------------------------------------------------------ monitoring
with tab_mon:
    mon = T["monitor_monthly"]
    live = mon[mon["split"] == "monitor"]
    test = mon[mon["split"] == "test"]
    worst_m = live.loc[live["pr_auc"].idxmin()] if len(live) else None
    psi_all = T["monitor_psi"]
    kpis([
        {"l": "Months beating the rule", "v": f"{int((mon['pr_auc'] > mon['rule_pr_auc']).sum())} / {len(mon)}", "n": "PR-AUC, frozen model vs rule", "accent": True},
        {"l": "Test-month PR-AUC", "v": f"{test['pr_auc'].min():.2f}–{test['pr_auc'].max():.2f}", "n": "Jan–Jun 2026"},
        {"l": "Weakest live month", "v": f"{worst_m['pr_auc']:.2f}" if worst_m is not None else "n/a",
         "n": f"{pd.to_datetime(worst_m['month']).strftime('%B %Y')} · storm season" if worst_m is not None else ""},
        {"l": "Max feature drift (PSI)", "v": f"{psi_all['psi'].max():.2f}", "n": "below 0.25 action line"},
    ])
    l, r = st.columns(2, gap="medium")
    months = pd.to_datetime(mon["month"]).dt.strftime("%b")
    first_live = months[mon["split"] == "monitor"]

    def shade(fig):
        if len(first_live):
            fig.add_vrect(x0=first_live.iloc[0], x1=months.iloc[-1], fillcolor="#EEF2F7", opacity=0.9, line_width=0, layer="below",
                          annotation_text="live monitoring", annotation_position="top left",
                          annotation_font=dict(size=11, color=MUTED))
    with l:
        with st.container(border=True):
            fig = go.Figure()
            fig.add_scatter(x=months, y=mon["pr_auc"], name="LightGBM", mode="lines+markers", line=dict(color=BLUE, width=2.5), marker=dict(size=7))
            fig.add_scatter(x=months, y=mon["rule_pr_auc"], name="Controller rule", mode="lines+markers", line=dict(color=NEUTRAL, width=2.5), marker=dict(size=7))
            shade(fig)
            fig.update_yaxes(title="PR-AUC", range=[0.6, 1.0])
            chart(fig, "Quality by month", "Frozen model and rule, never retrained", 360)
    with r:
        with st.container(border=True):
            fig = go.Figure()
            fig.add_scatter(x=months, y=mon["base_rate"] * 100, name="Observed", mode="lines+markers", line=dict(color=INK, width=2.5), marker=dict(size=7))
            fig.add_scatter(x=months, y=mon["mean_p"] * 100, name="Predicted", mode="lines+markers", line=dict(color=BLUE, width=2.5, dash="dash"), marker=dict(size=7))
            shade(fig)
            fig.update_yaxes(title="Misconnect rate (%)")
            chart(fig, "Calibration by month", "Mean predicted probability vs observed misconnect rate", 360)
    l, r = st.columns([1.25, 1], gap="medium")
    with l:
        with st.container(border=True):
            psi = psi_all.pivot(index="feature", columns="month", values="psi")
            psi = psi.loc[psi.max(axis=1).sort_values(ascending=False).index].head(10).iloc[::-1]
            psi.columns = pd.to_datetime(psi.columns).strftime("%b")
            fig = go.Figure(go.Heatmap(z=psi.values, x=list(psi.columns), y=list(psi.index), zmin=0, zmax=0.3,
                                       colorscale=[[0, "#F7FAFE"], [0.33, "#C9DDF6"], [0.83, "#257DE0"], [1, "#0B3F7A"]],
                                       text=np.round(psi.values, 2), texttemplate="%{text}", textfont=dict(size=11),
                                       colorbar=dict(title="PSI", thickness=10),
                                       hovertemplate="%{y} · %{x}: PSI %{z:.2f}<extra></extra>"))
            fig.update_xaxes(showgrid=False); fig.update_yaxes(showgrid=False)
            chart(fig, "Input drift vs training months", "Top 10 features by PSI · 0.10 watch, 0.25 act", 420, legend=False)
    with r:
        with st.container(border=True):
            section("What the monitor says")
            st.markdown("""
<div class='mcard' style='border:none;padding:0'>
<p><b>Holds up.</b> The frozen model beats the controller’s rule on PR-AUC and net saving in every month, test and live.</p><br>
<p><b>Storms bite.</b> Quality dips in July and September 2026, when thunderstorm days triple the misconnect rate within hours.
On 11 Sep 2026 the model predicted 13.1% against 17.7% observed: the ranking held, the level was too low.</p><br>
<p><b>Operating rule.</b> Retrain monthly on a rolling 12 months, refit calibration each quarter, and alert when PR-AUC falls
0.05 below the test level or the predicted rate misses by more than 15% for two weeks.</p>
</div>""", unsafe_allow_html=True)
    with st.container(border=True):
        section("Monthly scorecard")
        sc = pd.DataFrame({
            "Month": pd.to_datetime(mon["month"]).dt.strftime("%b %Y"),
            "Period": mon["split"].map({"test": "Test", "monitor": "Live"}),
            "Connections": mon["n"].map("{:,}".format),
            "Observed rate": mon["base_rate"].map("{:.1%}".format),
            "Predicted rate": mon["mean_p"].map("{:.1%}".format),
            "PR-AUC": mon["pr_auc"].map("{:.3f}".format),
            "PR-AUC (rule)": mon["rule_pr_auc"].map("{:.3f}".format),
            "Precision": mon["precision"].map("{:.0%}".format),
            "Recall": mon["recall"].map("{:.0%}".format),
            "Net saving / day": mon["net_saving_per_day"].map("${:,.0f}".format),
            "Net saving / day (rule)": mon["rule_net_saving_per_day"].map("${:,.0f}".format),
        })
        st.dataframe(sc, hide_index=True, width="stretch")

# ------------------------------------------------------------------ method
with tab_about:
    cards = [
        ("The question", "At the moment an inbound flight takes off, which of its passengers’ onward connections at the hub will fail, and which should the transfer desk rebook before it lands?"),
        ("Data", "US DOT BTS Reporting Carrier On-Time Performance: every US domestic flight, Jan 2025 – Oct 2026, 12.9 million flights with tail numbers and delay causes. Delta at Atlanta stands in for a single-hub carrier; no flight-level public data exists for Gulf carriers."),
        ("Pipeline", "Bronze (monthly files as received) → silver (typed timestamps, overnight and time-zone handling, de-duplication, aircraft rotation by tail number, 8 data tests a month) → gold (inbound flights with features at prediction time, sampled connections with the label). The build stops if any test fails."),
        ("Prediction time", "Inbound wheels-off at the origin, a median of 97 minutes before scheduled arrival. Only what operations knows then: departure delay and taxi-out, the aircraft’s previous leg, congestion buckets that closed before take-off, the onward aircraft’s delay only if it is airborne, route history from training months."),
        ("Label", "For each inbound flight, up to 8 Delta departures from ATL scheduled 45–180 minutes after its arrival. Misconnect = inbound diverted, or actual arrival + 35 min minimum connection time later than the onward actual departure. Pairs with a cancelled flight are excluded."),
        ("Models and split", "Schedule-only baseline, the controller’s slack rule, logistic regression and LightGBM with isotonic calibration. Train Jan–Sep 2025, validation Oct–Dec 2025, test Jan–Jun 2026, live monitoring Jul–Oct 2026."),
        ("Decision rule", f"Act when p > action cost ÷ (share avoided × misconnect cost) = {THR:.2f} at $40 ÷ (0.6 × $300). With a fixed desk, work the list by probability."),
        ("Limitations", "Connections are sampled from the schedule, not booked itineraries; one minimum connection time for the airport; domestic flights only; costs are assumptions, varied in the notebooks."),
    ]
    l, r = st.columns(2, gap="medium")
    for i, (h, p) in enumerate(cards):
        (l if i % 2 == 0 else r).markdown(f"<div class='mcard'><h4>{h}</h4><p>{p}</p></div>", unsafe_allow_html=True)

st.markdown(f"<div class='foot'>Data: U.S. DOT Bureau of Transportation Statistics (public domain). Delta Air Lines is used only as an example of a hub carrier; "
            f"not affiliated with Delta, Emirates or Etihad. Built by Febri Faresi · <a href='{REPO_URL}' target='_blank'>source code</a></div>",
            unsafe_allow_html=True)
