"""Build and execute the narrative notebooks in notebooks/.

The notebooks tell the story; the heavy lifting lives in src/ so the numbers in the
notebooks, the reports, the dashboard and the deck all come from the same code.
Run after the pipeline and figures:  python src/build_notebooks.py
"""
import nbformat as nbf
from nbconvert.preprocessors import ExecutePreprocessor

from config import ROOT

NB = ROOT / "notebooks"
SETUP = """import sys, json, warnings
from pathlib import Path
sys.path.insert(0, str(Path.cwd().parent / "src"))
warnings.filterwarnings("ignore")
import polars as pl, numpy as np
from IPython.display import Image, display, Markdown
pl.Config.set_tbl_cols(20); pl.Config.set_tbl_width_chars(200); pl.Config.set_fmt_str_lengths(60)
ROOT = Path.cwd().parent
SILVER, GOLD, REPORTS, FIG = ROOT/"data"/"silver", ROOT/"data"/"gold", ROOT/"reports", ROOT/"reports"/"figures"
"""


def md(s):
    return nbf.v4.new_markdown_cell(s.strip())


def code(s):
    return nbf.v4.new_code_cell(s.strip())


def fig(name):
    return code(f'display(Image(filename=str(FIG / "{name}"), width=900))')


# ---------------------------------------------------------------------------- 01
def nb_pipeline():
    return [
        md("""
# 01 · Data pipeline: from monthly BTS files to connection pairs

**Project:** Hub Disruption Early Warning. Predict, at the moment an inbound flight takes off, which onward connections at the hub its passengers are going to miss, and decide which ones the transfer desk should rebook proactively.

**Why a US hub?** There is no public flight-level data for Gulf carriers. The US Department of Transportation publishes every domestic flight of the large US airlines, with tail numbers and delay causes. **Delta at Atlanta (ATL)** is the closest public analogue to a single-hub carrier like Emirates at Dubai or Etihad at Abu Dhabi: one dominant hub, connecting banks, aircraft that rotate through the hub all day. The method transfers; the numbers would be re-estimated on the carrier's own data.

| Layer | What it holds | Code |
|---|---|---|
| Bronze | the monthly CSVs as received, 33 columns kept, all as text, plus lineage | `src/ingest_bronze.py` |
| Silver | one clean flight table per month: typed, timestamps built, de-duplicated, aircraft rotation linked, 8 data tests | `src/silver_flights.py` |
| Gold | inbound flights to ATL with features at prediction time, and sampled connection pairs with the misconnect label | `src/gold_connections.py` |
"""),
        code(SETUP),
        md("""
## 1. Source and scope

**BTS Reporting Carrier On-Time Performance**, one zip per month, all US carriers. Downloaded for January 2025 to the latest available month:

| Period | Role |
|---|---|
| Jan – Sep 2025 | train |
| Oct – Dec 2025 | validation: early stopping, calibration, threshold choice |
| Jan – Jun 2026 | test, reported once |
| Jul 2026 onwards | monitoring: the frozen model scored month by month as if in production |
"""),
        code("""
b = pl.scan_parquet(ROOT/"data"/"bronze"/"*.parquet")
print(f"Bronze: {b.select(pl.len()).collect().item():,} flights, {len(b.collect_schema())-2} source columns + 2 lineage columns")
b.select("FlightDate","Reporting_Airline","Tail_Number","Origin","Dest","CRSDepTime","DepTime","DepDelay","CRSArrTime","ArrDelay","Cancelled").head(5).collect()
"""),
        md("""
## 2. What has to be fixed before the data can be used

1. **Times are local clock strings** (`"0545"`, `"2400"`), with no date and no time zone. A real timestamp has to be built from the flight date plus the clock time.
2. **Arrivals after midnight.** A flight scheduled 23:10 → 01:05 arrives the next day. The obvious rule ("arrival clock earlier than departure clock → add a day") is wrong for short westbound flights: ATL 22:55 Eastern → Birmingham 22:47 Central is a 52-minute flight that lands *the same day*. The silver layer picks whichever reading matches the scheduled block time. The data tests caught this bug on 3 months before it was fixed.
3. **Everything is text in bronze**, on purpose, so nothing is lost on read; silver casts and renames to snake_case.
4. **Aircraft rotation is implicit.** To know that the aircraft for the next flight is itself running late, each flight is linked to the previous leg of the same tail number on the same day, kept only if that leg landed where this one departs.
"""),
        code("""
s = pl.read_parquet(SILVER/"flights_2025_06.parquet")
ex = s.filter((pl.col("origin")=="ATL") & pl.col("dest").is_in(["BHM","HSV"]) & (pl.col("sched_dep").dt.hour()>=22)).select(
    "flight_date","carrier","flight_no","origin","dest","sched_dep","sched_arr","sched_block").head(3)
print("Westbound late-evening flights now land the same day:")
ex
"""),
        code("""
tail = s.filter(pl.col("tail")==s.filter(pl.col("carrier")=="DL")["tail"][0]).filter(pl.col("flight_date")==s["flight_date"].min()).sort("sched_dep")
print("One Delta aircraft through one day: each leg knows the delay of the leg before it")
tail.select("tail","flight_no","origin","dest","sched_dep","dep_delay","arr_delay","leg_of_day","prev_arr_delay","sched_turn_min")
"""),
        md("""
## 3. Data tests

The build fails loudly if any test fails, month by month. These run on every month:

| Test | Why |
|---|---|
| `flight_id` unique | joins downstream depend on it |
| silver rows = bronze rows - duplicates | nothing dropped silently |
| arrival delay present for >99.99% of flights that landed | label quality (one flight in Sep 2025 has none) |
| scheduled clock gap matches block time within the time-zone difference (>99.99%) | catches the overnight bug above |
| cancellation code only on cancelled flights | source consistency |
| delay-cause minutes add up to the arrival delay (>99%) | cause analysis is trustworthy |
| aircraft rotation link present | rotation features exist |
| all dates inside the file's month | no file mix-ups |
"""),
        code("""
st = pl.read_csv(REPORTS/"silver_stats.csv")
print(f"Months: {st.height}, all tests passed: {bool((st['tests_passed']==8).all())}")
print(f"Flights: {st['silver_rows'].sum():,} | cancelled {st['cancelled'].sum():,} | diverted {st['diverted'].sum():,} | linked to a previous leg {st['with_prev_leg'].sum()/st['silver_rows'].sum():.0%}")
st.select("file","silver_rows","cancelled","diverted","with_prev_leg","tests_passed")
"""),
        md("""
## 4. Gold: the prediction moment and the label

**Prediction time (t0) = the inbound flight's wheels-off at its origin.** At that moment the operations centre knows how late it left, how long it taxied, whether its own previous leg was late, and the current state of the hub. It does not know how much time the flight will make up in the air. Every feature is restricted to that information:

- congestion features (origin departures, ATL arrivals) come from 30-minute buckets that **closed before t0**;
- the outbound aircraft's delay is used **only if that aircraft was already airborne at t0**, otherwise a flag says "not known yet";
- route history is computed on the **training months only**.

**The label.** Passenger itineraries are not public, so connections are built from the schedule: for every Delta flight into ATL, up to **8 Delta departures from ATL scheduled 45 – 180 minutes after its scheduled arrival** are sampled. A pair is a **misconnect** if the inbound diverted, or if its actual arrival plus a **35-minute minimum connection time** is later than the outbound's actual departure. Pairs with a cancelled flight are left out: those passengers are handled by the cancellation process, not by a missed connection.
"""),
        code("""
inb = pl.read_parquet(GOLD/"inbound.parquet"); pairs = pl.read_parquet(GOLD/"connections.parquet")
lead = inb.select(((pl.col("sched_arr")-pl.col("t0_atl")).dt.total_minutes()).median()).item()
print(f"Inbound Delta flights into ATL: {inb.height:,}")
print(f"Sampled connection pairs: {pairs.height:,}  | misconnect rate {pairs['misconnect'].mean():.1%}")
print(f"Median warning time: t0 is {lead:.0f} minutes before scheduled arrival at ATL")
pairs.head(5)
"""),
        md("""
**Limitations, stated up front**
- Connections are sampled from the schedule, not booked itineraries, so rates are per connection *option*, not per passenger.
- The 35-minute MCT is a single number; a real hub has terminal-pair MCTs.
- BTS covers US domestic flights only, so international banks at ATL are not in the data.

Next: `02_eda.ipynb` looks at how delay builds and travels through the hub.
"""),
    ]


# ---------------------------------------------------------------------------- 02
def nb_eda():
    return [
        md("""
# 02 · How delay builds and travels through the hub

Before modelling: where does delay come from, how does it propagate from one flight to the next, and what does that mean for connecting passengers? Figures are produced by `src/figures.py`; the numbers quoted are recomputed below.
"""),
        code(SETUP + 'T = json.loads((REPORTS/"eda_tables.json").read_text())'),
        md("## 1. Delay builds up through the day"),
        fig("eda_late_by_hour.png"),
        code("""
h = T["late_by_hour"]
print(f"Best hour: {h['min_hour']}:00 with {h['min']:.0%} of arrivals 15+ min late; worst: {h['max_hour']}:00 with {h['max']:.0%}")
"""),
        md("""
Morning banks start clean. Every disruption during the day is inherited by later flights, so the evening banks carry roughly three times the risk of the first wave. For a hub carrier this is where proactive rebooking matters most: late evening misconnects often mean an overnight stay.
"""),
        md("## 2. Late aircraft pass their delay on"),
        fig("eda_delay_propagation.png"),
        fig("eda_delay_causes.png"),
        code("""
c = T["cause_share"]
print(f"Median next-leg departure delay when the previous leg landed 60 min late: {T['propagation']['median_dep_delay_when_prev_60_late']:.0f} min")
print(f"Share of delay minutes from a late inbound aircraft: {c['late_aircraft_delay']:.0%}; airline causes {c['carrier_delay']:.0%}; air traffic system {c['nas_delay']:.0%}; weather {c['weather_delay']:.0%}")
"""),
        md("""
Turnaround time absorbs very little: a leg that lands an hour late typically leaves almost an hour late. More than a third of all delay minutes on late arrivals are "late aircraft" delay, i.e. inherited. That is why the aircraft's previous leg is a feature, and why the outbound aircraft's status (if it is already in the air) matters for whether a connection holds.
"""),
        md("## 3. What decides a misconnect"),
        fig("eda_gap_and_slack.png"),
        code("""
g = T["grey_zone"]
print(f"Misconnect rate at 45-60 min connections: {T['misconnect_by_gap']['45']:.1%}, at 165-180 min: {T['misconnect_by_gap']['165']:.1%}")
print(f"Grey zone (slack -15..+30 min): {g['share_of_pairs']:.0%} of connections, {g['share_of_misconnects']:.0%} of misconnects, rate {g['rate']:.1%}")
"""),
        md("""
The schedule alone separates risk only weakly (13% vs 2%). Once the inbound's departure delay is known, one number, the **slack** (scheduled gap minus 35 min MCT minus departure delay), explains most of it: below -30 minutes a misconnect is very likely, above +30 it almost never happens.

So any honest model has to be compared with **the rule a duty controller already uses**: "flag it if the slack is negative". The value of a model is in the **grey zone** between -15 and +30 minutes, where slack alone cannot separate the connections that will fail from those that will hold. That is about one connection in six, and it is where a desk spends its judgement.
"""),
        md("## 4. Season"),
        fig("eda_monthly_misconnect.png"),
        md("""
The rate moves between about 3% and 9% by month: summer thunderstorms and winter weather push it up, autumn is calm. A model trained on one season and checked on another can look worse than it is or better than it is, which is why the split is by time and why notebook 04 monitors it month by month.

Next: `03_modeling.ipynb`.
"""),
    ]


# ---------------------------------------------------------------------------- 03
def nb_model():
    return [
        md("""
# 03 · Predicting misconnects

Four models of increasing information, all trained on Jan – Sep 2025, tuned and calibrated on Oct – Dec 2025, and evaluated once on Jan – Jun 2026:

| Model | What it knows |
|---|---|
| Schedule only | misconnect rate of the scheduled-gap bucket in training |
| Controller rule | the slack after the inbound's departure delay (one-feature logistic) |
| Logistic regression | all 24 features, standardised, median-imputed with missing flags |
| LightGBM | all 24 features, early-stopped on validation, isotonic-calibrated on validation |

Code: `src/features.py`, `src/train.py`.
"""),
        code(SETUP + "from features import FEATURES, INBOUND_FEATURES, PAIR_FEATURES"),
        code("""
print("Inbound flight features (known at wheels-off):"); print("  ", ", ".join(INBOUND_FEATURES))
print("Connection features:"); print("  ", ", ".join(PAIR_FEATURES))
"""),
        md("""
**Leakage checks built into the features**
- No arrival-side information about the inbound flight (arrival delay, taxi-in, en-route time).
- Outbound aircraft delay is set to missing unless that aircraft had taken off before t0.
- Congestion buckets end before t0; route history uses training months only.
- `month` was dropped after a first run: training covers Jan – Sep only, so October to December would have been months the model had never seen.
"""),
        md("## 1. Results on the test months"),
        code("""
m = pl.read_csv(REPORTS/"metrics.csv")
name = {"schedule_baseline":"Schedule only","slack_rule":"Controller rule","logistic":"Logistic","lightgbm":"LightGBM (raw)","lightgbm_calibrated":"LightGBM (calibrated)"}
show = m.filter(pl.col("split").is_in(["test","test_greyzone"])).with_columns(pl.col("model").replace(name)).select(
    "split","model","n","base_rate","roc_auc","pr_auc","brier","precision_top5pct","recall_top5pct")
show.with_columns(pl.col(pl.Float64).round(3))
"""),
        fig("model_pr_curves.png"),
        code("""
t = m.filter(pl.col("split")=="test_greyzone")
r = dict(zip(t["model"], t["pr_auc"]))
print(f"Grey zone PR-AUC: LightGBM {r['lightgbm_calibrated']:.2f} vs controller rule {r['slack_rule']:.2f} -> {r['lightgbm_calibrated']/r['slack_rule']:.1f}x")
"""),
        md("""
**Reading the results**
- On all connections every delay-aware model looks excellent (ROC-AUC above 0.96), because most misconnects are obvious once the inbound leaves an hour late. Reporting only that number would oversell the model.
- The fair test is the **grey zone**. There the controller rule reaches a PR-AUC of only about 0.24; logistic regression nearly doubles it and LightGBM more than doubles it. The extra signal comes from taxi-out, how much time the route can make up, current hub congestion and the outbound aircraft's status.
- The schedule-only baseline is close to useless once the flight is airborne, confirming that the decision has to be made in the operational window, not at booking.
"""),
        md("## 2. Can the probabilities be trusted?"),
        fig("model_calibration.png"),
        md("""
The decision layer multiplies probabilities by costs, so they have to mean what they say. After isotonic calibration on the validation months, LightGBM's predicted probabilities line up with observed rates on the test months across the whole range. The logistic model ranks well but is badly calibrated in the 1 – 10% band, the band where most decisions sit.
"""),
        md("## 3. What the model uses"),
        fig("model_importance.png"),
        code("""
import lightgbm as lgb, pickle, shap
art = pickle.load(open(ROOT/"models"/"lightgbm.pkl","rb"))
gbm = lgb.Booster(model_str=art["booster"])
from features import load
grey = (load().filter((pl.col("split")=="test") & (pl.col("naive_slack")>-15) & (pl.col("naive_slack")<30))
        .sample(4000, seed=1))
X = grey.select(FEATURES).to_numpy().astype(np.float32)
sv = shap.TreeExplainer(gbm).shap_values(X)
sv = sv[1] if isinstance(sv, list) else sv
imp = pl.DataFrame({"feature": FEATURES, "mean_abs_shap": np.abs(sv).mean(0)}).sort("mean_abs_shap", descending=True)
print("Grey zone only: mean |SHAP| (log-odds) on 4,000 test connections")
imp.head(10).with_columns(pl.col("mean_abs_shap").round(3))
"""),
        md("""
Across all connections, slack dominates (about two thirds of the gain). Inside the grey zone slack still leads, but the model adds a lot from **taxi-out** (a long taxi signals congestion at the origin), the **scheduled gap and departure delay separately** (a 45-minute connection with no delay behaves differently from a 120-minute connection with 75 minutes of delay, even at the same slack), **distance** (longer flights can make up more time in the air), **current ATL arrival delays** and the **outbound aircraft's status**.

Next: `04_decision_and_monitoring.ipynb` turns probabilities into actions and watches the model age.
"""),
    ]


# ---------------------------------------------------------------------------- 04
def nb_decision():
    return [
        md("""
# 04 · From probability to action, and keeping it honest in production

A probability is not a decision. The transfer desk has to choose which passengers to rebook before the inbound lands, with a limited number of agents. This notebook sets the rule, values it, stress-tests the cost assumptions, and then runs the frozen model on months it never saw.

Code: `src/decision.py`, `src/monitor.py`.
"""),
        code(SETUP),
        md("""
## 1. The cost rule

| Assumption | Value | Meaning |
|---|---|---|
| Misconnect cost | \\$300 | reactive rebooking at the desk, meal and hotel vouchers on late banks, care, goodwill |
| Proactive action cost | \\$40 | agent time, a seat held on the later flight, inconvenience if it was not needed |
| Share of cost avoided | 60% | a real misconnect rebooked early gets a better alternative, no queue, often no hotel |

Acting on a connection is worth it when **p x 0.6 x 300 > 40**, i.e. **p > 0.22**. The threshold is also searched on the validation months, and the test months are scored at that threshold.
"""),
        code("""
d = pl.read_csv(REPORTS/"decision_summary.csv")
d.with_columns(pl.col(pl.Float64).round(3))
"""),
        fig("decision_savings_curve.png"),
        code("""
r = {row["model"]: row for row in d.iter_rows(named=True)}
lg, cr = r["LightGBM (calibrated)"], r["Controller rule (slack)"]
print(f"LightGBM vs controller rule on the test months: +{lg['tp']-cr['tp']:,} misconnects caught, {lg['fp']-cr['fp']:+,} false alarms, "
      f"net saving +{lg['net_saving']/cr['net_saving']-1:.0%}")
"""),
        md("""
Two things show up. LightGBM is the best model at every threshold, and its curve is **flat around the optimum**: a desk can move the threshold quite a bit without losing much. The controller rule falls off quickly, because once it has flagged the obvious cases it cannot tell grey-zone cases apart.
"""),
        md("## 2. Desk capacity"),
        fig("decision_capacity.png"),
        code("""
c = pl.read_csv(REPORTS/"capacity.csv")
c.filter(pl.col("cap_per_day").is_in([100,300,500])).select("cap_per_day","model","precision","recall").with_columns(pl.col(pl.Float64).round(3))
"""),
        md("""
With a small desk (about 100 connections a day in this sample) everyone works the same obvious cases and the models tie. The model pays off as capacity grows into the grey zone. In practice the desk works the list top-down by probability; the threshold says when to stop even if agents are free.
"""),
        md("## 3. Are the conclusions sensitive to the cost assumptions?"),
        code("""
s = pl.read_csv(REPORTS/"sensitivity.csv")
s.pivot(on="model", index=["c_miss","c_act"], values="net_saving_per_day").with_columns(pl.col(pl.Float64).round(0))
"""),
        md("""
The level of saving depends heavily on the costs, as it should. The **ranking does not**: LightGBM saves the most in all nine cost scenarios. For a Gulf carrier, where a missed long-haul connection can mean a night in a hotel and a seat on a full flight the next day, the misconnect cost is likely at the top of this range, which makes acting earlier more valuable, not less.
"""),
        md("""
## 4. Production simulation: the frozen model on unseen months

The model and threshold are frozen exactly as trained. From January 2026 on, each month is scored as it would have been live, and three things are watched: **quality** (PR-AUC), **calibration** (mean predicted vs observed rate), and **input drift** (Population Stability Index of each feature against the training months: below 0.10 stable, 0.10 – 0.25 watch, above 0.25 act).
"""),
        fig("monitor_monthly.png"),
        code("""
mon = pl.read_csv(REPORTS/"monitor_monthly.csv")
mon.select("month","split","n","base_rate","mean_p","pr_auc","brier","precision","recall","net_saving_per_day").with_columns(pl.col(pl.Float64).round(3))
"""),
        code("""
psi = pl.read_csv(REPORTS/"monitor_psi.csv")
print("Features with PSI above 0.10 (watch) in any month:")
psi.filter(pl.col("psi")>0.10).sort("month","psi", descending=[False, True]).with_columns(pl.col("psi").round(3))
"""),
        code("""
sm = pl.read_parquet(GOLD/"scores_monitor.parquet").filter(pl.col("split")=="monitor")
worst = (sm.group_by("flight_date").agg(pl.len().alias("connections"), pl.col("misconnect").mean().alias("observed"), pl.col("p_lgbm").mean().alias("predicted"))
           .sort("observed", descending=True).head(5))
print("Most disrupted days in the monitoring months:")
worst.with_columns(pl.col("observed","predicted").round(3))
"""),
        md("""
**What the monitoring says**
- The frozen model beats the controller rule on PR-AUC and on net saving **in every single month**, test and monitoring alike.
- Quality is not flat: it dips in the **storm months (July and September 2026)** and recovers in calm months (October is the best month of all). The dips come from a handful of thunderstorm days, when the misconnect rate triples within hours.
- On those days the model **under-predicts**: the worst days show an observed rate several points above the mean predicted probability. The ranking still works (the desk still works the right connections first), but the probability level is too low, so a fixed threshold flags too few.
- Input drift stays moderate: no feature crosses the 0.25 action line. The only feature that repeatedly enters the watch band is current ATL arrival delay, the hub congestion signal, so it is the first thing to check when quality dips.

**Operating rule this suggests:** retrain monthly on a rolling 12-month window, re-fit the isotonic calibration on the latest quarter, and alert when monthly PR-AUC drops more than 0.05 below the test level or when mean predicted rate misses the observed rate by more than 15% relative for two weeks.

**Summary**
1. Most misconnects are obvious once the inbound departs late; a model is only worth it in the grey zone, and there it is more than twice as sharp as the controller's rule.
2. Calibrated probabilities plus a simple cost rule give a threshold the desk can defend, and the ranking of models is robust to the cost assumptions.
3. Weather seasons move the base rate a lot; a monthly monitor with calibration checks catches it before the desk notices.
"""),
    ]


def build(name, cells):
    nb = nbf.v4.new_notebook(); nb.cells = cells
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    ExecutePreprocessor(timeout=1200, kernel_name="python3").preprocess(nb, {"metadata": {"path": str(NB)}})
    nbf.write(nb, NB / name)
    print("[ok]", name)


if __name__ == "__main__":
    import sys
    NB.mkdir(exist_ok=True)
    todo = {"01_data_pipeline.ipynb": nb_pipeline, "02_eda.ipynb": nb_eda, "03_modeling.ipynb": nb_model,
            "04_decision_and_monitoring.ipynb": nb_decision}
    for n, f in todo.items():
        if len(sys.argv) == 1 or any(a in n for a in sys.argv[1:]):
            build(n, f())
