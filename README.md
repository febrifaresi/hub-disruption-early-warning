# Hub Disruption Early Warning

At the moment an inbound flight takes off, which of its passengers' onward connections at the hub are going to fail, and which ones should the transfer desk rebook now?

An end-to-end data science project on 12.9 million real flights: monthly government files → tested data pipeline → misconnect model → cost-based decision rule → production-style monitoring, delivered as notebooks, a Streamlit ops dashboard and an executive deck.

> Status: **complete**. Data pipeline (bronze → silver → gold, 16 data tests), EDA, misconnect models, cost-based decision layer, ten months of out-of-time monitoring, Streamlit ops dashboard and executive deck.

**Live dashboard:** [misconnect-early-warning.streamlit.app](https://misconnect-early-warning.streamlit.app) · see [`dashboard/README.md`](dashboard/README.md)

**Presentation:** [`deck/Hub Disruption Early Warning.pdf`](<deck/Hub Disruption Early Warning.pdf>) (15 slides) · see [`deck/README.md`](deck/README.md)

**Why a US hub?** No flight-level public data exists for Gulf carriers. The US Department of Transportation publishes every domestic flight with tail numbers and delay causes. **Delta Air Lines at Atlanta (ATL)** is the closest public analogue to a single-hub carrier like Emirates at Dubai or Etihad at Abu Dhabi: one dominant hub, connecting banks, aircraft rotating through the hub all day. The method transfers; the numbers would be re-estimated on the carrier's own data.

**Start here:** the four notebooks in [`notebooks/`](notebooks/) tell the story with code and output: `01_data_pipeline`, `02_eda`, `03_modeling`, `04_decision_and_monitoring`.

## Key findings

1. **Delay snowballs through the day.** 8% of Delta arrivals into ATL are 15+ minutes late at 07:00, 27% at 22:00. A leg that lands an hour late typically leaves almost an hour late; 36% of delay minutes on late arrivals are inherited from a late inbound aircraft.
2. **Once the inbound departs, most misconnects are obvious.** The schedule alone separates risk weakly (13% for 45-minute connections vs 2% for 3-hour ones), but the slack left after the inbound's departure delay explains most outcomes. So the honest benchmark is **the rule a duty controller already uses**, not a naive baseline.
3. **The model earns its keep in the grey zone.** For connections with slack between −15 and +30 minutes (one in six connections), calibrated LightGBM reaches PR-AUC 0.55 vs 0.24 for the controller rule, **2.3× sharper**. Overall test PR-AUC 0.89 vs 0.81.
4. **Decision layer.** With a \$300 misconnect cost, a \$40 proactive rebooking and 60% of the cost avoided when acting early, the break-even probability is 0.22. On Jan–Jun 2026 the model catches **2,287 more misconnects with 2,777 fewer false alarms** than the controller rule, **+10% net saving**. The ranking of models holds in all nine cost scenarios tested.
5. **Monitoring.** Frozen and scored month by month from Jan to Oct 2026, the model beats the rule in every month. Quality dips in the storm months (PR-AUC 0.82 in July, 0.81 in September) and recovers in October (0.92). On the worst storm days it under-predicts the misconnect rate (17.7% observed vs 13.1% predicted on 11 Sep 2026), which is the case for monthly recalibration.

![Gap and slack](reports/figures/eda_gap_and_slack.png)
![PR curves](reports/figures/model_pr_curves.png)
![Savings curve](reports/figures/decision_savings_curve.png)
![Monitoring](reports/figures/monitor_monthly.png)

## Business questions
1. How does delay build up and propagate through a connecting hub?
2. At the moment an inbound flight departs, how well can we predict which connections will fail?
3. Where does a model add value over the rule an experienced controller already applies?
4. Which connections should the desk rebook proactively, given costs and limited agents?
5. How does the model behave once it is in production, and when should it be retrained?

## Method in one table

| Step | Choice | Why |
|---|---|---|
| Prediction time | inbound wheels-off at its origin (median 97 min before scheduled arrival) | enough time to rebook; departure delay is known, en-route time is not |
| Label | sampled Delta→Delta connections at ATL, 45–180 min scheduled gap; misconnect if diverted or actual arrival + 35 min MCT > actual onward departure | itineraries are not public; the schedule defines the realistic options |
| Leakage control | congestion buckets closed before take-off; onward aircraft delay only if already airborne; history from training months only; `month` dropped | every feature must be knowable at t0 |
| Split | train Jan–Sep 2025, validation Oct–Dec 2025, test Jan–Jun 2026, monitoring Jul–Oct 2026 | time-based, never random |
| Models | schedule-only, controller rule (slack), logistic regression, LightGBM + isotonic calibration | each adds information; the rule is the bar to beat |
| Decision | act when p > action cost ÷ (share avoided × misconnect cost); with a fixed desk, rank by p | turns a score into an action the desk can defend |
| Monitoring | monthly PR-AUC, calibration, net saving, PSI drift per feature | catches seasonal breakdowns before the desk does |

Details: [`reports/model_card.md`](reports/model_card.md) · [`docs/data_model.md`](docs/data_model.md)

## Project structure
```
data/        local only (git-ignored): raw BTS zips, bronze, silver, gold
src/         pipeline, models, decision, monitoring, figures, notebook builder
notebooks/   executed narrative notebooks 01-04
reports/     metrics, decision and monitoring tables, figures, model card
docs/        data model and label definition
models/      trained LightGBM (+ calibration), logistic, controller rule
dashboard/   Streamlit ops dashboard + its small exported data
```

## Pipeline
| Step | Script | Output |
|---|---|---|
| 1. Bronze ingest (33 columns, all as text, lineage) | `src/ingest_bronze.py` | `data/bronze/bts_YYYY_MM.parquet` |
| 2. Silver flights (timestamps, overnight + time-zone fix, dedup, aircraft rotation, 8 data tests per month) | `src/silver_flights.py` | `data/silver/flights_YYYY_MM.parquet`, `reports/silver_stats.csv` |
| 3. Gold inbound flights + connection pairs (8 tests) | `src/gold_connections.py` | `data/gold/inbound.parquet`, `data/gold/connections.parquet` |
| 4. Features and models | `src/features.py`, `src/train.py` | `models/`, `reports/metrics.csv`, `data/gold/scores.parquet` |
| 5. Decision layer (threshold, desk capacity, cost sensitivity) | `src/decision.py` | `reports/decision_summary.csv`, `capacity.csv`, `sensitivity.csv` |
| 6. Monitoring (frozen model, monthly quality, calibration, PSI) | `src/monitor.py` | `reports/monitor_monthly.csv`, `monitor_psi.csv` |
| 7. Figures | `src/figures.py` | `reports/figures/` |
| 8. Notebooks (executed) | `src/build_notebooks.py` | `notebooks/01-04` |
| 9. Dashboard export + app | `src/export_dashboard_data.py`, `dashboard/app.py` | `dashboard/data/` |

## How to run
Download the monthly zips from BTS (*Reporting Carrier On-Time Performance (1987-present)*, "Prezipped File"), Jan 2025 to Oct 2026, into `data/raw/bts/`. Then:
```bash
pip install -r requirements.txt
python src/run_all.py            # bronze -> silver -> gold -> train -> decision -> monitor (~2 min)
python src/figures.py
python src/build_notebooks.py
python src/export_dashboard_data.py
streamlit run dashboard/app.py
```
Silver and gold stop with an error if any data test fails.

## Limitations
- Connections are sampled from the schedule, not booked itineraries: rates are per connection option, not per passenger.
- One 35-minute MCT for the whole airport; real hubs use terminal-pair MCTs.
- US domestic flights only, so international banks at ATL are missing.
- Costs are assumptions; the sensitivity table shows how conclusions move with them.

## Attribution
Data: U.S. Department of Transportation, Bureau of Transportation Statistics, Reporting Carrier On-Time Performance (public domain). Delta Air Lines is used only as an example of a hub carrier; this project is not affiliated with or endorsed by Delta, Emirates or Etihad.
