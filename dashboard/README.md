# Dashboard

Streamlit "ops view" for the Hub Disruption Early Warning model. Live: [misconnect-early-warning.streamlit.app](https://misconnect-early-warning.streamlit.app)

| Tab | What it shows |
|---|---|
| Ops replay | pick any day from Jan to Oct 2026: how the day unfolded by arrival hour, caught vs missed misconnects, false alarms, and the desk worklist (judgement calls first) compared with the controller rule |
| Threshold & cost | set misconnect cost, action cost and share avoided; see the break-even probability, flags, precision, recall and net saving per day for each model |
| Model | precision-recall (all connections and grey zone), calibration, metrics table |
| Monitoring | frozen model by month: PR-AUC vs controller rule, predicted vs observed rate, PSI drift heatmap |
| Method | question, data, label, leakage control, decision rule, limitations |

Run locally: `streamlit run dashboard/app.py`. Data in `dashboard/data/` is exported by `src/export_dashboard_data.py` (no raw files, all under 25 MB).

Deploy on Streamlit Community Cloud: main file `dashboard/app.py`, requirements `dashboard/requirements.txt`.
