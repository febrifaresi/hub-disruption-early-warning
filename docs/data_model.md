# Data model

## Source
**BTS Reporting Carrier On-Time Performance (1987-present)**, U.S. Department of Transportation, Bureau of Transportation Statistics. One prezipped CSV per month (`On_Time_Reporting_Carrier_On_Time_Performance_1987_present_YYYY_M.zip`), every domestic flight of the reporting US carriers. Used: Jan 2025 – Oct 2026, 22 files, 12.9 million flights.

## Bronze: `data/bronze/bts_YYYY_MM.parquet`
33 of the 110 source columns, read as text so nothing is coerced on read, plus `_source_file` and `_ingested_at`.

## Silver: `data/silver/flights_YYYY_MM.parquet` (one row per flight)

| Column | Meaning |
|---|---|
| `flight_id` | surrogate key, unique across months (yyyymm × 10⁶ + row) |
| `flight_date`, `dow`, `carrier`, `flight_no`, `tail`, `origin`, `dest` | identifiers |
| `sched_dep`, `sched_arr` | scheduled local timestamps; arrival rolled to the next day only when that matches the scheduled block time |
| `actual_dep`, `actual_arr` | scheduled + delay |
| `dep_delay`, `arr_delay`, `taxi_out`, `taxi_in`, `sched_block`, `actual_block`, `air_time`, `distance` | minutes / miles |
| `cancelled`, `cancel_code`, `diverted` | status |
| `carrier_delay` … `late_aircraft_delay` | airline-reported delay causes (minutes) |
| `prev_flight_id`, `prev_arr_delay`, `prev_dep_delay`, `prev_actual_arr`, `sched_turn_min`, `leg_of_day` | previous leg of the same tail on the same day, if it landed where this flight departs |

Eight tests per month (build fails if any fails): unique key; row reconciliation with bronze; arrival delay present for landed flights (>99.99%); clock gap consistent with block time within a time-zone difference (>99.99%); cancellation code only on cancelled flights; delay causes sum to arrival delay (>99%); rotation link present; dates inside the file's month.

## Gold
**`inbound.parquet`**: one row per non-cancelled Delta flight into ATL with prediction time `t0_atl` (wheels-off at origin, converted to the ATL clock with the schedule's own time-zone offset) and all inbound features (see the model card).

**`connections.parquet`**: up to 8 sampled Delta departures from ATL per inbound flight, scheduled 45–180 minutes after its scheduled arrival (seeded random sample). Columns: `in_id`, `out_id`, `sched_gap`, onward aircraft status known at t0, `misconnect`.

Gold tests: one row per inbound flight; no cancelled flights; t0 before actual arrival (>99.5%); gap within 45–180; at most 8 pairs per inbound; unique pairs; misconnect rate between 1% and 30%.

## Model outputs
`scores.parquet` (validation + test, all models), `scores_monitor.parquet` (test + monitoring months, frozen LightGBM and controller rule).
