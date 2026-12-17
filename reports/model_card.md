# Model card: misconnect early warning (LightGBM, calibrated)

## Intended use
Rank the onward connections of an inbound flight by the probability that passengers on it will miss them, at the moment the inbound flight takes off, so a transfer desk can rebook the riskiest ones before landing. Decision support for agents, not an automatic rebooking system.

## Data
US DOT BTS Reporting Carrier On-Time Performance, Delta Air Lines flights into and out of Atlanta (ATL).

| Split | Months | Use |
|---|---|---|
| Train | Jan – Sep 2025 | fit |
| Validation | Oct – Dec 2025 | early stopping, isotonic calibration, threshold |
| Test | Jan – Jun 2026 | reported once |
| Monitoring | Jul – Oct 2026 | frozen model scored as if live |

**Unit:** a sampled connection: an inbound Delta flight into ATL paired with one of up to 8 Delta departures from ATL scheduled 45–180 minutes after its scheduled arrival. Pairs with a cancelled flight are excluded.

**Label:** misconnect = inbound diverted, or inbound actual arrival + 35 min minimum connection time later than the outbound's actual departure. Rate about 5% (3% – 9% by month).

## Features (24), all known at inbound wheels-off
- Inbound flight: departure delay, taxi-out, scheduled block time, distance, aircraft's previous-leg arrival delay, leg of day.
- Congestion: origin departure delay, late share and volume, and ATL arrival delay and volume, in the last closed 30-minute bucket.
- Route history (training months only): mean arrival delay, late share, typical time made up en route.
- Connection: scheduled gap, slack (gap − 35 − departure delay), arrival and departure hours, day of week, onward aircraft's departure delay if it is already airborne, flags for "not yet airborne" and "first leg of day", onward aircraft's scheduled turn, onward destination history.

## Performance (test, Jan – Jun 2026)

| Model | PR-AUC | ROC-AUC | Brier | PR-AUC in grey zone |
|---|---|---|---|---|
| Schedule only | 0.09 | 0.68 | 0.045 | 0.05 |
| Controller rule (slack) | 0.81 | 0.96 | 0.018 | 0.24 |
| Logistic regression | 0.85 | 0.97 | 0.016 | 0.45 |
| **LightGBM, calibrated** | **0.89** | **0.98** | **0.012** | **0.55** |

Grey zone = slack between −15 and +30 minutes (16% of connections, 18% of misconnects).

## Decision rule
Act when p ≥ 0.22 (= \$40 ÷ (0.6 × \$300)), confirmed as the best threshold on validation. Test months: 52,702 flags, precision 73%, recall 89%; versus the controller rule, +2,287 misconnects caught and 2,777 fewer false alarms, +10% net saving. LightGBM gives the highest saving in all nine cost scenarios tested (misconnect \$150 – \$600, action \$20 – \$80).

## Monitoring (frozen model)
PR-AUC by month 0.87 – 0.91 on test months; 0.82 (Jul), 0.89 (Aug), 0.81 (Sep), 0.92 (Oct) on monitoring months. Better than the controller rule in every month. Under-predicts on severe storm days (11 Sep 2026: 17.7% observed vs 13.1% predicted). No feature PSI above 0.25; ATL arrival delay enters the 0.10 – 0.25 watch band in four months.

**Recommended operation:** retrain monthly on a rolling 12 months, refit the calibration on the latest quarter, alert when monthly PR-AUC falls 0.05 below the test level or mean predicted rate misses the observed rate by more than 15% relative for two weeks.

## Limitations and risks
- Sampled schedule connections, not passenger itineraries; no passenger counts, fare class or loyalty status.
- Single airport MCT; domestic flights only; delay causes are airline-reported.
- Costs are assumptions. A real deployment needs the carrier's own misconnect cost by bank and cabin.
- Proxy for a Gulf hub: the structure (single hub, banks, aircraft rotation) transfers; coefficients, MCTs and seasonality (sandstorms and summer heat rather than thunderstorms) would differ.
