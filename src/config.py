"""Paths and project-wide settings for Hub Disruption Early Warning."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RAW = DATA / "raw" / "bts"
BRONZE = DATA / "bronze"
SILVER = DATA / "silver"
GOLD = DATA / "gold"
REPORTS = ROOT / "reports"
FIG = REPORTS / "figures"
MODELS = ROOT / "models"

# BTS columns kept from the 110 in each monthly file. The rest are diversion details
# (Div1..Div5) and codes that duplicate these.
BTS_COLUMNS = [
    "FlightDate", "DayOfWeek", "Reporting_Airline", "Tail_Number", "Flight_Number_Reporting_Airline",
    "Origin", "OriginCityName", "OriginState", "Dest", "DestCityName", "DestState",
    "CRSDepTime", "DepTime", "DepDelay", "TaxiOut", "WheelsOff", "WheelsOn", "TaxiIn",
    "CRSArrTime", "ArrTime", "ArrDelay", "Cancelled", "CancellationCode", "Diverted",
    "CRSElapsedTime", "ActualElapsedTime", "AirTime", "Distance",
    "CarrierDelay", "WeatherDelay", "NASDelay", "SecurityDelay", "LateAircraftDelay",
]

# The hub studied: Delta Air Lines at Atlanta, the closest US analogue to a single-hub
# carrier such as Emirates at Dubai.
HUB = "ATL"
HUB_CARRIER = "DL"

# Connection window and minimum connection time (minutes).
MIN_SCHED_CONNECTION = 45
MAX_SCHED_CONNECTION = 180
MCT = 35  # Delta domestic-to-domestic at ATL is published around 35-40 min; 35 used here

# Time split
TRAIN_END = "2025-09-30"     # train: Jan-Sep 2025
VALID_END = "2025-12-31"     # validation: Oct-Dec 2025 (early stopping, threshold choice)
TEST_END = "2026-06-30"      # test: Jan-Jun 2026
# Jul-Oct 2026, if present: production simulation / monitoring
