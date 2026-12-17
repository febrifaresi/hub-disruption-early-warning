"""Model-ready feature table: one row per sampled connection, features known at t0.

t0 = the inbound flight's wheels-off at its origin. Everything below is either schedule
information, the inbound flight's own departure (dep_delay, taxi_out), aircraft status
that the airline already knows at t0, congestion from 30-minute buckets that closed
before t0, or history computed on the training period only.
"""
import polars as pl

from config import GOLD, TEST_END, TRAIN_END, VALID_END

INBOUND_FEATURES = [
    "dep_delay", "taxi_out", "sched_block", "distance",
    "prev_arr_delay", "leg_of_day",
    "orig_dep_delay_30m", "orig_late_share_30m", "orig_departures_30m",
    "hub_arr_delay_30m", "hub_arrivals_30m",
    "hist_origin_arr_delay", "hist_origin_late15", "hist_origin_enroute_gain",
]
PAIR_FEATURES = [
    "sched_gap", "naive_slack", "in_arr_hour", "out_dep_hour", "dow",
    "out_aircraft_delay_known", "out_aircraft_not_yet_airborne", "out_aircraft_first_leg",
    "out_sched_turn", "hist_out_dest_dep_delay",
]
FEATURES = INBOUND_FEATURES + PAIR_FEATURES
LABEL = "misconnect"


def split_of(col: str = "flight_date") -> pl.Expr:
    d = pl.col(col)
    return (pl.when(d <= pl.lit(TRAIN_END).str.to_date()).then(pl.lit("train"))
              .when(d <= pl.lit(VALID_END).str.to_date()).then(pl.lit("valid"))
              .when(d <= pl.lit(TEST_END).str.to_date()).then(pl.lit("test"))
              .otherwise(pl.lit("monitor")))


def load() -> pl.DataFrame:
    inb = pl.read_parquet(GOLD / "inbound.parquet")
    pairs = pl.read_parquet(GOLD / "connections.parquet")
    in_cols = ["flight_id", "flight_date", "origin", "sched_arr", "arr_delay", "late15", "dow"] + INBOUND_FEATURES
    df = pairs.join(inb.select(in_cols).rename({"flight_id": "in_id"}), on="in_id", how="left")
    df = df.with_columns(
        # schedule slack after the inbound's departure delay is taken at face value
        (pl.col("sched_gap") - 35 - pl.col("dep_delay")).alias("naive_slack"),
        pl.col("sched_arr").dt.hour().alias("in_arr_hour"),
        pl.col("out_sched_dep").dt.hour().alias("out_dep_hour"),
        pl.col("flight_date").dt.month().alias("month"),
        pl.col("out_aircraft_not_yet_airborne").cast(pl.Int8),
        pl.col("out_aircraft_first_leg").cast(pl.Int8),
        split_of().alias("split"),
    )
    # outbound-destination history (training period only)
    tr = df.filter(pl.col("split") == "train")
    # use the outbound aircraft's own previous departure delay as a weak proxy is not allowed
    # (only known if airborne); instead use the misconnect-free signal: mean known aircraft delay
    hist = tr.group_by("out_dest").agg(pl.col("out_aircraft_delay_known").mean().alias("hist_out_dest_dep_delay"))
    return df.join(hist, on="out_dest", how="left")
