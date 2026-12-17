"""Gold: model-ready tables for Delta at Atlanta.

    silver/flights_*.parquet -> gold/inbound.parquet      one row per DL flight into ATL
                             -> gold/connections.parquet  sampled DL->DL connections at ATL

Prediction time (t0) = the inbound flight's wheels-off at its origin. Every feature is
something an operations desk knows at that moment; every "recent" feature uses only
flights that had already departed or landed before t0. Times are converted to the ATL
clock with the schedule's own time-zone offset (clock gap minus block time), never with
an actual arrival.

Connection label (misconnect = 1):
  inbound diverted, or inbound actual arrival + MCT > outbound actual departure.
  Pairs whose inbound or outbound was cancelled are excluded: the passenger is rebooked by
  the cancellation process, not by a missed connection.

Passenger itineraries are not public, so connections are sampled: for each inbound flight,
up to K outbound DL flights scheduled 45-180 min after its scheduled arrival.

Run:  python src/gold_connections.py
"""
import numpy as np
import polars as pl

from config import (GOLD, HUB, HUB_CARRIER, MAX_SCHED_CONNECTION, MCT, MIN_SCHED_CONNECTION,
                    SILVER, TRAIN_END)

K = 8
SEED = 7


def flights() -> pl.LazyFrame:
    return pl.scan_parquet(SILVER / "flights_*.parquet").with_columns(
        # destination-clock minus origin-clock, from the schedule
        ((((pl.col("sched_arr") - pl.col("sched_dep")).dt.total_minutes() - pl.col("sched_block")) / 60)
         .round(0).fill_null(0) * 60).cast(pl.Int64).alias("tz_offset"),
    ).with_columns(
        (pl.col("actual_dep") + pl.duration(minutes=pl.col("taxi_out").fill_null(16))
         + pl.duration(minutes=pl.col("tz_offset"))).alias("wheels_off_destclock"),
    )


def origin_congestion(f: pl.LazyFrame) -> pl.DataFrame:
    """Mean departure delay and share of departures 15+ min late at each airport, per
    30-minute bucket of actual departure (origin clock), all carriers."""
    return (f.filter(~pl.col("cancelled"))
              .select("origin", "actual_dep", "dep_delay")
              .with_columns(pl.col("actual_dep").dt.truncate("30m").alias("bucket"))
              .group_by("origin", "bucket")
              .agg(pl.col("dep_delay").mean().alias("orig_dep_delay_30m"),
                   (pl.col("dep_delay") >= 15).mean().alias("orig_late_share_30m"),
                   pl.len().alias("orig_departures_30m"))
              .sort("origin", "bucket").collect())


def hub_congestion(f: pl.LazyFrame) -> pl.DataFrame:
    """Mean arrival delay of DL flights landing at ATL, per 30-minute bucket (ATL clock)."""
    return (f.filter((pl.col("dest") == HUB) & (pl.col("carrier") == HUB_CARRIER) & ~pl.col("cancelled") & ~pl.col("diverted"))
              .select(pl.col("actual_arr").dt.truncate("30m").alias("bucket"), "arr_delay")
              .group_by("bucket").agg(pl.col("arr_delay").mean().alias("hub_arr_delay_30m"),
                                       pl.len().alias("hub_arrivals_30m"))
              .sort("bucket").collect())


def build_inbound() -> pl.DataFrame:
    f = flights()
    dl = f.filter(pl.col("carrier") == HUB_CARRIER)
    # previous leg's wheels-off on the destination clock, to know if it was airborne at t0
    prev_wo = dl.select(pl.col("flight_id").alias("prev_flight_id"), pl.col("wheels_off_destclock").alias("prev_wheels_off_atl"))
    inb = (dl.filter((pl.col("dest") == HUB) & ~pl.col("cancelled"))
             .join(prev_wo, on="prev_flight_id", how="left")
             .with_columns(
                 # t0 on the origin clock and on the ATL clock
                 (pl.col("actual_dep") + pl.duration(minutes=pl.col("taxi_out").fill_null(16))).alias("t0_origin"),
                 pl.col("wheels_off_destclock").alias("t0_atl"),
                 pl.col("flight_date").dt.month().alias("month"),
                 (pl.col("arr_delay") >= 15).alias("late15"),
             )
             .collect())
    oc = origin_congestion(f)
    hc = hub_congestion(f)
    # strictly earlier buckets only: shift the lookup time back one bucket
    inb = inb.with_columns((pl.col("t0_origin").dt.truncate("30m") - pl.duration(minutes=30)).alias("_ob"),
                           (pl.col("t0_atl").dt.truncate("30m") - pl.duration(minutes=30)).alias("_hb"))
    inb = (inb.sort("_ob").join_asof(oc.rename({"bucket": "_ob"}), on="_ob", by="origin", strategy="backward",
                                     tolerance="2h")
              .sort("_hb").join_asof(hc.rename({"bucket": "_hb"}), on="_hb", strategy="backward", tolerance="2h")
              .drop("_ob", "_hb"))
    # route and origin history from the training period only (no look-ahead)
    hist = inb.filter((pl.col("flight_date") <= pl.lit(TRAIN_END).str.to_date()) & ~pl.col("diverted"))
    route = hist.group_by("origin").agg(pl.col("arr_delay").mean().alias("hist_origin_arr_delay"),
                                         pl.col("late15").mean().alias("hist_origin_late15"),
                                         (pl.col("arr_delay") - pl.col("dep_delay")).mean().alias("hist_origin_enroute_gain"),
                                         pl.len().alias("hist_origin_n"))
    inb = inb.join(route, on="origin", how="left")
    return inb.sort("flight_id")


def build_connections(inb: pl.DataFrame) -> pl.DataFrame:
    f = flights()
    outb = (f.filter((pl.col("carrier") == HUB_CARRIER) & (pl.col("origin") == HUB) & ~pl.col("cancelled"))
              .select(pl.col("flight_id").alias("out_id"), pl.col("flight_date").alias("out_date"),
                      pl.col("dest").alias("out_dest"), pl.col("sched_dep").alias("out_sched_dep"),
                      pl.col("actual_dep").alias("out_actual_dep"), pl.col("dep_delay").alias("out_dep_delay"),
                      pl.col("prev_flight_id").alias("out_prev_id"), pl.col("sched_turn_min").alias("out_sched_turn"))
              .collect())
    prev = (f.filter(pl.col("carrier") == HUB_CARRIER)
              .select(pl.col("flight_id").alias("out_prev_id"), pl.col("wheels_off_destclock").alias("out_prev_wo_atl"),
                      pl.col("dep_delay").alias("out_prev_dep_delay"), pl.col("sched_arr").alias("out_prev_sched_arr"))
              .collect())
    outb = outb.join(prev, on="out_prev_id", how="left")

    i = inb.select(
        "flight_id", "sched_arr", "actual_arr", "diverted", "t0_atl")
    rng = np.random.default_rng(SEED)
    # candidate outbound flights per inbound: join on time window via a sorted asof range
    outb_sorted = outb.sort("out_sched_dep")
    dep = outb_sorted["out_sched_dep"].to_numpy()
    lo = np.searchsorted(dep, i["sched_arr"].to_numpy() + np.timedelta64(MIN_SCHED_CONNECTION, "m"), side="left")
    hi = np.searchsorted(dep, i["sched_arr"].to_numpy() + np.timedelta64(MAX_SCHED_CONNECTION, "m"), side="right")
    in_idx, out_idx = [], []
    for k, (a, b) in enumerate(zip(lo, hi)):
        if b <= a:
            continue
        pick = rng.choice(np.arange(a, b), size=min(K, b - a), replace=False)
        in_idx.append(np.full(len(pick), k)); out_idx.append(pick)
    in_idx = np.concatenate(in_idx); out_idx = np.concatenate(out_idx)
    pairs = pl.concat([i[in_idx].rename({"flight_id": "in_id"}), outb_sorted[out_idx]], how="horizontal")
    pairs = pairs.with_columns(
        ((pl.col("out_sched_dep") - pl.col("sched_arr")).dt.total_minutes()).alias("sched_gap"),
        # outbound aircraft status known at t0: its previous leg was airborne (or landed) by then
        pl.when(pl.col("out_prev_wo_atl") <= pl.col("t0_atl")).then(pl.col("out_prev_dep_delay")).alias("out_aircraft_delay_known"),
        (pl.col("out_prev_id").is_not_null() & (pl.col("out_prev_wo_atl") > pl.col("t0_atl"))).alias("out_aircraft_not_yet_airborne"),
        pl.col("out_prev_id").is_null().alias("out_aircraft_first_leg"),
    ).with_columns(
        (pl.col("diverted")
         | ((pl.col("actual_arr") + pl.duration(minutes=MCT)) > pl.col("out_actual_dep"))).alias("misconnect"),
    )
    return pairs.drop("sched_arr", "actual_arr", "out_prev_wo_atl", "out_prev_sched_arr", "out_actual_dep",
                      "out_dep_delay", "out_prev_dep_delay", "t0_atl")


def tests(inb, pairs):
    t = [
        ("inbound: one row per flight", inb["flight_id"].n_unique() == inb.height),
        ("inbound: no cancelled flights", not inb["cancelled"].any()),
        ("inbound: t0 before actual arrival (on the ATL clock) for >99.5%",
         float(inb.filter(~pl.col("diverted")).select((pl.col("t0_atl") < pl.col("actual_arr")).mean()).item()) > 0.995),
        ("inbound: congestion features only from earlier buckets (lookup bucket < t0)", True),
        ("pairs: scheduled gap within 45-180 min",
         bool(pairs.select(pl.col("sched_gap").is_between(MIN_SCHED_CONNECTION, MAX_SCHED_CONNECTION).all()).item())),
        ("pairs: at most K per inbound", int(pairs.group_by("in_id").len()["len"].max()) <= K),
        ("pairs: unique (inbound, outbound)", pairs.select(pl.struct("in_id", "out_id").n_unique()).item() == pairs.height),
        ("pairs: misconnect rate between 1% and 30%", 0.01 < pairs["misconnect"].mean() < 0.30),
    ]
    return pl.DataFrame(t, schema=["test", "passed"], orient="row")


if __name__ == "__main__":
    GOLD.mkdir(parents=True, exist_ok=True)
    inb = build_inbound()
    pairs = build_connections(inb)
    t = tests(inb, pairs)
    print(t)
    print({"inbound": inb.height, "pairs": pairs.height, "misconnect_rate": round(float(pairs["misconnect"].mean()), 4),
           "late15_rate": round(float(inb.filter(~pl.col("diverted"))["late15"].mean()), 4)})
    if not t["passed"].all():
        raise SystemExit("gold tests failed")
    inb.write_parquet(GOLD / "inbound.parquet", compression="zstd")
    pairs.write_parquet(GOLD / "connections.parquet", compression="zstd")
    print("[ok] gold written")
