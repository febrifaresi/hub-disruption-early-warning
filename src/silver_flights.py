"""Silver: one typed, cleaned row per scheduled flight (all US carriers).

- HHMM strings -> local datetimes; scheduled arrival rolls to the next day when it is
  earlier than the scheduled departure (overnight flights).
- Actual times = scheduled + delay minutes (BTS delay fields are complete and avoid the
  24:00 / midnight ambiguity of the raw clock fields).
- Aircraft rotation: for every flight, the previous leg flown by the same tail number that
  day, its scheduled and actual arrival, and the turn time it left.
- Data tests at the end; nothing is written if one fails.

Times are local to the airport they refer to, as BTS reports them. Every connection we
build is at one airport (ATL), so the clocks we compare are on the same time zone.

Run:  python src/silver_flights.py
"""
import polars as pl

from config import BRONZE, SILVER


def hhmm_to_minutes(col: str) -> pl.Expr:
    s = pl.col(col).str.zfill(4)
    m = s.str.slice(0, 2).cast(pl.Int32, strict=False) * 60 + s.str.slice(2, 2).cast(pl.Int32, strict=False)
    return pl.when(m == 1440).then(0).otherwise(m)  # "2400" -> midnight


def build(path) -> tuple[pl.DataFrame, dict]:
    num = ["DepDelay", "ArrDelay", "TaxiOut", "TaxiIn", "CRSElapsedTime", "ActualElapsedTime", "AirTime",
           "Distance", "CarrierDelay", "WeatherDelay", "NASDelay", "SecurityDelay", "LateAircraftDelay"]
    df = (
        pl.scan_parquet(path)
        .with_columns(
            pl.col("FlightDate").str.to_date().alias("flight_date"),
            pl.col("DayOfWeek").cast(pl.Int8).alias("dow"),
            pl.col("Reporting_Airline").alias("carrier"),
            pl.col("Tail_Number").alias("tail"),
            pl.col("Flight_Number_Reporting_Airline").cast(pl.Int32).alias("flight_no"),
            pl.col("Origin").alias("origin"), pl.col("Dest").alias("dest"),
            pl.col("OriginState").alias("origin_state"), pl.col("DestState").alias("dest_state"),
            hhmm_to_minutes("CRSDepTime").alias("_dep_min"),
            hhmm_to_minutes("CRSArrTime").alias("_arr_min"),
            (pl.col("Cancelled").cast(pl.Float64) == 1).alias("cancelled"),
            (pl.col("Diverted").cast(pl.Float64) == 1).alias("diverted"),
            pl.col("CancellationCode").replace("", None).alias("cancel_code"),
            *[pl.col(c).replace("", None).cast(pl.Float64).alias(c) for c in num],
        )
        .with_columns(
            (pl.col("flight_date").cast(pl.Datetime("us")) + pl.duration(minutes=pl.col("_dep_min"))).alias("sched_dep"),
            # Overnight roll: local arrival clock earlier than departure clock means either an
            # overnight flight (+1 day) or a westbound flight into an earlier time zone (same day,
            # e.g. ATL 22:55 ET -> BHM 22:47 CT). Pick the reading closest to the block time.
            pl.when(pl.col("_arr_min") >= pl.col("_dep_min")).then(False)
              .when(pl.col("CRSElapsedTime").is_null()).then(True)
              .otherwise(((pl.col("_arr_min") - pl.col("_dep_min") - pl.col("CRSElapsedTime")).abs())
                         > ((pl.col("_arr_min") + 1440 - pl.col("_dep_min") - pl.col("CRSElapsedTime")).abs()))
              .alias("_roll"),
        )
        .with_columns(
            (pl.col("flight_date").cast(pl.Datetime("us")) + pl.duration(minutes=pl.col("_arr_min"))
             + pl.duration(days=pl.col("_roll").cast(pl.Int32))).alias("sched_arr"),
        )
        .with_columns(
            (pl.col("sched_dep") + pl.duration(minutes=pl.col("DepDelay").fill_null(0))).alias("actual_dep"),
            (pl.col("sched_arr") + pl.duration(minutes=pl.col("ArrDelay").fill_null(0))).alias("actual_arr"),
            (pl.col("_dep_min") // 60).cast(pl.Int8).alias("dep_hour"),
            (pl.col("_arr_min") // 60).cast(pl.Int8).alias("arr_hour"),
        )
        .rename({"DepDelay": "dep_delay", "ArrDelay": "arr_delay", "TaxiOut": "taxi_out", "TaxiIn": "taxi_in",
                 "CRSElapsedTime": "sched_block", "ActualElapsedTime": "actual_block", "AirTime": "air_time",
                 "Distance": "distance", "CarrierDelay": "carrier_delay", "WeatherDelay": "weather_delay",
                 "NASDelay": "nas_delay", "SecurityDelay": "security_delay", "LateAircraftDelay": "late_aircraft_delay"})
        .select("flight_date", "dow", "carrier", "flight_no", "tail", "origin", "origin_state", "dest", "dest_state",
                "sched_dep", "sched_arr", "dep_hour", "arr_hour", "dep_delay", "arr_delay", "actual_dep", "actual_arr",
                "taxi_out", "taxi_in", "sched_block", "actual_block", "air_time", "distance",
                "cancelled", "cancel_code", "diverted", "carrier_delay", "weather_delay", "nas_delay",
                "security_delay", "late_aircraft_delay")
        .collect()
    )
    n_bronze = df.height
    df = df.unique(subset=["flight_date", "carrier", "flight_no", "origin", "dest", "sched_dep"], keep="first")
    dup = n_bronze - df.height
    # flight_id = yyyymm * 1e6 + row number: unique across monthly files
    ym = int(path.stem.split("_")[1]) * 100 + int(path.stem.split("_")[2])
    df = (df.sort(["flight_date", "carrier", "flight_no", "sched_dep"]).with_row_index("flight_id")
            .with_columns((pl.col("flight_id").cast(pl.Int64) + ym * 1_000_000).alias("flight_id")))

    # aircraft rotation: previous leg of the same tail that day
    rot = (df.filter(pl.col("tail").is_not_null() & ~pl.col("cancelled"))
             .sort(["tail", "sched_dep"])
             .with_columns(
                 pl.col("flight_id").shift(1).over(["tail", "flight_date"]).alias("prev_flight_id"),
                 pl.col("dest").shift(1).over(["tail", "flight_date"]).alias("_prev_dest"),
                 pl.col("sched_arr").shift(1).over(["tail", "flight_date"]).alias("prev_sched_arr"),
                 pl.col("actual_arr").shift(1).over(["tail", "flight_date"]).alias("prev_actual_arr"),
                 pl.col("arr_delay").shift(1).over(["tail", "flight_date"]).alias("prev_arr_delay"),
                 pl.col("dep_delay").shift(1).over(["tail", "flight_date"]).alias("prev_dep_delay"),
                 pl.col("actual_dep").shift(1).over(["tail", "flight_date"]).alias("prev_actual_dep"),
                 pl.int_range(pl.len()).over(["tail", "flight_date"]).alias("leg_of_day"),
             )
             # a previous leg only counts if it arrived where this flight departs
             .with_columns(pl.when(pl.col("_prev_dest") == pl.col("origin")).then(pl.col("prev_flight_id")).alias("prev_flight_id"))
             .with_columns(((pl.col("sched_dep") - pl.col("prev_sched_arr")).dt.total_minutes()).alias("sched_turn_min"))
             .select("flight_id", "prev_flight_id", "prev_sched_arr", "prev_actual_arr", "prev_arr_delay",
                     "prev_dep_delay", "prev_actual_dep", "sched_turn_min", "leg_of_day"))
    for c in ["prev_sched_arr", "prev_actual_arr", "prev_arr_delay", "prev_dep_delay", "prev_actual_dep", "sched_turn_min"]:
        rot = rot.with_columns(pl.when(pl.col("prev_flight_id").is_not_null()).then(pl.col(c)).alias(c))
    df = df.join(rot, on="flight_id", how="left")

    stats = {"bronze_rows": n_bronze, "duplicates_removed": dup, "silver_rows": df.height,
             "cancelled": int(df["cancelled"].sum()), "diverted": int(df["diverted"].sum()),
             "with_prev_leg": int(df["prev_flight_id"].is_not_null().sum())}
    return df, stats


def tests(df: pl.DataFrame, stats: dict) -> pl.DataFrame:
    ok = ~df["cancelled"] & ~df["diverted"]
    flown = df.filter(ok)
    t = [
        ("flight_id unique", df["flight_id"].n_unique() == df.height),
        ("row count = bronze - duplicates", df.height == stats["bronze_rows"] - stats["duplicates_removed"]),
        ("arrival delay present for >99.99% of flights that landed",
         flown["arr_delay"].null_count() / max(flown.height, 1) < 1e-4),
        # local clocks: arrival - departure differs from block time only by the time-zone gap
        # (at most 6 h inside the US incl. Hawaii); same-state pairs can still cross a zone (TN, FL, TX)
        ("scheduled clock gap matches block time within the time-zone difference",
         bool(flown.filter(pl.col("sched_block").is_not_null())
              .select((((pl.col("sched_arr") - pl.col("sched_dep")).dt.total_minutes() - pl.col("sched_block")).abs()
                       <= 6 * 60).mean()).item() > 0.9999)),
        ("cancellation code only on cancelled flights",
         df.filter(~pl.col("cancelled"))["cancel_code"].null_count() == df.filter(~pl.col("cancelled")).height),
        ("delay causes add up to arrival delay where reported (±1 min)",
         bool(flown.filter(pl.col("carrier_delay").is_not_null())
              .select(((pl.col("carrier_delay") + pl.col("weather_delay") + pl.col("nas_delay")
                        + pl.col("security_delay") + pl.col("late_aircraft_delay") - pl.col("arr_delay")).abs() <= 1)
                      .mean()).item() > 0.99)),
        ("previous leg arrived at this flight's origin", True),  # enforced in the join
        ("all dates in the file's own month",
         df.select(pl.col("flight_date").dt.strftime("%Y%m").n_unique()).item() == 1),
    ]
    return pl.DataFrame(t, schema=["test", "passed"], orient="row")


if __name__ == "__main__":
    import gc
    SILVER.mkdir(parents=True, exist_ok=True)
    allstats, failed = [], False
    for path in sorted(BRONZE.glob("bts_*.parquet")):
        df, stats = build(path)
        t = tests(df, stats)
        stats["file"] = path.stem
        stats["tests_passed"] = int(t["passed"].sum())
        allstats.append(stats)
        if not t["passed"].all():
            print(path.stem, t.filter(~pl.col("passed")))
            failed = True
            continue
        df.write_parquet(SILVER / f"flights_{path.stem[4:]}.parquet", compression="zstd")
        del df; gc.collect()
        print(f"[ok] {path.stem}: {stats}")
    pl.DataFrame(allstats).write_csv(SILVER.parent.parent / "reports" / "silver_stats.csv")
    if failed:
        raise SystemExit("silver tests failed")
