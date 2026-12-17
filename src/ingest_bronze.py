"""Bronze: one Parquet per BTS monthly file, columns as received (strings) + lineage.

Reads the CSV straight out of each prezipped file; keeps the 33 columns in config.BTS_COLUMNS.
Run:  python src/ingest_bronze.py
"""
import re
import zipfile
from datetime import datetime, timezone

import polars as pl

from config import BRONZE, BTS_COLUMNS, RAW

PAT = re.compile(r"_(\d{4})_(\d{1,2})\.zip$")


def ingest(force: bool = False) -> pl.DataFrame:
    BRONZE.mkdir(parents=True, exist_ok=True)
    at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    log = []
    for z in sorted(RAW.glob("*.zip"), key=lambda p: tuple(map(int, PAT.search(p.name).groups()))):
        y, m = map(int, PAT.search(z.name).groups())
        out = BRONZE / f"bts_{y}_{m:02d}.parquet"
        if out.exists() and not force:
            log.append({"file": z.name, "rows": pl.scan_parquet(out).select(pl.len()).collect().item(), "skipped": True})
            continue
        with zipfile.ZipFile(z) as zf:
            name = next(n for n in zf.namelist() if n.lower().endswith(".csv"))
            with zf.open(name) as f:
                df = pl.read_csv(f.read(), columns=BTS_COLUMNS, infer_schema_length=0)  # all strings
        df = df.with_columns(pl.lit(z.name).alias("_source_file"), pl.lit(at).alias("_ingested_at"))
        df.write_parquet(out, compression="zstd")
        log.append({"file": z.name, "rows": df.height, "skipped": False})
        print(f"[ok] {out.name}: {df.height:,} rows")
    return pl.DataFrame(log)


if __name__ == "__main__":
    print(ingest())
