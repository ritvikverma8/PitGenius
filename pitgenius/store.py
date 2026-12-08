"""Parquet copies of the cleaned tables: same data as the CSVs, much faster to load.

The cleaning step writes CSVs (human-readable); `python -m pitgenius store` writes a .parquet next to
each one. dataset.load() uses a Parquet file only when it is at least as new as its CSV, so a stale
store is never read.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from .config import DATA_CLEAN

TABLES = ["races", "driver_race", "laps_clean", "pit_stops", "events"]


def build(clean_dir: Path = DATA_CLEAN, log=print):
    """Write <table>.parquet for every cleaned CSV and check the round trip is exact."""
    for name in TABLES:
        csv = clean_dir / f"{name}.csv"
        df = pd.read_csv(csv, low_memory=False)
        pq = csv.with_suffix(".parquet")
        df.to_parquet(pq, index=False)
        back = pd.read_parquet(pq)
        obj = back.select_dtypes("object").columns       # Parquet returns None where CSV gives NaN
        back[obj] = back[obj].where(back[obj].notna(), np.nan)
        pd.testing.assert_frame_equal(df, back, check_dtype=True)
        log(f"{pq.name}: {len(df):,} rows, {csv.stat().st_size / 1e6:.1f} MB csv -> {pq.stat().st_size / 1e6:.1f} MB parquet")
