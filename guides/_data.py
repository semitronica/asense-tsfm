"""Loading Asense Parquet exports for the guides, shared by every guide."""
import glob
import os
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

DATA = Path(os.environ.get("ASENSE_DATA", Path(__file__).resolve().parents[2] / "asense-dataset" / "data"))


def files(table: str) -> list[str]:
    found = sorted(glob.glob(str(DATA / table / "*.parquet")))
    if not found:
        raise SystemExit(f"No Parquet files for table '{table}' under {DATA}. Set ASENSE_DATA to the export's data folder.")
    return found


def hourly_tilt() -> pd.DataFrame:
    """Hourly tilt (theta, phi in degrees) and temperature, one row per clock hour, NaN where no record came."""
    df = duckdb.sql(f"""
        select time_bucket(interval 1 hour, make_timestamp(time * 1000)) as hour,
               avg(theta / 2 ** 24) as theta_deg, avg(phi / 2 ** 24) as phi_deg, avg(tamb) as temp_c
        from read_parquet({files("data")!r})
        where time > 1.6e12
        group by all order by hour
    """).df().set_index("hour")
    return df.asfreq("1h")


def longest_run(df: pd.DataFrame, start: str, end: str, max_gap_h: int = 3) -> pd.DataFrame:
    """The longest stretch between start and end with no gap over max_gap_h hours; short gaps are interpolated."""
    part = df.loc[start:end]
    ok = part["theta_deg"].notna().to_numpy()
    best, run_start, gap = (0, 0, 0), None, 0
    for i, v in enumerate(ok):
        if v:
            run_start = i if run_start is None else run_start
            gap = 0
            if i - run_start + 1 > best[0]:
                best = (i - run_start + 1, run_start, i)
        else:
            gap += 1
            if gap > max_gap_h:
                run_start, gap = None, 0
    _, a, b = best
    return part.iloc[a : b + 1].interpolate(limit=max_gap_h)


def mae(a, b) -> float:
    return float(np.mean(np.abs(np.asarray(a) - np.asarray(b))))
