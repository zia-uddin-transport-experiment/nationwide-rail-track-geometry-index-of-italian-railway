"""
Adds a third curvature resolution (150m/15-point window) between the
existing raw (3-point Menger) and windowed (300m/31pt) resolutions, ensuring additional checks.
Reuses enrich_track_library.rolling_curvature, the same fit used for the 300m column.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import config

sys.path.insert(0, str(Path(__file__).resolve().parent))
from enrich_track_library import rolling_curvature  # noqa: E402

GEOM_PATH = config.POINTS_PARQUET
OUT_DIR = config.OUTPUT_DIR

GROUP_KEYS = ["route_id", "from_station", "to_station"]
MID_WINDOW_PTS = 15  # ~150m at 10m spacing -- the intermediate resolution between 300m windowed and fully raw


def main():
    print(f"Reading {GEOM_PATH.name} (lon/lat/chainage only)...")
    df = pd.read_parquet(GEOM_PATH, columns=GROUP_KEYS + ["chainage_m", "lon", "lat"])
    print(f"  {len(df):,} points, {df[GROUP_KEYS].drop_duplicates().shape[0]:,} segments")

    out = np.full(len(df), np.nan)
    n_groups = 0
    for _, g in df.groupby(GROUP_KEYS, sort=False):
        idx = g.sort_values("chainage_m").index.values
        sub = df.loc[idx]
        out[idx] = rolling_curvature(sub["lon"].to_numpy(), sub["lat"].to_numpy(), MID_WINDOW_PTS)
        n_groups += 1
        if n_groups % 2000 == 0:
            print(f"  ...{n_groups:,} segments processed")

    df["local_curvature_150m"] = out
    result = df[GROUP_KEYS + ["chainage_m", "local_curvature_150m"]]
    out_path = OUT_DIR / "mid_resolution_curvature.parquet"
    result.to_parquet(out_path, index=False)
    print(f"\nSaved {len(result):,} rows -> {out_path}")


if __name__ == "__main__":
    main()
