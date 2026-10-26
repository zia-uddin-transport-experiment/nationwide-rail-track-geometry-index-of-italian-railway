"""
This rebuilds segment_features cleanly and consistently from the fully
corrected point-level data (gradient fix + all three curvature fix
passes + duplicate reconciliation combined into one file) -- reuses
aggregate_track_features.py's real aggregate_segment_features()
function directly, so every column (L_e, H_e+/-, G_RMS, G_95, K_bar,
K_95, U_e) is computed by the exact same, already-verified formulas,
not reimplemented or patched column-by-column.
"""
import sys
from pathlib import Path

import pandas as pd

import config

sys.path.insert(0, str(Path(__file__).resolve().parent))
from aggregate_track_features import aggregate_segment_features  # noqa: E402

IN_PATH = config.POINTS_PARQUET
OUT_PATH = config.SEGMENT_FEATURES_CSV


def main():
    print(f"Reading {IN_PATH} ...")
    points_df = pd.read_parquet(IN_PATH)
    print(f"  {len(points_df):,} points, {points_df[['route_id','from_station','to_station']].drop_duplicates().shape[0]:,} segments")

    result = aggregate_segment_features(points_df)
    result.to_csv(OUT_PATH, index=False)
    print(f"Wrote {OUT_PATH}")

    print(f"\nsegments with G_95 > 3.5%: {(result['G_95'] > 0.035).sum()} / {len(result)}")
    k95_valid = result["K_95"].dropna()
    k95_valid = k95_valid[k95_valid > 1e-6]
    print(f"segments with K_95 implying radius < 300m: {(k95_valid > 1/300).sum()} / {len(k95_valid)}")


if __name__ == "__main__":
    main()
