"""
Clean version of hcbi_segment_features.csv: drops
pre-existing (pre-HCBI-task) columns and internal QA/diagnostic columns,
keeping only the primary index + companion metrics in reading order. Also
drops the 19 degenerate rows.
"""
from pathlib import Path

import pandas as pd

import config

HCBI_DIR = config.OUTPUT_DIR
IN_PATH = HCBI_DIR / "hcbi_segment_features.csv"
OUT_PATH = HCBI_DIR / "HCBI_index.csv"

COLUMNS_TO_KEEP_IN_ORDER = [
    "route_id", "from_station", "to_station", "L_e_m",
    "HCBI", "HCBI_percentile_national", "HCBI_percentile_by_usage_class",
    "GBI", "GBI_percentile_national", "GBI_percentile_by_usage_class",
    "MAC", "P95_curvature", "min_stable_radius_m",
    "curved_length_share_pct", "sharp_curve_exposure_pct",
    "sinuosity", "HCBI_rolling_extreme",
    "reversal_count_raw", "reversal_density_raw_per_km",
    "mean_gradient_signed", "net_grade_raw",
    "k_v_rms", "k_v_mean_abs", "k_v_max_abs",
    "maxspeed_osm_dominant", "usage_osm_dominant",
    "HCBI_raw", "HCBI_mid",
]


def main():
    df = pd.read_csv(IN_PATH)
    df = df[~df["degenerate"]].copy()
    clean = df[COLUMNS_TO_KEEP_IN_ORDER]
    clean.to_csv(OUT_PATH, index=False)
    print(f"{len(df):,} rows (degenerate segments dropped), {len(COLUMNS_TO_KEEP_IN_ORDER)} columns "
          f"(down from {len(pd.read_csv(IN_PATH, nrows=0).columns)})")
    print(f"Saved {OUT_PATH}")


if __name__ == "__main__":
    main()
