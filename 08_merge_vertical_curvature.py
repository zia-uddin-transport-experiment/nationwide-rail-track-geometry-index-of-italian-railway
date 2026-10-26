"""
this merge vertical_curvature_segment_summary.csv (07_compute_vertical_curvature.py)
into hcbi_segment_features.csv as permanent columns, same as HCBI_mid earlier.
"""
from pathlib import Path

import numpy as np
import pandas as pd

import config

HCBI_DIR = config.OUTPUT_DIR
MAIN_PATH = HCBI_DIR / "hcbi_segment_features.csv"
VC_PATH = HCBI_DIR / "vertical_curvature_segment_summary.csv"

GROUP_KEYS = ["route_id", "from_station", "to_station"]


def main():
    main_df = pd.read_csv(MAIN_PATH)
    vc = pd.read_csv(VC_PATH)

    new_cols = ["k_v_rms", "k_v_mean_abs", "k_v_max_abs"]
    for c in new_cols:
        if c in main_df.columns:
            main_df = main_df.drop(columns=[c])

    main_df = main_df.merge(vc[GROUP_KEYS + new_cols], on=GROUP_KEYS, how="left")
    main_df.loc[main_df["degenerate"], new_cols] = np.nan

    main_df.to_csv(MAIN_PATH, index=False)
    print(f"Updated {MAIN_PATH} with {new_cols}")
    print(f"non-null k_v_rms: {main_df['k_v_rms'].notna().sum():,} / {len(main_df):,}")
    nd = main_df[~main_df["degenerate"]]
    print(f"\nnational k_v_rms: mean={nd['k_v_rms'].mean():.3e}  median={nd['k_v_rms'].median():.3e}")
    print(f"national k_v_max_abs: mean={nd['k_v_max_abs'].mean():.3e}  median={nd['k_v_max_abs'].median():.3e}")


if __name__ == "__main__":
    main()
