"""
Patching hcbi_segment_features.csv in place: clips GBI to <= 3.5 (TSI INF
Reg. 1299/2014 Sec. 4.2.3.3) and recomputes its percentile columns.
Does NOT re-run 04_compute_hcbi_segment_features.py (would wipe HCBI_mid/k_v_*
columns added afterward); re-run 13_build_clean_index.py after.
"""
from pathlib import Path

import numpy as np
import pandas as pd

import config

HCBI_DIR = config.OUTPUT_DIR
SEG_PATH = HCBI_DIR / "hcbi_segment_features.csv"

GBI_CEILING = 3.5


def main():
    seg = pd.read_csv(SEG_PATH)

    before_over = (seg["GBI"] > GBI_CEILING).sum()
    before_max = seg["GBI"].max()

    seg["GBI"] = seg["GBI"].clip(upper=GBI_CEILING)

    non_degen_idx = seg.index[~seg["degenerate"]]
    seg["GBI_percentile_national"] = np.nan
    seg.loc[non_degen_idx, "GBI_percentile_national"] = seg.loc[non_degen_idx, "GBI"].rank(pct=True) * 100

    seg["GBI_percentile_by_usage_class"] = np.nan
    for usage_val, g in seg.loc[non_degen_idx].groupby("usage_osm_dominant"):
        seg.loc[g.index, "GBI_percentile_by_usage_class"] = g["GBI"].rank(pct=True) * 100

    seg.to_csv(SEG_PATH, index=False)

    print(f"Before: {before_over} segments over GBI={GBI_CEILING} (max {before_max:.4f})")
    print(f"After:  {(seg['GBI'] > GBI_CEILING).sum()} segments over GBI={GBI_CEILING} "
          f"(max {seg['GBI'].max():.4f})")
    print(f"Saved {SEG_PATH}")


if __name__ == "__main__":
    main()
