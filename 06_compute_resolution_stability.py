"""
3-way window/chord sensitivity check (requires >=3 values): raw
(curvature_1_per_m, 3-pt Menger), mid (150m/15pt,
05_compute_mid_resolution_curvature.py), and windowed (300m/31pt,
local_curvature_300m, spike-cleaned).
"""
from pathlib import Path

import numpy as np
import pandas as pd

import config

GEOM_PATH = config.POINTS_PARQUET
HCBI_DIR = config.OUTPUT_DIR
MID_PATH = HCBI_DIR / "mid_resolution_curvature.parquet"
SEGMENT_FEATURES_PATH = HCBI_DIR / "hcbi_segment_features.csv"
GROUP_KEYS = ["route_id", "from_station", "to_station"]
CURVATURE_CEILING = 1.0 / 150.0
R0 = 1000.0


def main():
    print("Reading geometry + mid-resolution files...")
    df = pd.read_parquet(GEOM_PATH, columns=GROUP_KEYS + ["chainage_m", "curvature_1_per_m", "local_curvature_300m"])
    mid = pd.read_parquet(MID_PATH, columns=GROUP_KEYS + ["chainage_m", "local_curvature_150m"])
    df = df.merge(mid, on=GROUP_KEYS + ["chainage_m"], how="left")
    df = df.sort_values(GROUP_KEYS + ["chainage_m"]).reset_index(drop=True)

    # Same spike-cleaning as the main pipeline, applied here to the windowed column.
    grp = df.groupby(GROUP_KEYS, sort=False)["local_curvature_300m"]
    neighbor_med = grp.transform(lambda s: s.rolling(11, center=True, min_periods=5).median())
    is_spike = (df["local_curvature_300m"] > CURVATURE_CEILING) & (df["local_curvature_300m"] >= 5 * neighbor_med)
    df["k_windowed"] = df["local_curvature_300m"].where(~is_spike, neighbor_med).clip(upper=CURVATURE_CEILING)
    df["k_raw"] = df["curvature_1_per_m"].clip(upper=CURVATURE_CEILING)
    df["k_mid"] = df["local_curvature_150m"].clip(upper=CURVATURE_CEILING)

    print("Aggregating HCBI at all 3 resolutions per segment...")

    def hcbi_of(col):
        return df.groupby(GROUP_KEYS, sort=False)[col].apply(lambda s: R0 * np.sqrt(np.nanmean(s.to_numpy() ** 2)))

    seg = pd.DataFrame({
        "HCBI_raw": hcbi_of("k_raw"),
        "HCBI_mid": hcbi_of("k_mid"),
        "HCBI_windowed": hcbi_of("k_windowed"),
    }).reset_index()

    deg = pd.read_csv(SEGMENT_FEATURES_PATH, usecols=GROUP_KEYS + ["degenerate"])
    seg = seg.merge(deg, on=GROUP_KEYS, how="left")
    nd = seg[~seg["degenerate"]].dropna()

    pairs = [("raw", "mid"), ("mid", "windowed"), ("raw", "windowed")]
    rows = []
    for a, b in pairs:
        r = nd[f"HCBI_{a}"].corr(nd[f"HCBI_{b}"])
        rows.append({"Resolution pair": f"{a} vs {b}", "Pearson r": round(r, 3)})

    out = pd.DataFrame(rows)
    print(out.to_string(index=False))
    out.to_csv(HCBI_DIR / "resolution_stability_3way.csv", index=False)
    print(f"\nSaved {HCBI_DIR / 'resolution_stability_3way.csv'}")

    seg.to_csv(HCBI_DIR / "hcbi_3resolution_segment_values.csv", index=False)

    # HCBI_mid is now a permanent companion column (same treatment as HCBI/HCBI_raw), not just a sensitivity-check artifact.
    print(f"\nMerging HCBI_mid into {SEGMENT_FEATURES_PATH.name} as a permanent column...")
    main_idx = pd.read_csv(SEGMENT_FEATURES_PATH)
    if "HCBI_mid" in main_idx.columns:
        main_idx = main_idx.drop(columns=["HCBI_mid"])
    main_idx = main_idx.merge(seg[GROUP_KEYS + ["HCBI_mid"]], on=GROUP_KEYS, how="left")
    main_idx.loc[main_idx["degenerate"], "HCBI_mid"] = np.nan
    main_idx.to_csv(SEGMENT_FEATURES_PATH, index=False)
    print(f"Updated {SEGMENT_FEATURES_PATH} with HCBI_mid ({main_idx['HCBI_mid'].notna().sum():,} non-null values)")


if __name__ == "__main__":
    main()
