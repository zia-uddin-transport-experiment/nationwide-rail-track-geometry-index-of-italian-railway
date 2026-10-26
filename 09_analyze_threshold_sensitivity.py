"""
Sweeps CURVED_THRESHOLD/SHARP_THRESHOLD candidates (picked in 02_analyze_hcbi_thresholds.py,
never swept until now) and reports how curved/sharp length shares and
reversal density shift. Reuses already-computed curvature data; vectorized
(masked columns + one groupby().sum()) instead of repeated groupby().apply().
"""
from pathlib import Path

import numpy as np
import pandas as pd

import config

GEOM_PATH = config.POINTS_PARQUET
HCBI_DIR = config.OUTPUT_DIR
SIGNED_PATH = HCBI_DIR / "signed_curvature_points.parquet"
SEGMENT_FEATURES_PATH = HCBI_DIR / "hcbi_segment_features.csv"

GROUP_KEYS = ["route_id", "from_station", "to_station"]
CURVATURE_CEILING = 1.0 / 150.0

CURVED_CANDIDATES_M = [1500, 1800, 2000, 2200, 2500]   # current = 2000
SHARP_CANDIDATES_M = [400, 450, 500, 550, 600]          # current = 500
REVERSAL_CANDIDATES_M = [1500, 2000, 2500]              # subset, for the more expensive stateful check


def clean_curvature(df):
    grp = df.groupby(GROUP_KEYS, sort=False)["local_curvature_300m"]
    neighbor_med = grp.transform(lambda s: s.rolling(11, center=True, min_periods=5).median())
    is_spike = (df["local_curvature_300m"] > CURVATURE_CEILING) & (df["local_curvature_300m"] >= 5 * neighbor_med)
    return df["local_curvature_300m"].where(~is_spike, neighbor_med).clip(upper=CURVATURE_CEILING)


def count_reversals(curvature_signed, threshold):
    mask = np.abs(curvature_signed) > threshold
    classified = np.sign(curvature_signed[mask])
    classified = classified[classified != 0]
    if len(classified) < 2:
        return 0
    return int((np.diff(classified) != 0).sum())


def main():
    print("Reading geometry (curvature + chainage)...")
    df = pd.read_parquet(GEOM_PATH, columns=GROUP_KEYS + ["chainage_m", "local_curvature_300m"])
    df = df.sort_values(GROUP_KEYS + ["chainage_m"]).reset_index(drop=True)
    df["k_clean"] = clean_curvature(df)
    df["ds_fwd"] = df.groupby(GROUP_KEYS, sort=False)["chainage_m"].shift(-1) - df["chainage_m"]
    df["ds_fwd"] = df["ds_fwd"].fillna(0).clip(lower=0)

    L_e = df.groupby(GROUP_KEYS, sort=False)["chainage_m"].agg(lambda s: s.max() - s.min())
    deg = pd.read_csv(SEGMENT_FEATURES_PATH, usecols=GROUP_KEYS + ["degenerate"])

    print("\nBuilding masked-length columns for all candidates (vectorized, single pass)...")
    curved_cols, sharp_cols = [], []
    for r_m in CURVED_CANDIDATES_M:
        col = f"ds_curved_{r_m}"
        df[col] = np.where(df["k_clean"] > 1.0 / r_m, df["ds_fwd"], 0.0)
        curved_cols.append(col)
    for r_m in SHARP_CANDIDATES_M:
        col = f"ds_sharp_{r_m}"
        df[col] = np.where(df["k_clean"] > 1.0 / r_m, df["ds_fwd"], 0.0)
        sharp_cols.append(col)

    print("Aggregating (single groupby().sum() call for all candidates)...")
    sums = df.groupby(GROUP_KEYS, sort=False)[curved_cols + sharp_cols].sum()
    shares = sums.div(L_e, axis=0) * 100
    shares = shares.reset_index().merge(deg, on=GROUP_KEYS, how="left")
    shares_nd = shares[~shares["degenerate"]]

    print("\n=== CURVED_THRESHOLD sensitivity (curved_length_share_pct) ===")
    curved_rename = {f"ds_curved_{r}": f"radius<{r}m" for r in CURVED_CANDIDATES_M}
    for r_m in CURVED_CANDIDATES_M:
        s = shares_nd[f"ds_curved_{r_m}"]
        print(f"  radius<{r_m}m: national mean={s.mean():.2f}%  median={s.median():.2f}%")
    curved_corr = shares_nd[[f"ds_curved_{r}" for r in CURVED_CANDIDATES_M]].rename(columns=curved_rename).corr()
    print("\n  pairwise correlation across candidates (segment-level ranking stability):")
    print(curved_corr.round(3).to_string())

    print("\n=== SHARP_THRESHOLD sensitivity (sharp_curve_exposure_pct) ===")
    sharp_rename = {f"ds_sharp_{r}": f"radius<{r}m" for r in SHARP_CANDIDATES_M}
    for r_m in SHARP_CANDIDATES_M:
        s = shares_nd[f"ds_sharp_{r_m}"]
        print(f"  radius<{r_m}m: national mean={s.mean():.2f}%  median={s.median():.2f}%")
    sharp_corr = shares_nd[[f"ds_sharp_{r}" for r in SHARP_CANDIDATES_M]].rename(columns=sharp_rename).corr()
    print("\n  pairwise correlation across candidates (segment-level ranking stability):")
    print(sharp_corr.round(3).to_string())

    shares.to_csv(HCBI_DIR / "threshold_sensitivity_curved_sharp.csv", index=False)

    print("\n=== CURVED_THRESHOLD sensitivity on reversal density (subset of candidates, reuses signed curvature) ===")
    signed = pd.read_parquet(SIGNED_PATH, columns=GROUP_KEYS + ["chainage_m", "curvature_signed_1_per_m"])
    signed = signed.sort_values(GROUP_KEYS + ["chainage_m"])
    rev_results = {}
    for r_m in REVERSAL_CANDIDATES_M:
        thr = 1.0 / r_m
        counts = signed.groupby(GROUP_KEYS, sort=False)["curvature_signed_1_per_m"].apply(
            lambda s: count_reversals(s.to_numpy(), thr))
        rev_results[f"radius<{r_m}m"] = counts
        print(f"  radius<{r_m}m: national mean reversal count={counts.mean():.2f}  median={counts.median():.1f}")

    rev_df = pd.DataFrame(rev_results).reset_index()
    rev_df.columns = GROUP_KEYS + list(rev_results.keys())
    rev_df = rev_df.merge(deg, on=GROUP_KEYS, how="left")
    rev_nd = rev_df[~rev_df["degenerate"]]
    print("\n  pairwise correlation across candidates (segment-level ranking stability):")
    print(rev_nd[list(rev_results.keys())].corr().round(3).to_string())

    rev_df.to_csv(HCBI_DIR / "threshold_sensitivity_reversal.csv", index=False)
    print(f"\nSaved threshold_sensitivity_curved_sharp.csv, threshold_sensitivity_reversal.csv")


if __name__ == "__main__":
    main()
