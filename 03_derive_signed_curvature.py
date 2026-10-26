"""
Derives signed curvature by dropping the abs() from
build_track_library.menger_curvature's cross product -- validated by
checking abs(signed) == curvature_1_per_m elementwise. Produces raw and
windowed (31-pt) signed curvature, plus per-segment sign-reversal counts.
"""
from pathlib import Path

import numpy as np
import pandas as pd

import config

GEOM_PATH = config.POINTS_PARQUET
OUT_DIR = config.OUTPUT_DIR

GROUP_KEYS = ["route_id", "from_station", "to_station"]
CURVATURE_WINDOW_PTS = 31  # matches local_curvature_300m's own window
EARTH_R = 6371000.0
CURVED_THRESHOLD = 1.0 / 2000.0  # chosen in 02_analyze_hcbi_thresholds.py


def haversine_m(lon1, lat1, lon2, lat2):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dphi, dl = np.radians(lat2 - lat1), np.radians(lon2 - lon1)
    a = np.sin(dphi / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * EARTH_R * np.arcsin(np.sqrt(a))


def signed_menger_curvature_vec(lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
    """Vectorized signed 3-point Menger curvature (same convention as build_track_library.menger_curvature, with abs() dropped). Endpoints are 0."""
    n = len(lon)
    out = np.zeros(n)
    if n < 3:
        return out

    # p1, p2, p3 = previous/current/next point of each triple; p1 is the local flat-earth origin
    lon1, lat1 = lon[:-2], lat[:-2]
    lon2, lat2 = lon[1:-1], lat[1:-1]
    lon3, lat3 = lon[2:], lat[2:]

    bx = haversine_m(lon1, lat1, lon2, lat1) * np.where(lon2 >= lon1, 1.0, -1.0)
    by = haversine_m(lon1, lat1, lon1, lat2) * np.where(lat2 >= lat1, 1.0, -1.0)
    cx = haversine_m(lon1, lat1, lon3, lat1) * np.where(lon3 >= lon1, 1.0, -1.0)
    cy = haversine_m(lon1, lat1, lon1, lat3) * np.where(lat3 >= lat1, 1.0, -1.0)

    ab = np.sqrt(bx**2 + by**2)
    bc = np.sqrt((cx - bx) ** 2 + (cy - by) ** 2)
    ca = np.sqrt(cx**2 + cy**2)
    denom = ab * bc * ca

    signed_area2 = bx * cy - cx * by
    with np.errstate(invalid="ignore", divide="ignore"):
        curv = np.where(denom > 0, 2 * signed_area2 / np.where(denom == 0, 1.0, denom), 0.0)
    out[1:-1] = curv
    return out


def windowed_sign(curvature_signed_raw: np.ndarray, win: int) -> np.ndarray:
    roll_sum = pd.Series(curvature_signed_raw).rolling(win, center=True, min_periods=5).sum().to_numpy()
    return np.sign(roll_sum)


def count_reversals(curvature_signed: np.ndarray, threshold: float) -> int:
    """Counts sign changes between consecutive points exceeding threshold; sub-threshold points are skipped (not "straight"), avoiding spurious flips from near-zero noise."""
    mask = np.abs(curvature_signed) > threshold
    classified = np.sign(curvature_signed[mask])
    classified = classified[classified != 0]
    if len(classified) < 2:
        return 0
    return int((np.diff(classified) != 0).sum())


def main():
    print(f"Reading {GEOM_PATH.name} (columns: keys, chainage_m, lon, lat, curvature_1_per_m, local_curvature_300m)...")
    df = pd.read_parquet(
        GEOM_PATH,
        columns=GROUP_KEYS + ["chainage_m", "lon", "lat", "curvature_1_per_m", "local_curvature_300m"],
    )
    print(f"  {len(df):,} points, {df[GROUP_KEYS].drop_duplicates().shape[0]:,} segments")

    curv_signed_raw = np.empty(len(df))
    curv_signed_windowed = np.empty(len(df))
    reversal_rows = []

    n_groups = 0
    for keys, g in df.groupby(GROUP_KEYS, sort=False):
        idx = g.sort_values("chainage_m").index.values
        sub = df.loc[idx]

        raw = signed_menger_curvature_vec(sub["lon"].to_numpy(), sub["lat"].to_numpy())
        curv_signed_raw[idx] = raw

        sign_w = windowed_sign(raw, CURVATURE_WINDOW_PTS)
        windowed = sign_w * sub["local_curvature_300m"].to_numpy()
        windowed = np.nan_to_num(windowed, nan=0.0)
        curv_signed_windowed[idx] = windowed

        rev_raw = count_reversals(raw, CURVED_THRESHOLD)
        rev_windowed = count_reversals(windowed, CURVED_THRESHOLD)
        route_id, from_station, to_station = keys
        reversal_rows.append({
            "route_id": route_id, "from_station": from_station, "to_station": to_station,
            "reversal_count_raw": rev_raw, "reversal_count_windowed": rev_windowed,
        })
        n_groups += 1
        if n_groups % 2000 == 0:
            print(f"  ...{n_groups:,} segments processed")

    df["curvature_signed_1_per_m"] = curv_signed_raw
    df["local_curvature_300m_signed"] = curv_signed_windowed

    print("\n=== MANDATORY VALIDATION: abs(curvature_signed_1_per_m) == curvature_1_per_m ? ===")
    diff = (df["curvature_signed_1_per_m"].abs() - df["curvature_1_per_m"]).abs()
    print(f"  max diff: {diff.max():.3e}")
    n_mismatch = int((diff > 1e-6).sum())
    print(f"  mismatches (diff > 1e-6): {n_mismatch:,} / {len(df):,} ({100*n_mismatch/len(df):.4f}%)")
    if n_mismatch > 0:
        print("  WARNING: signed derivation does not exactly reproduce curvature_1_per_m -- investigate before proceeding.")
    else:
        print("  PASSED: signed derivation is formula-identical to the trusted original.")

    out_points = df[GROUP_KEYS + ["chainage_m", "curvature_signed_1_per_m", "local_curvature_300m_signed"]]
    points_path = OUT_DIR / "signed_curvature_points.parquet"
    out_points.to_parquet(points_path, index=False)
    print(f"\nSaved {len(out_points):,} rows -> {points_path}")

    reversal_df = pd.DataFrame(reversal_rows)
    reversal_path = OUT_DIR / "reversal_counts_by_segment.csv"
    reversal_df.to_csv(reversal_path, index=False)
    print(f"Saved {len(reversal_df):,} segments -> {reversal_path}")
    print(f"\nReversal count summary: raw mean={reversal_df['reversal_count_raw'].mean():.2f} "
          f"max={reversal_df['reversal_count_raw'].max()}, "
          f"windowed mean={reversal_df['reversal_count_windowed'].mean():.2f} "
          f"max={reversal_df['reversal_count_windowed'].max()}")


if __name__ == "__main__":
    main()
