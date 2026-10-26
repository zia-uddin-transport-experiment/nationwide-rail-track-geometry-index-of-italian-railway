"""Per-segment physical-track feature aggregation.

Collapses the enriched per-10m-point track library (produced by
enrich_track_library.py -- corrected elevation, plus local_gradient_200m
and local_curvature_300m already computed at every point) into one row
per (route_id, from_station, to_station) segment, computing the
physics-informed features required by the delay framework: L_e, H_e+,
H_e-, G_RMS, G_95, K_bar, K_95, U_e.

Formulas follow train_delay_framework.docx (paragraphs 128-180):
    L_e       = sum_j ds_j                               segment length
    H_e+      = sum_j max(h_{j+1} - h_j, 0)               cumulative ascent
    H_e-      = sum_j max(h_j - h_{j+1}, 0)               cumulative descent
    G_RMS,e   = sqrt( mean( local_gradient_200m^2 ) )     gradient severity (RMS)
    G_95,e    = Q_0.95(|local_gradient_200m|)             gradient severity (tail)
    K_e       = sum_j local_curvature_300m_j * ds_j
    K_bar_e   = K_e / L_e                                 mean curvature
    K_95,e    = Q_0.95(local_curvature_300m)              curvature severity (tail)
    U_e       = sum_j u_j * ds_j / L_e                    tunnel proportion

G_RMS/G_95/K_bar/K_95 read from the already-windowed local_gradient_200m /
local_curvature_300m columns rather than raw point-to-point differencing:
raw 10m differencing was verified (real data, real numbers, see project
notes) to produce grades and curvatures far beyond real physical limits
(up to 70% grade, <200m curve radius) purely from DEM pixel-quantization
and OSM digitization noise being amplified by too-short a baseline. The
200m/300m windows were the shortest that got all/nearly-all Campania
segments within real Italian rail limits (<=3.5% grade, >=300m radius).
H_e+/H_e- deliberately stay at native ~10m resolution (not windowed) --
widening their baseline would discard real terrain undulation they exist
to measure, unlike gradient/curvature which have an external physical
ceiling to validate a wider window against.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

GROUP_KEYS = ["route_id", "from_station", "to_station"]


def aggregate_segment_features(points_df: pd.DataFrame) -> pd.DataFrame:
    df = points_df.sort_values(GROUP_KEYS + ["chainage_m"]).reset_index(drop=True)
    grp_tmp = df.groupby(GROUP_KEYS, sort=False)

    # Forward-looking interval quantities describe the interval from point
    # i to point i+1, so they are NaN on the last point of every segment.
    df["ds_fwd"] = grp_tmp["chainage_m"].shift(-1) - df["chainage_m"]
    df["delev_fwd"] = grp_tmp["elevation_m"].shift(-1) - df["elevation_m"]
    df["is_tunnel_num"] = df["is_tunnel"].astype(float)

    grp = df.groupby(GROUP_KEYS, sort=False)

    def _agg(group: pd.DataFrame) -> pd.Series:
        L_e = group["chainage_m"].max() - group["chainage_m"].min()
        n_points = len(group)
        delev = group["delev_fwd"].dropna()
        ds = group["ds_fwd"]

        H_plus = float(delev.clip(lower=0).sum())
        H_minus = float((-delev).clip(lower=0).sum())

        grad = group["local_gradient_200m"].dropna()
        if len(grad):
            G_rms = float(np.sqrt((grad**2).mean()))
            G_95 = float(np.percentile(grad.abs(), 95))
        else:
            G_rms, G_95 = np.nan, np.nan

        curv = group["local_curvature_300m"]
        K_e = float((curv * ds).fillna(0).sum())
        K_bar = K_e / L_e if L_e > 0 else np.nan
        curv_valid = curv.dropna()
        K_95 = float(np.percentile(curv_valid, 95)) if len(curv_valid) else np.nan

        U_e = float((group["is_tunnel_num"] * ds).fillna(0).sum() / L_e) if L_e > 0 else np.nan

        return pd.Series({
            "L_e_m": L_e,
            "H_e_plus_m": H_plus,
            "H_e_minus_m": H_minus,
            "G_RMS": G_rms,
            "G_95": G_95,
            "K_bar": K_bar,
            "K_95": K_95,
            "U_e": U_e,
            "n_points": n_points,
            # a segment is unusable downstream (too few points to define a
            # real path, or zero length) -- flagged, not silently dropped,
            # so the join step can decide what to do with it.
            "degenerate": bool(L_e <= 0 or n_points < 2),
        })

    result = grp.apply(_agg, include_groups=False).reset_index()
    return result


def main():
    default_in = Path(__file__).resolve().parent / "enriched_track_library_region15.csv"
    in_path = Path(sys.argv[1]) if len(sys.argv) > 1 else default_in
    out_path = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(__file__).resolve().parent / f"segment_features_{in_path.stem}.csv"

    print(f"Reading {in_path} ...")
    points_df = pd.read_csv(in_path)
    required = {"local_gradient_200m", "local_curvature_300m"}
    missing = required - set(points_df.columns)
    if missing:
        raise SystemExit(f"Input is missing {missing} -- run enrich_track_library.py first, "
                          f"this script no longer computes gradient/curvature from raw points.")
    print(f"  {len(points_df):,} points, {points_df[GROUP_KEYS].drop_duplicates().shape[0]:,} segments")

    result = aggregate_segment_features(points_df)

    n_degenerate = int(result["degenerate"].sum())
    print(f"Aggregated to {len(result):,} segments ({n_degenerate} flagged degenerate).")
    nan_counts = result.drop(columns=["degenerate"]).isna().sum()
    nan_counts = nan_counts[nan_counts > 0]
    if len(nan_counts):
        print("NaN counts by column (expected only on degenerate/near-degenerate segments):")
        print(nan_counts.to_string())

    result.to_csv(out_path, index=False)
    print(f"Wrote {out_path}")

    print("\nSample rows:")
    with pd.option_context("display.width", 200, "display.max_columns", None):
        print(result.sort_values("n_points", ascending=False).head(5))

    print("\nSanity check against real-world ceilings:")
    print(f"  segments with G_RMS > 3.5%: {(result['G_RMS'] > 0.035).sum()} / {len(result)}")
    k95_valid = result["K_95"].dropna()
    k95_valid = k95_valid[k95_valid > 1e-6]
    print(f"  segments with K_95 implying radius < 300m: {(k95_valid > 1/300).sum()} / {len(k95_valid)}")


if __name__ == "__main__":
    main()
