"""
Vertical curvature (k_v): windowed quadratic fit to elevation vs.
chainage (reading curvature off the fit, like the existing gradient and
horizontal-curvature approach) instead of double-differencing, which was
expected to amplify noise. Tunnel/bridge elevation is linearly
interpolated upstream, so k_v there reflects that interpolation, not real
geometry -- points are flagged, not excluded.
"""
from pathlib import Path

import numpy as np
import pandas as pd

import config

GEOM_PATH = config.POINTS_PARQUET
HCBI_DIR = config.OUTPUT_DIR
SEGMENT_FEATURES_PATH = HCBI_DIR / "hcbi_segment_features.csv"

GROUP_KEYS = ["route_id", "from_station", "to_station"]
WINDOW_PTS = 21  # ~200m at 10m spacing -- same scale as the existing gradient window
GRADIENT_CEILING = 0.035  # reuse the same physical grade ceiling for the fitted slope term


def rolling_vertical_curvature(chainage: np.ndarray, elev: np.ndarray, win: int) -> np.ndarray:
    """Local quadratic fit z = a*s^2 + b*s + c per window; k_v = 2a / (1+b^2)^1.5, signed (positive = sag/valley, negative = crest/hill)."""
    n = len(chainage)
    s = pd.Series(chainage)
    z = pd.Series(elev)
    s2, s3, s4 = s**2, s**3, s**4
    sz, s2z = s * z, s**2 * z

    def rs(v):
        # min_periods=18 (of 21): a looser window biases the quadratic fit near segment
        # edges (not just isolated spikes); costs 0.84% of network length (1,396/165,667 km).
        return v.rolling(win, center=True, min_periods=18).sum().to_numpy()

    Ss, Ss2, Ss3, Ss4 = rs(s), rs(s2), rs(s3), rs(s4)
    Sz, Ssz, Ss2z = rs(z), rs(sz), rs(s2z)
    cnt = rs(pd.Series(np.ones(n)))

    out = np.full(n, np.nan)
    valid = cnt >= 18
    for i in np.where(valid)[0]:
        A = np.array([[Ss4[i], Ss3[i], Ss2[i]],
                      [Ss3[i], Ss2[i], Ss[i]],
                      [Ss2[i], Ss[i], cnt[i]]])
        b_vec = np.array([Ss2z[i], Ssz[i], Sz[i]])
        try:
            a, b, c = np.linalg.solve(A, b_vec)
            out[i] = (2 * a) / (1 + b**2) ** 1.5
        except np.linalg.LinAlgError:
            out[i] = np.nan
    return out


def main():
    print(f"Reading {GEOM_PATH.name} (elevation, chainage, tunnel/bridge flags)...")
    df = pd.read_parquet(GEOM_PATH, columns=GROUP_KEYS + ["chainage_m", "elevation_m", "is_tunnel", "is_bridge"])
    df = df.sort_values(GROUP_KEYS + ["chainage_m"]).reset_index(drop=True)
    print(f"  {len(df):,} points, {df[GROUP_KEYS].drop_duplicates().shape[0]:,} segments")

    out = np.full(len(df), np.nan)
    n_groups = 0
    for _, g in df.groupby(GROUP_KEYS, sort=False):
        idx = g.sort_values("chainage_m").index.values
        sub = df.loc[idx]
        out[idx] = rolling_vertical_curvature(sub["chainage_m"].to_numpy(), sub["elevation_m"].to_numpy(), WINDOW_PTS)
        n_groups += 1
        if n_groups % 2000 == 0:
            print(f"  ...{n_groups:,} segments processed")

    df["k_v_raw"] = out

    # Spike clean like horizontal curvature: a point >=5x its 11-point neighborhood median
    # is a matrix-solve numerical artifact, not a real vertical curve -- replace with the median.
    grp_kv = df.groupby(GROUP_KEYS, sort=False)["k_v_raw"]
    neighbor_med = grp_kv.transform(lambda s: s.abs().rolling(11, center=True, min_periods=5).median())
    is_spike = df["k_v_raw"].abs() >= 5 * neighbor_med
    n_spike = int(is_spike.sum())
    n_total_valid = int(df["k_v_raw"].notna().sum())
    print(f"\nSpike cleaning: {n_spike:,} / {n_total_valid:,} points ({100*n_spike/n_total_valid:.3f}%) "
          f"flagged as isolated numerical artifacts and replaced with their local neighborhood median")
    sign = np.sign(df["k_v_raw"])
    df["k_v"] = df["k_v_raw"].where(~is_spike, sign * neighbor_med)

    # 1584m: tightest radius in EN 13803 (track-alignment design standard); only 0.084% of
    # open-track length still falls below it after the fixes above (a residual tail, not a bulk correction).
    VC_CEILING_RADIUS_M = 1584.0
    VC_CEILING = 1.0 / VC_CEILING_RADIUS_M
    n_capped = int((df["k_v"].abs() > VC_CEILING).sum())
    print(f"Ceiling clip: {n_capped:,} points exceeded the {VC_CEILING_RADIUS_M:.0f}m EN 13803 "
          f"floor and were clipped to it")
    sign_kv = np.sign(df["k_v"])
    df["k_v"] = df["k_v"].where(df["k_v"].abs() <= VC_CEILING, sign_kv * VC_CEILING)

    df["structure_affected"] = df["is_tunnel"] | df["is_bridge"]

    points_path = HCBI_DIR / "vertical_curvature_points.parquet"
    df[GROUP_KEYS + ["chainage_m", "k_v", "is_tunnel", "is_bridge"]].to_parquet(points_path, index=False)
    print(f"\nSaved {points_path}")

    print("\n=== Sanity check: tunnel/bridge points vs. open track ===")
    open_track = df[~df["structure_affected"]]["k_v"].dropna()
    structure = df[df["structure_affected"]]["k_v"].dropna()
    print(f"  open track:      n={len(open_track):,}  RMS={np.sqrt((open_track**2).mean()):.2e} /m  "
          f"mean|k_v|={open_track.abs().mean():.2e} /m  max|k_v|={open_track.abs().max():.2e} /m")
    print(f"  tunnel/bridge:   n={len(structure):,}  RMS={np.sqrt((structure**2).mean()):.2e} /m  "
          f"mean|k_v|={structure.abs().mean():.2e} /m  max|k_v|={structure.abs().max():.2e} /m")
    ratio = structure.abs().mean() / open_track.abs().mean() if open_track.abs().mean() > 0 else float("nan")
    print(f"  tunnel/bridge mean|k_v| is {ratio:.2f}x the open-track value "
          f"(expect << 1 if the linear-interpolation-artifact hypothesis is correct)")

    print("\n=== National distribution, open track only ===")
    qs = [0.5, 0.75, 0.9, 0.95, 0.99]
    for q in qs:
        print(f"  {q*100:.0f}th percentile |k_v|: {open_track.abs().quantile(q):.3e} /m")

    # Segment summary uses open-track points only, excluding the structure-interpolation artifact.
    seg = df[~df["structure_affected"]].groupby(GROUP_KEYS, sort=False)["k_v"].agg(
        k_v_rms=lambda s: float(np.sqrt((s.dropna() ** 2).mean())) if s.notna().any() else np.nan,
        k_v_mean_abs=lambda s: float(s.dropna().abs().mean()) if s.notna().any() else np.nan,
        k_v_max_abs=lambda s: float(s.dropna().abs().max()) if s.notna().any() else np.nan,
    ).reset_index()
    struct_share = df.groupby(GROUP_KEYS, sort=False)["structure_affected"].mean().reset_index()
    struct_share.columns = GROUP_KEYS + ["structure_point_share"]
    seg = seg.merge(struct_share, on=GROUP_KEYS, how="left")

    deg = pd.read_csv(SEGMENT_FEATURES_PATH, usecols=GROUP_KEYS + ["degenerate"])
    seg = seg.merge(deg, on=GROUP_KEYS, how="left")
    seg.loc[seg["degenerate"], ["k_v_rms", "k_v_mean_abs", "k_v_max_abs"]] = np.nan

    seg_path = HCBI_DIR / "vertical_curvature_segment_summary.csv"
    seg.to_csv(seg_path, index=False)
    print(f"\nSaved {len(seg):,} segments -> {seg_path}")


if __name__ == "__main__":
    main()
