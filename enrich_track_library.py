"""Enriches a per-point track library CSV with:
  1. Corrected elevation (bilinear sampling + merged-structure-run,
     padded-anchor interpolation -- reuses the actual fixed functions
     from build_track_library.py, not a reimplementation, so this is
     testing the real pipeline code).
  2. A rolling LOCAL gradient at every 10m point, from a ~200m window
     (least-squares slope through every point in the window, not just the
     two ends -- robust to a single noisy point).
  3. A rolling LOCAL curvature at every 10m point, from a ~300m window
     (least-squares circle fit through every point in the window).

Deliberately additive: every original 10m point/row is kept, position
stays at full 10m resolution. Only two new columns are added. This is the
"deep mapping of the whole track" layer -- the per-hop summary features
in aggregate_track_features.py are a separate, coarser rollup derived
from data like this, not a replacement for it.

Both fixes were empirically justified against real limits, not picked to
make numbers smaller:
  - gradient: Italian conventional rail grades don't exceed ~3.5%; a 200m
    window keeps 0/279 Campania segments above that.
  - curvature: minimum practical curve radius is ~300m (absolute) / ~500m
    (typical); a 300m window is the shortest window that gets close to
    clean on both.
  - climb/descent (H_e+/H_e-) is deliberately NOT widened here -- see
    PIPELINE_LESSONS_AND_FIXES.md / conversation notes: widening that
    metric's window discards real terrain undulation it exists to
    measure, unlike gradient/curvature which have an external physical
    ceiling to validate against.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_track_library as btl  # noqa: E402

GROUP_KEYS = ["route_id", "from_station", "to_station"]
GRADIENT_WINDOW_PTS = 21   # ~200m at a 10m step, centered
CURVATURE_WINDOW_PTS = 31  # ~300m at a 10m step, centered
EARTH_R = 6371000.0


def recompute_elevation(df: pd.DataFrame, srtm_datasets) -> np.ndarray:
    """Re-derives corrected elevation for every point using the real,
    now-fixed build_track_library functions -- since lon/lat/chainage/tunnel/bridge are
    already known for every point."""
    out = np.empty(len(df))
    for _, g in df.groupby(GROUP_KEYS, sort=False):
        idx = g.sort_values("chainage_m").index.values
        sub = df.loc[idx]
        points = list(zip(sub.lon, sub.lat, sub.chainage_m, sub.is_tunnel, sub.is_bridge))
        raw = btl.query_elevations([(p[0], p[1]) for p in points], srtm_datasets)
        corrected = btl.fill_structure_elevations(points, raw)
        out[idx] = corrected
    return out


def rolling_gradient(chainage: np.ndarray, elev: np.ndarray, win: int) -> np.ndarray:
    """Least-squares slope through every point in a centered window of
    `win` points -- uses all points, not just the two ends."""
    n = len(chainage)
    half = win // 2
    out = np.full(n, np.nan)
    s = pd.Series(chainage)
    e = pd.Series(elev)
    xy = s * e
    x2 = s * s
    roll = dict(
        n=s.rolling(win, center=True, min_periods=5).count(),
        sx=s.rolling(win, center=True, min_periods=5).sum(),
        sy=e.rolling(win, center=True, min_periods=5).sum(),
        sxy=xy.rolling(win, center=True, min_periods=5).sum(),
        sx2=x2.rolling(win, center=True, min_periods=5).sum(),
    )
    denom = roll["n"] * roll["sx2"] - roll["sx"] ** 2
    with np.errstate(invalid="ignore", divide="ignore"):
        slope = (roll["n"] * roll["sxy"] - roll["sx"] * roll["sy"]) / denom
    return slope.to_numpy()


def rolling_curvature(lon: np.ndarray, lat: np.ndarray, win: int) -> np.ndarray:
    """Least-squares circle fit through every point in a centered window
    of `win` points; curvature = 1/radius. Local flat-earth projection
    referenced to the segment's own first point (fine for the small,
    local windows curvature is computed over)."""
    n = len(lon)
    lon0, lat0 = lon[0], lat[0]
    x = np.radians(lon - lon0) * np.cos(np.radians(lat0)) * EARTH_R
    y = np.radians(lat - lat0) * EARTH_R
    z = x**2 + y**2

    def roll_sum(v):
        return pd.Series(v).rolling(win, center=True, min_periods=5).sum().to_numpy()

    sx, sy, sxy, sx2, sy2, sxz, syz, sz = (
        roll_sum(v) for v in (x, y, x * y, x**2, y**2, x * z, y * z, z)
    )
    cnt = roll_sum(np.ones(n))

    curv = np.full(n, np.nan)
    valid = cnt >= 5
    for i in np.where(valid)[0]:
        # normal equations for A_i=[2x_i,2y_i,1], b_i=z_i: (A^T A) p = A^T b
        A = np.array([[4 * sx2[i], 4 * sxy[i], 2 * sx[i]],
                      [4 * sxy[i], 4 * sy2[i], 2 * sy[i]],
                      [2 * sx[i], 2 * sy[i], cnt[i]]])
        b = np.array([2 * sxz[i], 2 * syz[i], sz[i]])
        try:
            cx, cy, c = np.linalg.solve(A, b)
            r2 = c + cx**2 + cy**2
            curv[i] = 1.0 / np.sqrt(r2) if r2 > 1e-6 else 0.0
        except np.linalg.LinAlgError:
            curv[i] = np.nan
    return curv


def main():
    default_in = Path(__file__).resolve().parent.parent / "track_library" / "track_library_region15.csv"
    in_path = Path(sys.argv[1]) if len(sys.argv) > 1 else default_in
    out_path = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(__file__).resolve().parent / f"enriched_{in_path.stem}.csv"

    print(f"Reading {in_path} ...")
    df = pd.read_csv(in_path)
    print(f"  {len(df):,} points, {df[GROUP_KEYS].drop_duplicates().shape[0]:,} segments")

    print("Recomputing elevation with the fixed bilinear + merged-structure pipeline...")
    srtm_dir = btl.SRTM_DIR
    srtm_datasets = btl.load_srtm_datasets(srtm_dir)
    df["elevation_m"] = recompute_elevation(df, srtm_datasets)

    print("Computing rolling local gradient (~200m window) and curvature (~300m window)...")
    grad_out = np.full(len(df), np.nan)
    curv_out = np.full(len(df), np.nan)
    for _, g in df.groupby(GROUP_KEYS, sort=False):
        idx = g.sort_values("chainage_m").index.values
        sub = df.loc[idx]
        grad_out[idx] = rolling_gradient(sub.chainage_m.to_numpy(), sub.elevation_m.to_numpy(), GRADIENT_WINDOW_PTS)
        curv_out[idx] = rolling_curvature(sub.lon.to_numpy(), sub.lat.to_numpy(), CURVATURE_WINDOW_PTS)
    df["local_gradient_200m"] = grad_out
    df["local_curvature_300m"] = curv_out

    df.to_csv(out_path, index=False)
    print(f"Wrote {out_path}")

    print("\nSanity check against real-world ceilings:")
    g = df["local_gradient_200m"].dropna()
    print(f"  gradient: RMS={np.sqrt((g**2).mean())*100:.2f}%  95th={np.percentile(g.abs(),95)*100:.2f}%  "
          f">3.5%: {(g.abs()>0.035).mean()*100:.2f}% of points")
    k = df["local_curvature_300m"].dropna()
    k = k[k > 1e-6]
    print(f"  curvature: median radius={1/k.median():.0f}m  <300m radius: {(k>1/300).mean()*100:.2f}% of points  "
          f"<500m radius: {(k>1/500).mean()*100:.2f}% of points")


if __name__ == "__main__":
    main()
