"""
Builds HCBI (curvature) and GBI (gradient) burden indices plus
companion metrics per (route_id, from_station, to_station) segment, from
point-level geometry and the existing segment/reversal/line-class tables.
Writes hcbi_segment_features.csv; degenerate segments (as mentioned in previous files) are nulled, not recomputed.
"""
from pathlib import Path

import numpy as np
import pandas as pd

import config

GEOM_PATH = config.POINTS_PARQUET
SEGMENT_FEATURES_PATH = config.SEGMENT_FEATURES_CSV
HCBI_DIR = config.OUTPUT_DIR
SIGNED_POINTS_PATH = HCBI_DIR / "signed_curvature_points.parquet"
REVERSALS_PATH = HCBI_DIR / "reversal_counts_by_segment.csv"
LINE_CLASS_PATH = HCBI_DIR / "line_class_osm.csv"
OUT_PATH = HCBI_DIR / "hcbi_segment_features.csv"

GROUP_KEYS = ["route_id", "from_station", "to_station"]

GRADIENT_CEILING = 0.035
CURVATURE_CEILING = 1.0 / 150.0
# 150m = EU TSI INF Reg. 1299/2014 s.4.2.3.4 regulatory floor (not 300m, which was too
# strict and would clip real curves; the old 300m-based fix was never applied upstream, so no real data was lost by it).
CURVED_THRESHOLD = 1.0 / 2000.0   # chosen in 02_analyze_hcbi_thresholds.py
SHARP_THRESHOLD = 1.0 / 500.0     # chosen in 02_analyze_hcbi_thresholds.py
R0 = 1000.0                       # HCBI reference radius
G0 = 0.01                         # GBI reference grade (10 per mille)
ROLLING_WINDOW_PTS = 300          # ~3km at 10m spacing, HCBI rolling-window extreme
EARTH_R = 6371000.0


def haversine_m(lon1, lat1, lon2, lat2):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dphi, dl = np.radians(lat2 - lat1), np.radians(lon2 - lon1)
    a = np.sin(dphi / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * EARTH_R * np.arcsin(np.sqrt(a))


def hcbi_from_kappa2_mean(mean_k2: float) -> float:
    return R0 * np.sqrt(mean_k2)


def clean_curvature_spikes(df: pd.DataFrame) -> pd.Series:
    """Fixes isolated circle-fit blowups in local_curvature_300m (e.g. a 94m-radius
    reading surrounded by 1900m+ neighbors). 69.7% over-ceiling points are such
    spikes (>=5x local 11-pt median). uncorrected, RMS amplifies them and shifts
    national median HCBI from 0.824 to 0.749. Fix: replace with the 11-point neighborhood median."""
    grp = df.groupby(GROUP_KEYS, sort=False)["local_curvature_300m"]
    neighbor_med = grp.transform(lambda s: s.rolling(11, center=True, min_periods=5).median())
    is_spike = (df["local_curvature_300m"] > CURVATURE_CEILING) & \
               (df["local_curvature_300m"] >= 5 * neighbor_med)
    n_spike = int(is_spike.sum())
    n_over = int((df["local_curvature_300m"] > CURVATURE_CEILING).sum())
    print(f"  curvature spike cleaning: {n_spike:,} / {n_over:,} ({100*n_spike/n_over:.1f}%) "
          f"over-ceiling points flagged as isolated numerical artifacts and replaced "
          f"with their local neighborhood median")
    return df["local_curvature_300m"].where(~is_spike, neighbor_med)


def aggregate_hcbi(points_df: pd.DataFrame) -> pd.DataFrame:
    df = points_df.sort_values(GROUP_KEYS + ["chainage_m"]).reset_index(drop=True)
    df["local_curvature_300m"] = clean_curvature_spikes(df)
    df["local_curvature_300m_clipped"] = df["local_curvature_300m"].clip(upper=CURVATURE_CEILING)
    df["curvature_1_per_m_clipped"] = df["curvature_1_per_m"].clip(upper=CURVATURE_CEILING)
    df["local_gradient_200m_clipped"] = df["local_gradient_200m"].clip(lower=-GRADIENT_CEILING, upper=GRADIENT_CEILING)

    grp_tmp = df.groupby(GROUP_KEYS, sort=False)
    df["ds_fwd"] = grp_tmp["chainage_m"].shift(-1) - df["chainage_m"]

    grp = df.groupby(GROUP_KEYS, sort=False)

    def _agg(group: pd.DataFrame) -> pd.Series:
        k = group["local_curvature_300m_clipped"].dropna()
        k_raw = group["curvature_1_per_m_clipped"].dropna()
        ds = group["ds_fwd"]
        n_points = len(group)

        if len(k) == 0:
            return pd.Series({c: np.nan for c in METRIC_COLS})

        hcbi = hcbi_from_kappa2_mean((k**2).mean())
        hcbi_raw = hcbi_from_kappa2_mean((k_raw**2).mean()) if len(k_raw) else np.nan
        mac = float(k.mean())
        p95 = float(np.percentile(k, 95))
        min_radius = 1.0 / k.max() if k.max() > 0 else np.nan
        min_radius_raw = 1.0 / k_raw.max() if len(k_raw) and k_raw.max() > 0 else np.nan

        curved_len = float((ds[group["local_curvature_300m_clipped"] > CURVED_THRESHOLD]).fillna(0).sum())
        sharp_len = float((ds[group["local_curvature_300m_clipped"] > SHARP_THRESHOLD]).fillna(0).sum())
        L_e = float(group["chainage_m"].max() - group["chainage_m"].min())
        curved_share = 100 * curved_len / L_e if L_e > 0 else np.nan
        sharp_share = 100 * sharp_len / L_e if L_e > 0 else np.nan

        first = group.iloc[0]
        last = group.iloc[-1]
        straight_dist = haversine_m(first["lon"], first["lat"], last["lon"], last["lat"])
        sinuosity = L_e / straight_dist if straight_dist > 0 else np.nan

        # local_curvature_300m is NaN at each segment's edges; if every ROLLING_WINDOW_PTS
        # window touches an edge, roll_mean is all-NaN -- fall back to the whole-segment HCBI
        # instead of a spurious NaN/warning.
        kappa2 = (group["local_curvature_300m_clipped"] ** 2).to_numpy()
        if n_points >= ROLLING_WINDOW_PTS:
            roll_mean = pd.Series(kappa2).rolling(ROLLING_WINDOW_PTS, min_periods=ROLLING_WINDOW_PTS).mean()
            roll_vals = roll_mean.to_numpy()
            if np.isnan(roll_vals).all():
                hcbi_extreme = hcbi
            else:
                hcbi_extreme = hcbi_from_kappa2_mean(np.nanmax(roll_vals))
        else:
            hcbi_extreme = hcbi  # segment shorter than the window: extreme == whole-segment HCBI

        grad = group["local_gradient_200m_clipped"].dropna()
        mean_gradient_signed = float(grad.mean()) if len(grad) else np.nan

        return pd.Series({
            "HCBI": hcbi, "HCBI_raw": hcbi_raw, "MAC": mac, "P95_curvature": p95,
            "min_stable_radius_m": min_radius, "min_stable_radius_raw_m": min_radius_raw,
            "curved_length_share_pct": curved_share,
            "sharp_curve_exposure_pct": sharp_share, "sinuosity": sinuosity,
            "HCBI_rolling_extreme": hcbi_extreme, "mean_gradient_signed": mean_gradient_signed,
        })

    result = grp.apply(_agg, include_groups=False).reset_index()
    return result


METRIC_COLS = ["HCBI", "HCBI_raw", "MAC", "P95_curvature", "min_stable_radius_m",
               "min_stable_radius_raw_m", "curved_length_share_pct", "sharp_curve_exposure_pct",
               "sinuosity", "HCBI_rolling_extreme", "mean_gradient_signed"]


def gradient_direction_consistency_check(seg: pd.DataFrame) -> None:
    """Verifies mean_gradient_signed flips sign correctly for station pairs with both directed segments (A,B) and (B,A)."""
    # Dedupe to one value per physical (from_station, to_station) pair first -- otherwise
    # keyed.loc[(b, a)] returns multiple rows and gets silently skipped (bug caught here:
    # the unduped version reported zero reversed pairs despite 2,965 genuinely existing).
    keyed = seg.groupby(["from_station", "to_station"])["mean_gradient_signed"].mean()
    pairs = []
    seen = set()
    for (a, b), val_ab in keyed.items():
        if (b, a) in seen or (a, b) in seen:
            continue
        if (b, a) in keyed.index:
            val_ba = keyed.loc[(b, a)]
            if pd.notna(val_ab) and pd.notna(val_ba):
                pairs.append((val_ab, val_ba))
        seen.add((a, b))
    if not pairs:
        print("Gradient direction check: no reversed-direction pairs found to check.")
        return
    ab = np.array([p[0] for p in pairs])
    ba = np.array([p[1] for p in pairs])
    corr = np.corrcoef(ab, -ba)[0, 1]
    agree_rate = float((np.sign(ab) != np.sign(ba)).mean())  # expect signs to FLIP (ab positive <-> ba negative)
    print(f"Gradient direction check: {len(pairs):,} reversed-direction pairs checked. "
          f"corr(mean_gradient_signed(A,B), -mean_gradient_signed(B,A)) = {corr:.4f} "
          f"(expect close to +1.0); sign-flip rate = {100*agree_rate:.1f}% (expect close to 100%)")


def main():
    print(f"Reading {GEOM_PATH.name} (point-level geometry)...")
    points_df = pd.read_parquet(
        GEOM_PATH,
        columns=GROUP_KEYS + ["chainage_m", "lon", "lat", "curvature_1_per_m", "local_curvature_300m", "local_gradient_200m"],
    )
    print(f"  {len(points_df):,} points, {points_df[GROUP_KEYS].drop_duplicates().shape[0]:,} segments")

    print("Aggregating HCBI + companion metrics per segment...")
    hcbi = aggregate_hcbi(points_df)

    print(f"Reading existing segment table {SEGMENT_FEATURES_PATH.name} (L_e_m, G_RMS, H_e+/-, degenerate)...")
    seg = pd.read_csv(SEGMENT_FEATURES_PATH)
    seg = seg.merge(hcbi, on=GROUP_KEYS, how="left")

    print(f"Reading 03_derive_signed_curvature outputs: {REVERSALS_PATH.name}...")
    reversals = pd.read_csv(REVERSALS_PATH)
    seg = seg.merge(reversals, on=GROUP_KEYS, how="left")
    seg["reversal_density_raw_per_km"] = seg["reversal_count_raw"] / (seg["L_e_m"] / 1000.0)
    seg["reversal_density_windowed_per_km"] = seg["reversal_count_windowed"] / (seg["L_e_m"] / 1000.0)

    if LINE_CLASS_PATH.exists():
        print(f"Reading 01_extract_line_class_osm output: {LINE_CLASS_PATH.name}...")
        line_class = pd.read_csv(LINE_CLASS_PATH)
        seg = seg.merge(line_class, on=["from_station", "to_station"], how="left")
    else:
        print(f"WARNING: {LINE_CLASS_PATH.name} not found -- run 01_extract_line_class_osm.py first. "
              f"Proceeding without line-class columns.")

    # GBI mirrors HCBI's RMS/reference-scale structure; G_RMS is reused from aggregate_track_features.py, not recomputed.
    seg["GBI"] = seg["G_RMS"] / G0
    # GBI_CEILING = 3.5: TSI INF Reg. 1299/2014 Sec. 4.2.3.3 envelope (35 mm/m); 12 segments exceeded it (up to 23.21) -- see METHODOLOGY.md.
    GBI_CEILING = 3.5
    seg["GBI"] = seg["GBI"].clip(upper=GBI_CEILING)
    seg["net_grade_raw"] = (seg["H_e_plus_m"] - seg["H_e_minus_m"]) / seg["L_e_m"]

    print("\nGradient direction check")
    gradient_direction_consistency_check(seg)

    print("\nNational empirical percentile benchmarking (rank-based, not min-max)")
    non_degen_idx = seg.index[~seg["degenerate"]]
    # Rank only among non-degenerate rows -- ranking the full column first would let a
    # spurious near-degenerate value distort everyone else's percentile.
    seg["HCBI_percentile_national"] = np.nan
    seg["GBI_percentile_national"] = np.nan
    seg.loc[non_degen_idx, "HCBI_percentile_national"] = seg.loc[non_degen_idx, "HCBI"].rank(pct=True) * 100
    seg.loc[non_degen_idx, "GBI_percentile_national"] = seg.loc[non_degen_idx, "GBI"].rank(pct=True) * 100
    print(f"  computed over {len(non_degen_idx):,} non-degenerate segments "
          f"({int(seg['degenerate'].sum())} degenerate segments excluded from the ranking basis entirely)")

    # usage_osm_dominant gives a clean main/branch split with 100% coverage among routable segments (verified in 01_extract_line_class_osm.py).
    if "usage_osm_dominant" in seg.columns:
        usage_coverage = seg.loc[non_degen_idx, "usage_osm_dominant"].notna().mean()
        print(f"\nClass-specific percentile by usage_osm_dominant "
              f"({100*usage_coverage:.1f}% of non-degenerate segments have a usage class)")
        seg["HCBI_percentile_by_usage_class"] = np.nan
        seg["GBI_percentile_by_usage_class"] = np.nan
        for usage_val, g in seg.loc[non_degen_idx].groupby("usage_osm_dominant"):
            seg.loc[g.index, "HCBI_percentile_by_usage_class"] = g["HCBI"].rank(pct=True) * 100
            seg.loc[g.index, "GBI_percentile_by_usage_class"] = g["GBI"].rank(pct=True) * 100
            print(f"  usage={usage_val}: {len(g):,} segments ranked within class")
    else:
        print("\nline_class_osm.csv not merged in -- class-specific percentile skipped, "
              "national-only percentile stands (run 01_extract_line_class_osm.py first).")

    # Degenerate segments: null every column this script added (diffed against the original file's columns).
    new_cols = [c for c in seg.columns if c not in pd.read_csv(SEGMENT_FEATURES_PATH, nrows=0).columns]
    seg.loc[seg["degenerate"], new_cols] = np.nan

    seg.to_csv(OUT_PATH, index=False)
    print(f"\nSaved {len(seg):,} segments -> {OUT_PATH}")

    print("\nSummary stats (non-degenerate segments):")
    nd = seg[~seg["degenerate"]]
    for col in ["HCBI", "HCBI_raw", "GBI", "MAC", "P95_curvature", "min_stable_radius_m",
                "min_stable_radius_raw_m", "curved_length_share_pct", "sharp_curve_exposure_pct",
                "sinuosity", "HCBI_rolling_extreme", "reversal_density_raw_per_km"]:
        s = nd[col].dropna()
        print(f"  {col:<28s} mean={s.mean():.4f}  median={s.median():.4f}  max={s.max():.4f}")

    floor_m = 1.0 / CURVATURE_CEILING
    floor_hit_pct = 100 * (nd["min_stable_radius_m"] <= floor_m + 1e-6).mean()
    print(f"\n  min_stable_radius_m floor-hit rate (=={floor_m:.0f}m, ceiling-clipped point present): {floor_hit_pct:.2f}%")


if __name__ == "__main__":
    main()
