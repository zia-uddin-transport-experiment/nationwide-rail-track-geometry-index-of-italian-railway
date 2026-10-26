"""
Validates hcbi_segment_features.csv: correlation checks, two-resolution
stability, degenerate handling, join match-rate, a Brenner Pass real-world
sanity check, min-radius clip-floor frequency, and top reversal-density
segments for manual review.
"""
from pathlib import Path

import numpy as np
import pandas as pd

import config

HCBI_DIR = config.OUTPUT_DIR
HCBI_FEATURES_PATH = HCBI_DIR / "hcbi_segment_features.csv"
TRAIN_WITH_HCBI_PATH = HCBI_DIR / "joined_legs_national_train_with_hcbi_routeexact.parquet"
HOLDOUT_WITH_HCBI_PATH = HCBI_DIR / "joined_legs_national_holdout_with_hcbi_routeexact.parquet"
OUT_PATH = HCBI_DIR / "hcbi_validation_summary.csv"

BRENNER_LINE = [
    "VENEZIA SANTA LUCIA", "VENEZIA MESTRE", "PADOVA", "VICENZA",
    "VERONA PORTA NUOVA", "ROVERETO", "TRENTO", "BOLZANO",
    "BRESSANONE", "FORTEZZA", "BRENNERO",
]


def spearman(a, b):
    ra = pd.Series(a).rank()
    rb = pd.Series(b).rank()
    return float(np.corrcoef(ra, rb)[0, 1])


def top_decile_overlap(a: pd.Series, b: pd.Series) -> float:
    n = int(len(a) * 0.10)
    top_a = set(a.sort_values(ascending=False).head(n).index)
    top_b = set(b.sort_values(ascending=False).head(n).index)
    return 100 * len(top_a & top_b) / n if n > 0 else float("nan")


def main():
    print(f"Reading {HCBI_FEATURES_PATH.name} ...")
    seg = pd.read_csv(HCBI_FEATURES_PATH)
    nd = seg[~seg["degenerate"]].copy()
    summary_rows = []

    print("\n=== 1. Correlation checks ===")
    for other in ["MAC", "P95_curvature", "sharp_curve_exposure_pct"]:
        pair = nd[["HCBI", other]].dropna()
        pear = float(pair["HCBI"].corr(pair[other]))
        print(f"  HCBI vs {other}: Pearson r = {pear:.4f}  (n={len(pair):,})")
        summary_rows.append({"check": f"HCBI_vs_{other}_pearson", "value": pear})
    pair = nd[["HCBI", "sinuosity"]].dropna()
    pear_sin = float(pair["HCBI"].corr(pair["sinuosity"]))
    print(f"  HCBI vs sinuosity: Pearson r = {pear_sin:.4f}  (n={len(pair):,}) "
          f"-- expect positive, well below the MAC/P95/sharp-exposure correlations above "
          f"(discriminant validity: HCBI should not just be reporting sinuosity)")
    summary_rows.append({"check": "HCBI_vs_sinuosity_pearson", "value": pear_sin})

    print("\n=== 2. Two-resolution stability ===")
    pair = nd[["HCBI", "HCBI_raw"]].dropna()
    pear = float(pair["HCBI"].corr(pair["HCBI_raw"]))
    sp = spearman(pair["HCBI"], pair["HCBI_raw"])
    ov = top_decile_overlap(pair["HCBI"], pair["HCBI_raw"])
    print(f"  HCBI (windowed) vs HCBI_raw: Pearson={pear:.4f} Spearman={sp:.4f} "
          f"top-decile overlap={ov:.1f}%")
    summary_rows += [{"check": "HCBI_vs_HCBI_raw_pearson", "value": pear},
                      {"check": "HCBI_vs_HCBI_raw_spearman", "value": sp},
                      {"check": "HCBI_vs_HCBI_raw_top_decile_overlap_pct", "value": ov}]

    pair = nd[["min_stable_radius_m", "min_stable_radius_raw_m"]].dropna()
    pear = float(pair["min_stable_radius_m"].corr(pair["min_stable_radius_raw_m"]))
    print(f"  min_stable_radius_m (windowed) vs raw: Pearson={pear:.4f} "
          f"-- windowed generally OVERSTATES the minimum radius (understates peak sharpness) "
          f"relative to raw, an expected consequence of smoothing, not a bug")
    summary_rows.append({"check": "min_radius_windowed_vs_raw_pearson", "value": pear})

    pair = nd[["reversal_density_raw_per_km", "reversal_density_windowed_per_km"]].dropna()
    pear = float(pair["reversal_density_raw_per_km"].corr(pair["reversal_density_windowed_per_km"]))
    print(f"  reversal_density raw vs windowed: Pearson={pear:.4f} "
          f"-- windowed generally UNDERSTATES reversal count (smoothing merges closely-spaced "
          f"reversals), an expected consequence, not a bug")
    summary_rows.append({"check": "reversal_density_raw_vs_windowed_pearson", "value": pear})

    print("\n=== 3. Degenerate handling ===")
    n_degen = int(seg["degenerate"].sum())
    n_degen_nulled = int(seg.loc[seg["degenerate"], "HCBI"].isna().sum())
    print(f"  {n_degen} segments flagged degenerate; {n_degen_nulled} have HCBI nulled "
          f"({'OK' if n_degen == n_degen_nulled else 'MISMATCH -- investigate'})")
    summary_rows.append({"check": "degenerate_segments_nulled", "value": n_degen_nulled})

    print("\n=== 4. Join match-rate ===")
    if TRAIN_WITH_HCBI_PATH.exists():
        train = pd.read_parquet(TRAIN_WITH_HCBI_PATH, columns=["HCBI"])
        match_rate = 100 * train["HCBI"].notna().mean()
        print(f"  train leg file: {match_rate:.2f}% matched")
        summary_rows.append({"check": "train_join_match_rate_pct", "value": match_rate})
    else:
        print(f"  {TRAIN_WITH_HCBI_PATH.name} not found -- run 14_join_hcbi_route_exact.py first")

    print("\n=== 5. Brenner Pass real-world check ===")
    pairs = list(zip(BRENNER_LINE[:-1], BRENNER_LINE[1:]))
    mask = pd.Series(False, index=seg.index)
    for a, b in pairs:
        mask |= ((seg["from_station"] == a) & (seg["to_station"] == b)) | \
                ((seg["from_station"] == b) & (seg["to_station"] == a))
    brenner = seg[mask]
    # Dedupe to unique physical segments first -- many route_ids share a station pair, which would over-weight busy pairs.
    brenner_dedup = brenner.drop_duplicates(subset=["from_station", "to_station"])
    print(f"  {len(brenner)} Brenner-line segment rows found ({len(brenner_dedup)} unique physical segments)")
    if len(brenner_dedup):
        cols = ["from_station", "to_station", "HCBI", "HCBI_percentile_national",
                "HCBI_rolling_extreme", "GBI", "GBI_percentile_national"]
        print(brenner_dedup[cols].sort_values("from_station").to_string(index=False))
        mean_hcbi_pct = float(brenner_dedup["HCBI_percentile_national"].mean())
        mean_gbi_pct = float(brenner_dedup["GBI_percentile_national"].mean())
        mean_extreme = float(brenner_dedup["HCBI_rolling_extreme"].mean())
        print(f"  mean HCBI percentile: {mean_hcbi_pct:.1f}   mean GBI percentile: {mean_gbi_pct:.1f}   "
              f"mean HCBI_rolling_extreme: {mean_extreme:.3f}  "
              f"(deduped to {len(brenner_dedup)} unique physical segments, not route_id-duplicated rows)")
        summary_rows += [{"check": "brenner_mean_HCBI_percentile", "value": mean_hcbi_pct},
                          {"check": "brenner_mean_GBI_percentile", "value": mean_gbi_pct},
                          {"check": "brenner_mean_HCBI_rolling_extreme", "value": mean_extreme}]
    else:
        print("  WARNING: no Brenner-line segments matched by station name -- check name spelling/casing")

    print("\n=== 6. Min-radius clip-floor frequency ===")
    # Floor derived from the data itself, not hardcoded -- avoids staleness if the upstream ceiling constant changes again (caught once already).
    floor_m = nd["min_stable_radius_m"].min()
    floor_pct = 100 * (nd["min_stable_radius_m"] <= floor_m + 1e-6).mean()
    print(f"  {floor_pct:.2f}% of non-degenerate segments hit the {floor_m:.0f}m physical-ceiling floor")
    summary_rows.append({"check": "min_radius_floor_hit_pct", "value": floor_pct})

    print("\n=== 7. Top-10 segments by reversal density (raw), for manual review ===")
    top10 = nd.sort_values("reversal_density_raw_per_km", ascending=False).head(10)
    print(top10[["from_station", "to_station", "L_e_m", "reversal_count_raw",
                  "reversal_density_raw_per_km"]].to_string(index=False))

    pd.DataFrame(summary_rows).to_csv(OUT_PATH, index=False)
    print(f"\nSaved {OUT_PATH}")


if __name__ == "__main__":
    main()
