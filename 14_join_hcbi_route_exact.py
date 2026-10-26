"""
Route-exact-first join: uses adjacency.csv's train_id->route_id map to
pick each leg's own route_id's HCBI/GBI where unambiguous, falling back to
pair-level median otherwise. Adds match_method and geometry_confidence
columns.
"""
from pathlib import Path

import numpy as np
import pandas as pd

import config

HCBI_DIR = config.OUTPUT_DIR
HCBI_FEATURES_PATH = HCBI_DIR / "hcbi_segment_features.csv"
ADJACENCY_PATH = config.ADJACENCY_CSV
TRAIN_LEGS_PATH = config.TRAIN_LEGS_PARQUET
HOLDOUT_LEGS_PATH = config.HOLDOUT_LEGS_PARQUET
OUT_DIR = HCBI_DIR

JOIN_VALUE_COLS = [
    "HCBI", "HCBI_raw", "MAC", "P95_curvature", "min_stable_radius_m",
    "curved_length_share_pct", "sharp_curve_exposure_pct", "sinuosity",
    "HCBI_rolling_extreme", "reversal_count_raw", "reversal_density_raw_per_km",
    "GBI", "mean_gradient_signed", "net_grade_raw",
    "HCBI_percentile_national", "GBI_percentile_national",
    "HCBI_percentile_by_usage_class", "GBI_percentile_by_usage_class",
    "maxspeed_osm_dominant", "usage_osm_dominant",
]


def build_train_route_map() -> pd.DataFrame:
    adj = pd.read_csv(ADJACENCY_PATH)
    adj["train_id"] = adj["train_id"].str.strip().str.upper()
    counts = adj.groupby("train_id")["route_id"].nunique()
    unambiguous = counts[counts == 1].index
    m = adj[adj["train_id"].isin(unambiguous)][["train_id", "route_id"]].drop_duplicates()
    return m


def build_pair_median(hcbi: pd.DataFrame) -> pd.DataFrame:
    agg = {c: "median" for c in JOIN_VALUE_COLS if c != "usage_osm_dominant"}
    agg["usage_osm_dominant"] = "first"
    pair = hcbi.groupby(["from_station", "to_station"]).agg(agg).reset_index()
    rng = hcbi.groupby(["from_station", "to_station"])["HCBI"].agg(lambda s: s.max() - s.min())
    pair["geometry_confidence_HCBI_range"] = pair.set_index(["from_station", "to_station"]).index.map(rng)
    return pair


def join_split(legs_path: Path, hcbi: pd.DataFrame, route_map: pd.DataFrame, pair_median: pd.DataFrame) -> pd.DataFrame:
    print(f"Joining onto {legs_path.name} ...")
    legs = pd.read_parquet(legs_path)
    legs["train_id"] = legs["train_id"].astype(str).str.strip().str.upper()

    legs = legs.merge(route_map, on="train_id", how="left", suffixes=("", "_mapped"))
    exact_cols = ["route_id", "from_station", "to_station"] + JOIN_VALUE_COLS
    exact = legs.merge(
        hcbi[exact_cols], on=["route_id", "from_station", "to_station"], how="left", suffixes=("", "_exact")
    )
    exact_matched = exact["HCBI"].notna()

    fallback = legs.merge(pair_median, on=["from_station", "to_station"], how="left", suffixes=("", "_fb"))

    out = exact.copy()
    for c in JOIN_VALUE_COLS:
        out[c] = np.where(exact_matched, exact[c], fallback[c])
    out["geometry_confidence_HCBI_range"] = np.where(exact_matched, 0.0, fallback["geometry_confidence_HCBI_range"])
    out["match_method"] = np.where(exact_matched, "route_exact", np.where(out["HCBI"].notna(), "pair_fallback", "unmatched"))

    print(f"  route_exact={ (out.match_method=='route_exact').sum():,}  "
          f"pair_fallback={ (out.match_method=='pair_fallback').sum():,}  "
          f"unmatched={ (out.match_method=='unmatched').sum():,}")

    out_path = OUT_DIR / f"{legs_path.stem}_with_hcbi_routeexact.parquet"
    out.to_parquet(out_path, index=False)
    print(f"  Saved {out_path.name}")
    return out


def main():
    hcbi = pd.read_csv(HCBI_FEATURES_PATH)
    # Excluded segments (degenerate / broken path geometry) must never be joined onto legs
    hcbi = hcbi[~hcbi["degenerate"]]
    route_map = build_train_route_map()
    pair_median = build_pair_median(hcbi)
    print(f"{len(route_map):,} train_ids have an unambiguous route_id")

    join_split(TRAIN_LEGS_PATH, hcbi, route_map, pair_median)
    join_split(HOLDOUT_LEGS_PATH, hcbi, route_map, pair_median)


if __name__ == "__main__":
    main()
