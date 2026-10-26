"""
Flags segments whose reconstructed path is implausibly long: more than 2x
the straight-line distance between their two stations, measured from the
station registry coordinates (independent of the OSM path build). Flagged
segments are marked degenerate and excluded from every later step.
"""
import numpy as np
import pandas as pd

import config

SEG_PATH = config.OUTPUT_DIR / "hcbi_segment_features.csv"
RATIO_LIMIT = 2.0  # real track stays well under 2x straight-line, even through mountains
EARTH_R = 6371000.0


def haversine_m(lat1, lon1, lat2, lon2):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp, dl = p2 - p1, np.radians(lon2 - lon1)
    a = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * EARTH_R * np.arcsin(np.sqrt(a))


def find_broken_paths(seg: pd.DataFrame, stations: pd.DataFrame) -> pd.Series:
    stations = stations.assign(name=stations["name"].str.strip().str.upper())
    loc = stations.dropna(subset=["lat", "lon"]).drop_duplicates("name").set_index("name")

    from_u = seg["from_station"].str.upper()
    to_u = seg["to_station"].str.upper()
    known = from_u.isin(loc.index) & to_u.isin(loc.index)

    straight = haversine_m(from_u.map(loc["lat"]), from_u.map(loc["lon"]),
                           to_u.map(loc["lat"]), to_u.map(loc["lon"]))
    ratio = seg["L_e_m"] / straight.clip(lower=1)
    return known & ~seg["degenerate"] & (ratio > RATIO_LIMIT)


def main():
    seg = pd.read_csv(SEG_PATH)
    stations = pd.read_csv(config.STATIONS_CSV, encoding="cp1252")

    bad = find_broken_paths(seg, stations)
    seg["geometry_quality_flag"] = "ok"
    seg.loc[bad, "geometry_quality_flag"] = "path_reconstruction_failed_excluded"
    seg.loc[bad, "degenerate"] = True

    # Same convention as every other stage: metrics computed on a broken path are nulled,
    # only the input segment-table columns are kept
    base_cols = set(pd.read_csv(config.SEGMENT_FEATURES_CSV, nrows=0).columns)
    metric_cols = [c for c in seg.columns if c not in base_cols and c != "geometry_quality_flag"]
    seg.loc[bad, metric_cols] = np.nan

    # Percentiles are re-ranked over the surviving segments only
    keep = seg.index[~seg["degenerate"]]
    for col in ("HCBI", "GBI"):
        seg[f"{col}_percentile_national"] = np.nan
        seg.loc[keep, f"{col}_percentile_national"] = seg.loc[keep, col].rank(pct=True) * 100
        seg[f"{col}_percentile_by_usage_class"] = np.nan
        for _, g in seg.loc[keep].groupby("usage_osm_dominant"):
            seg.loc[g.index, f"{col}_percentile_by_usage_class"] = g[col].rank(pct=True) * 100

    seg.to_csv(SEG_PATH, index=False)
    print(f"Flagged and excluded {int(bad.sum())} segments "
          f"({100 * bad.sum() / len(seg):.2f}% of {len(seg):,})")


if __name__ == "__main__":
    main()
