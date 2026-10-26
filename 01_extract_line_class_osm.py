"""
The file builds line_class_osm.csv: OSM maxspeed/usage tag coverage per
(from_station, to_station) pair, from the same station-to-station shortest
paths and OSM graph build_track_library.py already computes. Grain is
station pair, not route_id, since routing depends only on station coords.
"""
import sys
from pathlib import Path

import networkx as nx
import pandas as pd

import config

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_track_library import (  # noqa: E402
    DATA_DIR, OSM_PBF_DIR,
    load_osm_rail_from_pbf, build_graph_from_osm, build_edge_source_lookup,
    snap_to_graph,
)

OUT_DIR = config.OUTPUT_DIR
OUT_PATH = OUT_DIR / "line_class_osm.csv"


def parse_maxspeed(raw):
    """OSM maxspeed may carry a unit suffix ("160 km/h") or a non-numeric value ("signals", "none") -- extract leading digits only, else None."""
    if raw is None:
        return None
    s = str(raw).strip()
    digits = ""
    for ch in s:
        if ch.isdigit():
            digits += ch
        elif digits:
            break
        elif ch == " ":
            continue
        else:
            break
    if not digits:
        return None
    val = float(digits)
    if val <= 0 or val > 400:  # generous ceiling, above any real rail speed; catches garbage tags
        return None
    return val


def unique_station_pairs(adj):
    seen = {}
    for route_id, g in adj.groupby("route_id"):
        g = g.sort_values("station_order")
        stations = g["station_name"].tolist()
        for a, b in zip(stations[:-1], stations[1:]):
            seen.setdefault((a, b), route_id)
    return list(seen.keys())


def main():
    print("Reading station locations + adjacency (same source files as build_track_library.py)...")
    loc = pd.read_csv(DATA_DIR / "Train_station_locations_data.csv", encoding="latin1")
    loc["name"] = loc["name"].str.strip()
    loc = loc.dropna(subset=["lat", "lon"]).drop_duplicates(subset="name")
    STATION_COORD_OVERRIDES = {
        "VALLO DELLA LUC. CASTELNUOVO": (40.229463, 15.158177),
    }
    for name, (lat, lon) in STATION_COORD_OVERRIDES.items():
        mask = loc["name"] == name
        if mask.any():
            loc.loc[mask, "lat"] = lat
            loc.loc[mask, "lon"] = lon
    loc_lookup = loc.set_index("name")[["lat", "lon"]]

    adj = pd.read_csv(DATA_DIR / "Adjacent_railway_stations_mileage_data.csv")
    adj["station_name"] = adj["station_name"].str.strip()
    adj = adj.sort_values(["route_id", "station_order"])

    pairs = unique_station_pairs(adj)
    print(f"  {len(pairs)} unique (from_station, to_station) pairs to route")

    print("Reading OSM rail network from local Geofabrik extract (same file as geometry build)...")
    osm = load_osm_rail_from_pbf(OSM_PBF_DIR)
    print(f"  {len(osm.get('elements', []))} OSM way elements retrieved")

    print("Building routable graph (identical to build_track_library.py)...")
    G = build_graph_from_osm(osm)
    print(f"  graph: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")

    print("Indexing OSM way tags (maxspeed/usage, same lookup build_track_library.py uses for tunnel/bridge)...")
    edge_source = build_edge_source_lookup(osm)

    fail_reasons = {"station_not_in_locations": 0, "snap_to_graph_failed": 0, "no_path_in_graph": 0}
    rows = []
    for i, (a, b) in enumerate(pairs):
        if a not in loc_lookup.index or b not in loc_lookup.index:
            fail_reasons["station_not_in_locations"] += 1
            continue
        lat_a, lon_a = loc_lookup.loc[a, ["lat", "lon"]]
        lat_b, lon_b = loc_lookup.loc[b, ["lat", "lon"]]
        na, nb = snap_to_graph(G, lon_a, lat_a), snap_to_graph(G, lon_b, lat_b)
        if na is None or nb is None:
            fail_reasons["snap_to_graph_failed"] += 1
            continue
        try:
            path = nx.shortest_path(G, na, nb, weight="weight")
        except (nx.NetworkXNoPath, nx.NodeNotFound):
            fail_reasons["no_path_in_graph"] += 1
            continue

        total_len = 0.0
        maxspeed_tagged_len = 0.0
        usage_tagged_len = 0.0
        maxspeed_len_by_value = {}
        usage_len_by_value = {}
        for p1, p2 in zip(path[:-1], path[1:]):
            edge_len = G.edges[p1, p2]["weight"]
            total_len += edge_len
            way_id, tags = edge_source.get(frozenset((p1, p2)), (None, {}))
            ms = parse_maxspeed(tags.get("maxspeed"))
            if ms is not None:
                maxspeed_tagged_len += edge_len
                maxspeed_len_by_value[ms] = maxspeed_len_by_value.get(ms, 0.0) + edge_len
            usage = tags.get("usage")
            if usage:
                usage_tagged_len += edge_len
                usage_len_by_value[usage] = usage_len_by_value.get(usage, 0.0) + edge_len

        if total_len == 0:
            continue

        maxspeed_dominant = max(maxspeed_len_by_value, key=maxspeed_len_by_value.get) if maxspeed_len_by_value else None
        usage_dominant = max(usage_len_by_value, key=usage_len_by_value.get) if usage_len_by_value else None
        maxspeed_weighted_mean = (
            sum(v * l for v, l in maxspeed_len_by_value.items()) / maxspeed_tagged_len
            if maxspeed_tagged_len > 0 else None
        )

        rows.append({
            "from_station": a, "to_station": b,
            "path_length_m": round(total_len, 1),
            "maxspeed_tagged_share_pct": round(100 * maxspeed_tagged_len / total_len, 2),
            "maxspeed_osm_dominant": maxspeed_dominant,
            "maxspeed_osm_weighted_mean": round(maxspeed_weighted_mean, 1) if maxspeed_weighted_mean is not None else None,
            "n_maxspeed_distinct_values": len(maxspeed_len_by_value),
            "usage_tagged_share_pct": round(100 * usage_tagged_len / total_len, 2),
            "usage_osm_dominant": usage_dominant,
            "n_usage_distinct_values": len(usage_len_by_value),
        })
        if (i + 1) % 500 == 0:
            print(f"  [{i+1}/{len(pairs)}] routed...")

    df = pd.DataFrame(rows)
    df.to_csv(OUT_PATH, index=False)
    print(f"\nSaved {len(df)} segments -> {OUT_PATH}")
    print("Routing failures:", fail_reasons)

    print("\n=== HONEST COVERAGE REPORT (this is the finding the line-class lookup hinges on) ===")
    n = len(df)
    any_maxspeed = (df["maxspeed_tagged_share_pct"] > 0).sum()
    majority_maxspeed = (df["maxspeed_tagged_share_pct"] >= 50).sum()
    any_usage = (df["usage_tagged_share_pct"] > 0).sum()
    majority_usage = (df["usage_tagged_share_pct"] >= 50).sum()
    print(f"maxspeed: {any_maxspeed}/{n} segments ({100*any_maxspeed/n:.1f}%) have ANY tagged length; "
          f"{majority_maxspeed}/{n} ({100*majority_maxspeed/n:.1f}%) have >=50% of their length tagged")
    print(f"usage:    {any_usage}/{n} segments ({100*any_usage/n:.1f}%) have ANY tagged length; "
          f"{majority_usage}/{n} ({100*majority_usage/n:.1f}%) have >=50% of their length tagged")
    if majority_maxspeed > 0:
        vc = df.loc[df["maxspeed_tagged_share_pct"] >= 50, "maxspeed_osm_dominant"].value_counts().head(15)
        print("\nmaxspeed_osm_dominant value counts (segments with >=50% coverage):")
        print(vc.to_string())
    if majority_usage > 0:
        vc = df.loc[df["usage_tagged_share_pct"] >= 50, "usage_osm_dominant"].value_counts().head(15)
        print("\nusage_osm_dominant value counts (segments with >=50% coverage):")
        print(vc.to_string())


if __name__ == "__main__":
    main()
