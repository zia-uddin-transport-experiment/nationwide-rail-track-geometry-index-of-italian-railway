"""
Builds the per-point track library: for every station-to-station segment it
reconstructs the real rail path from OpenStreetMap, resamples it every 10 m,
and attaches elevation and curvature at each point.

Pipeline:
  1. Read rail geometry from a local Geofabrik .osm.pbf extract (no network calls).
  2. Build a routable graph (networkx) from that geometry.
  3. Snap each station to its nearest graph node.
  4. For each adjacent station pair, take the shortest path and check its
     length against the known mileage.
  5. Resample the path every 10 m with a PCHIP spline.
  6. Read elevation from local SRTM GL1 rasters (~31 m pixel) with bilinear
     interpolation. Points in a tunnel or on a bridge are interpolated
     across the structure instead, because the raster sees the ground
     above or below it, not the track.
  7. Compute curvature at every point from three consecutive points
     (Menger curvature).

The same pass runs three diagnostic checks:
  - bearing check: for large gaps between original OSM points, does the
    direction change across the gap (a hidden curve) or not (truly straight).
  - mileage check: computed length vs the adjacency file's distance column
    (soft flag; that column is unreliable in places).
  - track-legitimacy check: flags paths over disused, preserved or non-rail
    track, or where the line operator changes mid-path (a false node merge).

Run modes:
  python build_track_library.py --test          # first 5 routes
  python build_track_library.py --region 15     # one id_region (15 = Campania, 5 = Veneto)
  python build_track_library.py                 # full country
"""
import argparse
import glob
from pathlib import Path

import networkx as nx
import numpy as np
import osmium
import pandas as pd
import rasterio
from scipy.interpolate import PchipInterpolator

import config  # noqa: E402

DATA_DIR = config.DATA_DIR
OUT_DIR = config.OUTPUT_DIR

OSM_PBF_DIR = config.DATA_DIR / "osm_geofabrik"
SRTM_DIR = config.DATA_DIR / "elevation_srtm"

CHAINAGE_STEP_M = 10.0  # resample interval
EARTH_R = 6371000.0
GAP_FLAG_THRESHOLD_M = 150.0     # gaps larger than this get a bearing check
BEARING_MIN_BASELINE_M = 25.0    # a bearing over less than this is noise
BEARING_CHANGE_THRESHOLD_DEG = 15.0
MILEAGE_MISMATCH_THRESHOLD = 0.20  # soft-flag if computed length differs from adjacency distance by >20%

# Bridge/tunnel runs separated by an open-track gap this short are merged before
# interpolating. Otherwise a lone untagged point between a bridge and the tunnel
# after it becomes an anchor and creates a fake elevation spike.
STRUCTURE_GAP_MERGE_M = 100.0
# Elevation anchors are taken this far back into open track, because the
# approach to a portal still follows rough terrain.
STRUCTURE_ANCHOR_PAD_M = 150.0


def haversine_m(lon1, lat1, lon2, lat2):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dphi, dl = np.radians(lat2 - lat1), np.radians(lon2 - lon1)
    a = np.sin(dphi / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * EARTH_R * np.arcsin(np.sqrt(a))


def bearing_deg(p1, p2):
    """Initial compass bearing from p1 to p2, both (lon, lat), in degrees 0-360."""
    lon1, lat1 = np.radians(p1[0]), np.radians(p1[1])
    lon2, lat2 = np.radians(p2[0]), np.radians(p2[1])
    dlon = lon2 - lon1
    x = np.sin(dlon) * np.cos(lat2)
    y = np.cos(lat1) * np.sin(lat2) - np.sin(lat1) * np.cos(lat2) * np.cos(dlon)
    return (np.degrees(np.arctan2(x, y)) + 360) % 360


def angular_diff(a, b):
    d = abs(a - b) % 360
    return min(d, 360 - d)


class _RailWayHandler(osmium.SimpleHandler):
    """Collects every railway=rail way from the .osm.pbf extract."""

    def __init__(self):
        super().__init__()
        self.elements = []

    def way(self, w):
        if w.tags.get("railway") != "rail":
            return
        try:
            geometry = [{"lon": n.lon, "lat": n.lat} for n in w.nodes if n.location.valid()]
        except osmium.InvalidLocationError:
            return
        if len(geometry) < 2:
            return
        self.elements.append({
            "type": "way",
            "id": w.id,
            "tags": dict(w.tags),
            "geometry": geometry,
        })


def load_osm_rail_from_pbf(pbf_dir):
    """Reads railway geometry from a local Geofabrik .osm.pbf extract."""
    pbf_files = glob.glob(str(pbf_dir / "*.osm.pbf"))
    if not pbf_files:
        raise FileNotFoundError(f"No .osm.pbf file found in {pbf_dir}")
    pbf_path = pbf_files[0]
    print(f"  reading {pbf_path} ...")
    handler = _RailWayHandler()
    handler.apply_file(pbf_path, locations=True)
    return {"elements": handler.elements}


def _snap5(pt):
    return (round(pt[0], 5), round(pt[1], 5))


def build_graph_from_osm(osm_json):
    """Builds a graph with (lon, lat) nodes and real rail segments as edges,
    weighted by distance. Edges carry tunnel and bridge flags from the OSM
    tags, since a DEM cannot give the elevation of either."""
    # Coordinates are rounded to ~1 m so ways meeting at the same junction share
    # one node; parallel double track (3-5 m apart) is still kept apart.
    # Freight spurs, sidings and yards are excluded so the router cannot cut
    # through them (the HUPAC case near Milano-Stresa).
    EXCLUDED_SERVICE_TAGS = {"spur", "siding", "yard"}

    G = nx.Graph()
    for el in osm_json.get("elements", []):
        if el.get("type") != "way" or "geometry" not in el:
            continue
        tags = el.get("tags", {})
        if tags.get("service") in EXCLUDED_SERVICE_TAGS:
            continue
        is_tunnel = tags.get("tunnel") in ("yes", "building_passage") or tags.get("layer", "0").startswith("-")
        is_bridge = tags.get("bridge") in ("yes", "viaduct")
        coords = [_snap5((pt["lon"], pt["lat"])) for pt in el["geometry"]]
        for a, b in zip(coords[:-1], coords[1:]):
            d = haversine_m(a[0], a[1], b[0], b[1])
            if d == 0:
                continue
            G.add_edge(a, b, weight=d, tunnel=is_tunnel, bridge=is_bridge, way_id=el.get("id"))
    return G


def build_edge_source_lookup(osm_json):
    """Maps each graph edge back to its OSM way id and tags, for the
    track-legitimacy check."""
    edge_source = {}
    for el in osm_json.get("elements", []):
        if el.get("type") != "way" or "geometry" not in el:
            continue
        tags = el.get("tags", {})
        coords = [_snap5((pt["lon"], pt["lat"])) for pt in el["geometry"]]
        for a, b in zip(coords[:-1], coords[1:]):
            edge_source.setdefault(frozenset((a, b)), (el.get("id"), tags))
    return edge_source


def snap_to_graph(G, lon, lat, max_dist_m=2000):
    """Nearest graph node to a station coordinate, or None if farther than
    max_dist_m. A 2500 m limit was tried to recover Montecalvo Buonalbergo and
    reverted: the operations data has no train journeys for it."""
    nodes = np.array(G.nodes())
    if len(nodes) == 0:
        return None
    d = haversine_m(nodes[:, 0], nodes[:, 1], lon, lat)
    idx = np.argmin(d)
    if d[idx] > max_dist_m:
        return None
    return tuple(nodes[idx])


def path_edge_structure_flags(G, path_nodes):
    """Tunnel and bridge flags for each edge along a shortest path."""
    tunnel_flags, bridge_flags = [], []
    for a, b in zip(path_nodes[:-1], path_nodes[1:]):
        edge = G.edges[a, b]
        tunnel_flags.append(bool(edge.get("tunnel", False)))
        bridge_flags.append(bool(edge.get("bridge", False)))
    return tunnel_flags, bridge_flags


def resample_line_spline(path_nodes, tunnel_flags, bridge_flags, step_m):
    """Resamples a path at a fixed distance with a PCHIP fit, so sparse OSM
    stretches are not flattened to zero curvature by straight-line
    interpolation. PCHIP is used rather than CubicSpline because the cubic
    overshot on unevenly spaced points and produced samples 31-44 m apart
    (Teano-Sparanise). Falls back to linear below 4 points.
    Returns (lon, lat, chainage_m, is_tunnel, is_bridge) per point."""
    coords = path_nodes
    cum = [0.0]
    for a, b in zip(coords[:-1], coords[1:]):
        cum.append(cum[-1] + haversine_m(a[0], a[1], b[0], b[1]))
    total = cum[-1]
    if total == 0:
        return [(coords[0][0], coords[0][1], 0.0, False, False)]

    cum_arr = np.array(cum)
    # drop zero-length edges so the spline's x values strictly increase
    keep = np.concatenate([[True], np.diff(cum_arr) > 0])
    t = cum_arr[keep]
    lons = np.array([c[0] for c in coords])[keep]
    lats = np.array([c[1] for c in coords])[keep]

    n_steps = int(total // step_m) + 1
    targets = np.linspace(0, total, max(n_steps, 2))

    if len(t) >= 4:
        lon_spline = PchipInterpolator(t, lons)
        lat_spline = PchipInterpolator(t, lats)
        lon_vals = lon_spline(targets)
        lat_vals = lat_spline(targets)
    else:
        lon_vals = np.interp(targets, t, lons)
        lat_vals = np.interp(targets, t, lats)

    out = []
    for k, tt in enumerate(targets):
        i = np.searchsorted(cum, tt) - 1
        i = max(0, min(i, len(tunnel_flags) - 1))
        out.append((lon_vals[k], lat_vals[k], tt, tunnel_flags[i], bridge_flags[i]))
    return out


def fill_structure_elevations(points, raw_elevations,
                               gap_merge_m=STRUCTURE_GAP_MERGE_M,
                               anchor_pad_m=STRUCTURE_ANCHOR_PAD_M):
    """points: (lon, lat, chainage_m, is_tunnel, is_bridge) per point.
    raw_elevations: DEM elevation per point, wrong on tunnels and bridges.
    Open-track points keep their DEM value; tunnel and bridge points are
    interpolated linearly across the run. Runs separated by a short open gap
    are merged first, and anchors sit anchor_pad_m back into open track."""
    n = len(points)
    is_structure = [points[i][3] or points[i][4] for i in range(n)]  # is_tunnel or is_bridge

    merged = list(is_structure)
    i = 0
    while i < n:
        if not merged[i]:
            j = i
            while j < n and not merged[j]:
                j += 1
            if i > 0 and j < n and (points[j][2] - points[i][2]) <= gap_merge_m:
                for k in range(i, j):
                    merged[k] = True
            i = j
        else:
            i += 1

    def find_anchor(start_idx, direction):
        """Walks from start_idx across open track until anchor_pad_m of
        chainage is covered and returns that point's elevation, or the
        nearest open point if the path ends first."""
        if not (0 <= start_idx < n):
            return None
        start_chain = points[start_idx][2]
        j = start_idx
        last_open = None
        while 0 <= j < n:
            if not merged[j]:
                last_open = j
                if abs(points[j][2] - start_chain) >= anchor_pad_m:
                    return raw_elevations[j]
            j += direction
        return raw_elevations[last_open] if last_open is not None else None

    elevations = list(raw_elevations)
    i = 0
    while i < n:
        if not merged[i]:
            i += 1
            continue
        run_start = i
        while i < n and merged[i]:
            i += 1
        run_end = i - 1
        elev_before = find_anchor(run_start - 1, -1)
        elev_after = find_anchor(run_end + 1, +1)
        if elev_before is None and elev_after is None:
            continue
        if elev_before is None:
            elev_before = elev_after
        if elev_after is None:
            elev_after = elev_before
        chain_before, chain_after = points[run_start][2], points[run_end][2]
        span = chain_after - chain_before
        for j in range(run_start, run_end + 1):
            frac = 0.0 if span == 0 else (points[j][2] - chain_before) / span
            elevations[j] = elev_before + frac * (elev_after - elev_before)
    return elevations


def menger_curvature(p1, p2, p3):
    """Menger curvature (1/radius, in 1/m) from three consecutive (lon, lat)
    points, using a local flat-Earth approximation."""
    def to_xy(p):
        return (haversine_m(p1[0], p1[1], p[0], p1[1]) * (1 if p[0] >= p1[0] else -1),
                haversine_m(p1[0], p1[1], p1[0], p[1]) * (1 if p[1] >= p1[1] else -1))
    a = np.array([0.0, 0.0])
    b = np.array(to_xy(p2))
    c = np.array(to_xy(p3))
    ab, bc, ca = np.linalg.norm(b - a), np.linalg.norm(c - b), np.linalg.norm(a - c)
    if ab * bc * ca == 0:
        return 0.0
    area2 = abs((b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1]))
    if area2 == 0:
        return 0.0
    return 2 * area2 / (ab * bc * ca)


def load_srtm_datasets(srtm_dir):
    """Opens every local SRTM GeoTIFF once and keeps the handles for reuse."""
    tif_paths = glob.glob(str(srtm_dir / "**" / "*.tif"), recursive=True)
    if not tif_paths:
        raise FileNotFoundError(f"No SRTM .tif files found under {srtm_dir}")
    return [rasterio.open(p) for p in tif_paths]


_band_cache = {}


def _get_band(ds):
    """Reads a raster's band once, on first use, and caches it. Bilinear
    sampling needs the 4 surrounding pixels, not just one."""
    key = id(ds)
    if key not in _band_cache:
        _band_cache[key] = ds.read(1).astype(np.float64)
    return _band_cache[key]


def bilinear_sample(ds, band, lon, lat):
    """Bilinear interpolation of the 4 pixels around the point. Nearest-pixel
    sampling of the ~31 m SRTM raster at a 10 m step made a staircase, which
    turned a real ~1% grade into a fake 10%+ step at pixel boundaries."""
    col, row = (~ds.transform) * (lon, lat)
    c0, r0 = int(np.floor(col - 0.5)), int(np.floor(row - 0.5))
    if not (0 <= r0 < band.shape[0] - 1 and 0 <= c0 < band.shape[1] - 1):
        return None
    fc, fr = (col - 0.5) - c0, (row - 0.5) - r0
    return float(band[r0, c0] * (1 - fc) * (1 - fr) + band[r0, c0 + 1] * fc * (1 - fr)
                 + band[r0 + 1, c0] * (1 - fc) * fr + band[r0 + 1, c0 + 1] * fc * fr)


def query_elevations(points, datasets):
    """points: list of (lon, lat). Samples each point from the SRTM raster
    whose bounds contain it."""
    elevations = [None] * len(points)
    for ds in datasets:
        left, bottom, right, top = ds.bounds
        pending = [i for i, (lon, lat) in enumerate(points)
                   if elevations[i] is None and left <= lon <= right and bottom <= lat <= top]
        if not pending:
            continue
        band = _get_band(ds)
        nodata = ds.nodata
        for i in pending:
            lon, lat = points[i]
            v = bilinear_sample(ds, band, lon, lat)
            if v is not None and (nodata is None or v != nodata):
                elevations[i] = v
    return elevations


def check_gap_bearings(path, gap_threshold=GAP_FLAG_THRESHOLD_M):
    """For each gap in the original path larger than gap_threshold, checks
    whether the direction changes across it. The bearing is measured from
    points at least BEARING_MIN_BASELINE_M away; a 1.4 m baseline had given a
    fake 16.6 degree turn on Vicenza-Verona."""
    def walk_to_min_distance(idx, direction):
        """Walks from path[idx] in `direction` until at least
        BEARING_MIN_BASELINE_M away; None if the path ends first."""
        j = idx
        while 0 <= j + direction < len(path):
            d = haversine_m(path[idx][0], path[idx][1], path[j + direction][0], path[j + direction][1])
            if d >= BEARING_MIN_BASELINE_M:
                return path[j + direction]
            j += direction
        return None

    flags = []
    for i in range(len(path) - 1):
        gap = haversine_m(path[i][0], path[i][1], path[i + 1][0], path[i + 1][1])
        if gap <= gap_threshold:
            continue
        before_pt = walk_to_min_distance(i, -1)
        after_pt = walk_to_min_distance(i + 1, +1)
        if before_pt is None or after_pt is None:
            flags.append({"gap_m": gap, "point": path[i], "bearing_change_deg": None,
                           "verdict": "at path edge, cannot verify"})
            continue
        bearing_before = bearing_deg(before_pt, path[i])
        bearing_after = bearing_deg(path[i + 1], after_pt)
        diff = angular_diff(bearing_before, bearing_after)
        verdict = ("possible real curve hidden" if diff > BEARING_CHANGE_THRESHOLD_DEG
                   else "likely genuinely straight")
        flags.append({"gap_m": gap, "point": path[i], "bearing_change_deg": diff, "verdict": verdict})
    return flags


def check_track_legitimacy(path, edge_source):
    """Flags edges on a routed path that are not plain operational rail: wrong
    railway type, disused/abandoned/preserved tags, or an operator change
    mid-path (a sign of two unrelated lines merged into one node). The line
    name is not used, since one real route passes through many differently
    named sections and that gave about 36 false positives on the 5-route test."""
    flags = []
    last_operator = None
    for i in range(len(path) - 1):
        key = frozenset((path[i], path[i + 1]))
        way_id, tags = edge_source.get(key, (None, {}))
        if way_id is None:
            flags.append(f"edge at ({path[i][1]:.5f},{path[i][0]:.5f}) not found in any original way")
            continue
        railway_type = tags.get("railway", "UNKNOWN")
        operator = tags.get("operator", "UNKNOWN")
        if railway_type != "rail":
            flags.append(f"railway type '{railway_type}' (not plain 'rail') at ({path[i][1]:.5f},{path[i][0]:.5f})")
        if "disused" in tags or "abandoned" in tags or tags.get("railway:preserved") == "yes":
            flags.append(f"disused/abandoned/preserved tag at ({path[i][1]:.5f},{path[i][0]:.5f})")
        if last_operator is not None and operator != "UNKNOWN" and last_operator != "UNKNOWN" and operator != last_operator:
            flags.append(f"operator changes '{last_operator}' -> '{operator}' at ({path[i][1]:.5f},{path[i][0]:.5f}) "
                          f"-- possible false node-merge or wrong-track routing")
        if operator != "UNKNOWN":
            last_operator = operator
    return flags


def main(test_mode, region_id=None):
    loc = pd.read_csv(DATA_DIR / "Train_station_locations_data.csv", encoding="latin1")
    loc["name"] = loc["name"].str.strip()
    loc = loc.dropna(subset=["lat", "lon"]).drop_duplicates(subset="name")

    # One station coordinate in the raw file is ~10 km off (checked on the map).
    # Overridden here so the fix stays visible; 87 operational records use it.
    STATION_COORD_OVERRIDES = {
        "VALLO DELLA LUC. CASTELNUOVO": (40.229463, 15.158177),  # source file has (40.233316, 15.266511), ~10km off
    }
    for name, (lat, lon) in STATION_COORD_OVERRIDES.items():
        mask = loc["name"] == name
        if mask.any():
            loc.loc[mask, "lat"] = lat
            loc.loc[mask, "lon"] = lon
            print(f"  applied coordinate override for {name}: ({lat}, {lon})")
    adj = pd.read_csv(DATA_DIR / "Adjacent_railway_stations_mileage_data.csv")
    adj["station_name"] = adj["station_name"].str.strip()
    # The distance column is not cleanly numeric in every row. Non-numeric
    # entries become NaN and are skipped by the mileage check.
    if "distance" in adj.columns:
        adj["distance"] = pd.to_numeric(adj["distance"], errors="coerce")
    adj = adj.sort_values(["route_id", "station_order"])

    print("Reading OSM rail network from local Geofabrik extract...")
    osm = load_osm_rail_from_pbf(OSM_PBF_DIR)
    print(f"  {len(osm.get('elements', []))} OSM way elements retrieved")

    print("Building routable graph...")
    G = build_graph_from_osm(osm)
    print(f"  graph: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges, "
          f"{nx.number_connected_components(G)} connected components")

    print("Indexing OSM way tags for legitimacy checks...")
    edge_source = build_edge_source_lookup(osm)

    print("Opening local SRTM elevation rasters...")
    srtm_datasets = load_srtm_datasets(SRTM_DIR)
    print(f"  {len(srtm_datasets)} raster file(s) loaded")

    loc_lookup = loc.set_index("name")[["lat", "lon", "id_region"]]
    region_stations = set(loc_lookup[loc_lookup["id_region"] == region_id].index) if region_id else None

    route_ids = adj["route_id"].unique()
    if test_mode:
        route_ids = route_ids[:5]
        print(f"TEST MODE: processing {len(route_ids)} routes only")
    elif region_id:
        print(f"REGION MODE: id_region={region_id}, {len(region_stations)} stations in region")

    if test_mode:
        out_name = "track_library_test.csv"
    elif region_id:
        out_name = f"track_library_region{region_id}.csv"
    else:
        out_name = "track_library_national.csv"
    out_path = OUT_DIR / out_name

    # Each route is appended to the CSV as soon as it is done. Keeping every
    # row in memory and rewriting a checkpoint ran out of memory at route
    # 1220/1287 on the national build. Routes already in the file are skipped,
    # so a crashed run resumes; the processing order is fixed, so a route
    # present in the file was written completely.
    done_route_ids = set()
    file_already_exists = out_path.exists()
    if file_already_exists:
        done_route_ids = set(pd.read_csv(out_path, usecols=["route_id"])["route_id"].unique())
        print(f"RESUMING from existing {out_name}: {len(done_route_ids)} routes already done, "
              f"skipping those, appending the rest")
    write_header = not file_already_exists

    stats = {"segments_ok": 0, "segments_failed": 0, "segments_mileage_mismatch": 0}
    fail_reasons = {"station_not_in_locations": 0, "snap_to_graph_failed": 0, "no_path_in_graph": 0}
    failed_segments = []
    bearing_records = []
    legitimacy_flags = []
    mileage_records = []
    processed = 0
    total_points_written = 0

    for ri, route_id in enumerate(route_ids):
        if route_id in done_route_ids:
            continue
        route_rows = []
        g = adj[adj["route_id"] == route_id].sort_values("station_order")
        stations = g["station_name"].tolist()
        distances = g["distance"].tolist() if "distance" in g.columns else [None] * len(stations)

        for (a, dist_a), (b, dist_b) in zip(zip(stations[:-1], distances[:-1]), zip(stations[1:], distances[1:])):
            if region_id and a not in region_stations and b not in region_stations:
                continue
            processed += 1

            if a not in loc_lookup.index or b not in loc_lookup.index:
                stats["segments_failed"] += 1
                fail_reasons["station_not_in_locations"] += 1
                failed_segments.append((route_id, a, b, "station_not_in_locations"))
                continue
            lat_a, lon_a = loc_lookup.loc[a, ["lat", "lon"]]
            lat_b, lon_b = loc_lookup.loc[b, ["lat", "lon"]]
            na, nb = snap_to_graph(G, lon_a, lat_a), snap_to_graph(G, lon_b, lat_b)
            if na is None or nb is None:
                stats["segments_failed"] += 1
                fail_reasons["snap_to_graph_failed"] += 1
                failed_segments.append((route_id, a, b, "snap_to_graph_failed"))
                continue
            try:
                path = nx.shortest_path(G, na, nb, weight="weight")
            except (nx.NetworkXNoPath, nx.NodeNotFound):
                stats["segments_failed"] += 1
                fail_reasons["no_path_in_graph"] += 1
                failed_segments.append((route_id, a, b, "no_path_in_graph"))
                continue

            # diagnostics run on the original path, before resampling
            for flag in check_gap_bearings(path):
                bearing_records.append({"route_id": route_id, "from_station": a, "to_station": b, **flag})

            for msg in check_track_legitimacy(path, edge_source):
                legitimacy_flags.append(f"route {route_id} {a}->{b}: {msg}")

            tunnel_flags, bridge_flags = path_edge_structure_flags(G, path)
            points = resample_line_spline(path, tunnel_flags, bridge_flags, CHAINAGE_STEP_M)
            n_tunnel_pts = sum(1 for p in points if p[3])
            n_bridge_pts = sum(1 for p in points if p[4])

            raw_elevations = query_elevations([(p[0], p[1]) for p in points], srtm_datasets)
            elevations = fill_structure_elevations(points, raw_elevations)

            # soft flag only: the adjacency distance is unreliable in places
            computed_km = points[-1][2] / 1000.0
            if pd.notna(dist_a) and pd.notna(dist_b):
                adj_km = abs(dist_b - dist_a)
                if adj_km > 0:
                    ratio = computed_km / adj_km
                    if abs(ratio - 1) > MILEAGE_MISMATCH_THRESHOLD:
                        stats["segments_mileage_mismatch"] += 1
                        mileage_records.append({"route_id": route_id, "from_station": a, "to_station": b,
                                                  "computed_km": round(computed_km, 2), "adjacency_km": round(adj_km, 2),
                                                  "ratio": round(ratio, 2)})

            for i, (lon, lat, chain, is_tunnel, is_bridge) in enumerate(points):
                curv = 0.0
                if 0 < i < len(points) - 1:
                    curv = menger_curvature(points[i - 1][:2], points[i][:2], points[i + 1][:2])
                route_rows.append({
                    "route_id": route_id, "from_station": a, "to_station": b,
                    "chainage_m": round(chain, 1), "lon": lon, "lat": lat,
                    "elevation_m": elevations[i] if i < len(elevations) else None,
                    "curvature_1_per_m": curv,
                    "is_tunnel": is_tunnel, "is_bridge": is_bridge,
                })
            stats["segments_ok"] += 1
            note = ""
            if n_tunnel_pts:
                note += f", {n_tunnel_pts} tunnel pts"
            if n_bridge_pts:
                note += f", {n_bridge_pts} bridge pts"
            print(f"  [{processed}] route {route_id}: {a} -> {b} ({len(points)} points{note})")

        if route_rows:
            pd.DataFrame(route_rows).to_csv(out_path, mode="a", header=write_header, index=False)
            write_header = False
            total_points_written += len(route_rows)

        if (ri + 1) % 20 == 0 or test_mode:
            print(f"  -- route {ri+1}/{len(route_ids)} done, {total_points_written:,} points written so far --")

    print(f"\nDone. {total_points_written:,} new chainage points written to {out_name} "
          f"(plus {len(done_route_ids)} routes resumed from the existing file, if any)")
    print("Stats:", stats)
    print("Failure breakdown:", fail_reasons)
    for route_id, a, b, reason in failed_segments:
        print(f"    FAILED route {route_id}: {a} -> {b} ({reason})")

    bearing_df = pd.DataFrame(bearing_records)
    if len(bearing_df):
        n_confirmed = (bearing_df["verdict"] == "possible real curve hidden").sum()
        n_straight = (bearing_df["verdict"] == "likely genuinely straight").sum()
        print(f"\nBearing check: {len(bearing_df)} gaps >{GAP_FLAG_THRESHOLD_M}m checked, "
              f"{n_confirmed} possible real curves, {n_straight} likely straight")
        bearing_df.to_csv(OUT_DIR / (out_name.replace(".csv", "_bearing_check.csv")), index=False)

    if legitimacy_flags:
        print(f"\nTrack legitimacy check: {len(legitimacy_flags)} flags")
        for msg in legitimacy_flags:
            print(f"  FLAG: {msg}")
    else:
        print("\nTrack legitimacy check: no flags, every path used consistently-tagged real rail")

    if mileage_records:
        print(f"\nMileage sanity-check: {len(mileage_records)} segments differ from adjacency "
              f"distance by more than {int(MILEAGE_MISMATCH_THRESHOLD*100)}% (soft flag, informational)")
        pd.DataFrame(mileage_records).to_csv(OUT_DIR / (out_name.replace(".csv", "_mileage_flags.csv")), index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--region", type=int, default=None, help="id_region to restrict the build to (e.g. 15=Campania, 5=Veneto)")
    args = parser.parse_args()
    main(test_mode=args.test, region_id=args.region)
