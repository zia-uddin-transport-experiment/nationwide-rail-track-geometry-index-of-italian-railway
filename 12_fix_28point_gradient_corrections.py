"""
Applies manually-verified elevation corrections
(PROBLEM_SEGMENTS_final_28_points.csv) to G_RMS/GBI for the affected
segments only. Two rows skipped pending clarification: MERONE/LAMBRUGO-
LURAGO and CHIURO/PONTE IN VALTELLINA. Re-run 13_build_clean_index.py after.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

import config

HCBI_DIR = config.OUTPUT_DIR
PARQUET_PATH = config.POINTS_PARQUET
SEG_PATH = HCBI_DIR / "hcbi_segment_features.csv"

GRADIENT_WINDOW_PTS = 21
G0 = 0.01
GBI_CEILING = 3.5

# kind: "bridge" (linear interpolation across both points), "value" (use given
# start_elev/end_elev), "same" (force both points equal, average of the two given values).
CORRECTIONS = [
    ("DORMELLETTO", "SESTO CALENDE", "bridge", None, None),
    ("COMO NORD CAMERLATA", "GRANDATE - BRECCIA", "value", 306, 309),
    ("COMO NORD LAGO", "COMO NORD BORGHI", "value", None, 207),
    ("PORTICHETTO - LUISAGO", "FINO MORNASCO", "value", 310, 313),
    ("FINO MORNASCO", "CADORAGO", "value", 300, 298),
    ("VARALLO POMBIA", "BORGO TICINO", "value", 275, 272),
    ("CESANO DI ROMA", "ANGUILLARA", "value", 157, 158),
    ("INVERIGO", "MERONE", "value", 297, 295),
    ("LAMBRUGO - LURAGO", "INVERIGO", "value", 322, 321),
    ("MONFALCONE", "RONCHI DEI LEGIONARI NORD", "value", 18, 17),
    ("PISTOIA OVEST", "PISTOIA", "value", 69, 68),
    ("CASTEL S.ANGELO", "CANETRA", "value", 421, 425),
    ("PANTANELLA", "SASSONE", "value", 191, 186),
    ("ACQUA ACETOSA", "CIAMPINO", "same", 117, 117),
    ("SASSONE", "ACQUA ACETOSA", "value", 152, 148),
    ("PAVONA", "CECCHINA", "value", 208, 211),
    ("CANCELLIERA", "CECCHINA", "value", 212, 210),
    ("S. MARIA DELLE MOLE", "PAVONA", "value", 146, 144),
    ("PAVONA", "CANCELLIERA", "value", 185, 183),
    ("MARECHIARO", "VILLA CLAUDIA", "value", 36, 37),
    ("FIDENE", "NUOVO SALARIO", "bridge", None, None),
    ("RACALMUTO", "GROTTE", "value", 508, 506),
    ("FIERA", "GIACHERY", "same", 14, 14),
    ("TERNATE VARANO BORGHI", "TRAVEDONA BIANDRONNO", "value", 252, 253),
    ("GROTTE S.STEFANO", "MONTEFIASCONE", "safe_limit", None, None),
    ("S. EUROSIA", "S. GENNARO", "safe_limit", None, None),
]

GRADIENT_CEILING = 0.035


def rolling_gradient(chainage: np.ndarray, elev: np.ndarray) -> np.ndarray:
    s, e = pd.Series(chainage), pd.Series(elev)
    win = GRADIENT_WINDOW_PTS
    n = s.rolling(win, center=True, min_periods=5).count()
    sx = s.rolling(win, center=True, min_periods=5).sum()
    sy = e.rolling(win, center=True, min_periods=5).sum()
    sxy = (s * e).rolling(win, center=True, min_periods=5).sum()
    sx2 = (s * s).rolling(win, center=True, min_periods=5).sum()
    denom = n * sx2 - sx * sx
    slope = (n * sxy - sx * sy) / denom.replace(0, np.nan)
    return slope.to_numpy()


def nearest_idx(g: pd.DataFrame, lat: float, lon: float) -> int:
    d2 = (g["lat"] - lat) ** 2 + (g["lon"] - lon) ** 2
    return d2.idxmin()


def fix_segment(from_st, to_st, kind, start_elev, end_elev, points_by_pair):
    key = (from_st, to_st)
    if key not in points_by_pair:
        print(f"  SKIP (not found in parquet): {from_st} -> {to_st}")
        return None
    g = points_by_pair[key].sort_values("chainage_m").reset_index(drop=True)

    start_row = g.iloc[0]
    end_row = g.iloc[-1]

    if kind == "bridge":
        g.loc[0, "elevation_m"] = start_row.elevation_m
        g.loc[len(g) - 1, "elevation_m"] = end_row.elevation_m
        g["elevation_m"] = np.linspace(start_row.elevation_m, end_row.elevation_m, len(g))
    elif kind == "same":
        avg = (start_elev + end_elev) / 2
        g.loc[0, "elevation_m"] = avg
        g.loc[len(g) - 1, "elevation_m"] = avg
    elif kind == "value":
        if start_elev is not None:
            g.loc[0, "elevation_m"] = start_elev
        if end_elev is not None:
            g.loc[len(g) - 1, "elevation_m"] = end_elev
    elif kind == "safe_limit":
        pass  # handled via the gradient clip below, no elevation edit

    g["local_gradient_200m"] = rolling_gradient(g["chainage_m"].to_numpy(), g["elevation_m"].to_numpy())
    grad_clipped = g["local_gradient_200m"].clip(-GRADIENT_CEILING, GRADIENT_CEILING).dropna()
    if len(grad_clipped) == 0:
        print(f"  SKIP (no valid gradient points): {from_st} -> {to_st}")
        return None
    g_rms = float(np.sqrt(np.mean(grad_clipped.to_numpy() ** 2)))
    gbi = min(g_rms / G0, GBI_CEILING)
    return g_rms, gbi


def main():
    pairs = [(a, b) for a, b, *_ in CORRECTIONS]
    print("Reading affected segments from parquet (filtered, not full load)...")
    filt = [("from_station", "in", [p[0] for p in pairs]), ("to_station", "in", [p[1] for p in pairs])]
    tbl = pq.read_table(PARQUET_PATH, filters=filt,
                         columns=["route_id", "from_station", "to_station", "chainage_m", "lat", "lon",
                                  "elevation_m", "local_gradient_200m"])
    pts = tbl.to_pandas()

    points_by_pair = {}
    for (a, b), g in pts.groupby(["from_station", "to_station"]):
        points_by_pair[(a, b)] = g

    seg = pd.read_csv(SEG_PATH)
    n_fixed = 0
    for from_st, to_st, kind, s_elev, e_elev in CORRECTIONS:
        result = fix_segment(from_st, to_st, kind, s_elev, e_elev, points_by_pair)
        if result is None:
            continue
        g_rms, gbi = result
        mask = (seg["from_station"] == from_st) & (seg["to_station"] == to_st)
        n_rows = int(mask.sum())
        if n_rows == 0:
            print(f"  WARNING: {from_st} -> {to_st} not found in {SEG_PATH.name}")
            continue
        seg.loc[mask, "G_RMS"] = g_rms
        seg.loc[mask, "GBI"] = gbi
        n_fixed += n_rows
        print(f"  Fixed {from_st} -> {to_st} ({kind}): G_RMS={g_rms:.4f}, GBI={gbi:.4f}, {n_rows} route rows updated")

    non_degen_idx = seg.index[~seg["degenerate"]]
    seg["GBI_percentile_national"] = np.nan
    seg.loc[non_degen_idx, "GBI_percentile_national"] = seg.loc[non_degen_idx, "GBI"].rank(pct=True) * 100
    seg["GBI_percentile_by_usage_class"] = np.nan
    for _, g in seg.loc[non_degen_idx].groupby("usage_osm_dominant"):
        seg.loc[g.index, "GBI_percentile_by_usage_class"] = g["GBI"].rank(pct=True) * 100

    seg.to_csv(SEG_PATH, index=False)
    print(f"\nTotal rows updated: {n_fixed}")
    print(f"Saved {SEG_PATH}")
    print("Now re-run 13_build_clean_index.py")


if __name__ == "__main__":
    main()
