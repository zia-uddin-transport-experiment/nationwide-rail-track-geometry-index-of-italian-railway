"""
Checks that the audit fixes landed: each route keeps its own geometry in
the leg join, excluded segments never reach the legs, no GBI exceeds the
3.5 cap, and the manually corrected segments hold their corrected values.
"""
import importlib.util
from pathlib import Path

import pandas as pd

import config

KEYS = ["route_id", "from_station", "to_station"]


def load_corrections():
    path = Path(__file__).resolve().parent / "12_fix_28point_gradient_corrections.py"
    spec = importlib.util.spec_from_file_location("fix28", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return [(a, b) for a, b, *_ in module.CORRECTIONS]


def main():
    seg = pd.read_csv(config.OUTPUT_DIR / "hcbi_segment_features.csv")
    legs = pd.read_parquet(config.OUTPUT_DIR / "joined_legs_national_train_with_hcbi_routeexact.parquet",
                           columns=KEYS + ["match_method", "HCBI"])
    kept = seg[~seg["degenerate"]]
    excluded = seg[seg["degenerate"]][KEYS]

    print("1. One station pair, several routes: each route keeps its own HCBI")
    sub = legs[(legs.from_station == "IL CIONFO BIN. LE CURE") & (legs.to_station == "FIRENZE CAMPO MARTE")]
    print(sub.groupby(["route_id", "match_method"])["HCBI"].agg(["count", "mean"]), "\n")

    leaked = legs[legs.match_method == "route_exact"].merge(excluded, on=KEYS)
    kept_pairs = set(zip(kept.from_station, kept.to_station))
    dead_pair = ~pd.Series(list(zip(legs.from_station, legs.to_station)), index=legs.index).isin(kept_pairs)
    print("2. Excluded segments never reach the legs")
    print(f"   legs exact-matched to an excluded segment: {len(leaked)}  (expect 0)")
    print(f"   legs on fully excluded pairs that still got HCBI: {int(legs.loc[dead_pair, 'HCBI'].notna().sum())}  (expect 0)\n")

    print("3. GBI cap")
    print(f"   max GBI over kept segments: {kept['GBI'].max():.4f}  (expect <= 3.5)\n")

    corrected = kept[kept.set_index(["from_station", "to_station"]).index.isin(load_corrections())]
    print("4. Manually corrected segments")
    print(corrected[["from_station", "to_station", "GBI"]].drop_duplicates().to_string(index=False))
    print(f"   pairs found: {corrected[['from_station', 'to_station']].drop_duplicates().shape[0]} of 26, "
          f"max GBI {corrected['GBI'].max():.3f}")


if __name__ == "__main__":
    main()
