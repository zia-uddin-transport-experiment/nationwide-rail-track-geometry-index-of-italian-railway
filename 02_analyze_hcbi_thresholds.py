"""
this file reads local_curvature_300m and prints a quantile table with implied curve
radius, to pick CURVED_THRESHOLD/SHARP_THRESHOLD from real numbers rather
than guesses. Proposes 1/2000 (radius<2000m) and 1/500 (radius<500m, this
project's documented typical-vs-substandard boundary).
"""
from pathlib import Path

import numpy as np
import pandas as pd

import config

GEOM_PATH = config.POINTS_PARQUET
OUT_DIR = config.OUTPUT_DIR

CURVATURE_CEILING = 1.0 / 150.0
# 150m = regulatory minimum curve radius, EU TSI INF Reg. 1299/2014 s.4.2.3.4 (not a "typical" 300m).

CURVED_THRESHOLD_PROPOSED = 1.0 / 2000.0
SHARP_THRESHOLD_PROPOSED = 1.0 / 500.0


def main():
    print(f"Reading {GEOM_PATH.name} (column: local_curvature_300m)...")
    df = pd.read_parquet(GEOM_PATH, columns=["local_curvature_300m"])
    curvature = df["local_curvature_300m"]
    n_exceed = int((curvature > CURVATURE_CEILING).sum())
    print(f"  {len(curvature):,} points loaded, {n_exceed:,} ({100*n_exceed/len(curvature):.3f}%) "
          f"exceeded the {CURVATURE_CEILING:.6g} physical ceiling and were clipped")
    curvature = curvature.clip(upper=CURVATURE_CEILING)

    qs = [0.50, 0.75, 0.90, 0.95, 0.99, 0.999]
    rows = []
    print("\nQuantile table, curvature kappa (1/m) with implied radius (m):")
    for q in qs:
        v = curvature.quantile(q)
        radius = (1.0 / v) if v > 0 else float("inf")
        print(f"  {q*100:>5.1f}%: kappa={v:.6g}  radius={radius:,.0f} m")
        rows.append({"quantile_pct": q * 100, "kappa": v, "implied_radius_m": radius})

    n_curved = int((curvature > CURVED_THRESHOLD_PROPOSED).sum())
    n_sharp = int((curvature > SHARP_THRESHOLD_PROPOSED).sum())
    print(f"\nProposed CURVED_THRESHOLD = 1/2000 /m (radius < 2000m): "
          f"{n_curved:,} / {len(curvature):,} points ({100*n_curved/len(curvature):.2f}%) exceed it")
    print(f"Proposed SHARP_THRESHOLD  = 1/500  /m (radius < 500m):  "
          f"{n_sharp:,} / {len(curvature):,} points ({100*n_sharp/len(curvature):.2f}%) exceed it")

    rows.append({"quantile_pct": None, "kappa": CURVED_THRESHOLD_PROPOSED, "implied_radius_m": 2000.0,
                 "note": "proposed CURVED_THRESHOLD"})
    rows.append({"quantile_pct": None, "kappa": SHARP_THRESHOLD_PROPOSED, "implied_radius_m": 500.0,
                 "note": "proposed SHARP_THRESHOLD"})

    out = pd.DataFrame(rows)
    out_path = OUT_DIR / "candidate_curvature_thresholds.csv"
    out.to_csv(out_path, index=False)
    print(f"\nSaved {out_path}")
    print("\nSTOP HERE -- confirm CURVED_THRESHOLD/SHARP_THRESHOLD before "
          "04_compute_hcbi_segment_features.py hardcodes them.")


if __name__ == "__main__":
    main()
