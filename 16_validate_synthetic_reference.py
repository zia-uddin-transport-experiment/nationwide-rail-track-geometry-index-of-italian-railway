"""
Formula-correctness check against a synthetic reference table
(Railway_Curvature_Index_for_Delay_Analysis_Italy.docx). Builds synthetic
10km segments with a known curved sub-length and constant kappa, and checks
our HCBI/MAC formula reproduces the listed values.
"""
import numpy as np
import pandas as pd
from pathlib import Path

import config

R0 = 1000.0  # meters, same constant as 04_compute_hcbi_segment_features.py
OUT_DIR = config.OUTPUT_DIR

# (name, geometry description, kappa in 1/km, curved length km, total length km)
CASES = [
    ("Straight", "10 km straight", 0.0, 10.0, 10.0),
    ("Long gentle curve", "~8 km at R=3 km", 1 / 3.0, 8.0, 10.0),
    ("Half-segment 1km radius", "5 km at R=1 km", 1 / 1.0, 5.0, 10.0),
    ("Short sharp curve", "1 km at R=0.5 km", 1 / 0.5, 1.0, 10.0),
]

# Reference values from the methodology document.
EXPECTED = {
    "Straight": (0.000, 0.000),
    "Long gentle curve": (0.298, 0.267),
    "Half-segment 1km radius": (0.707, 0.500),
    "Short sharp curve": (0.633, 0.200),
}

TOLERANCE = 0.001


def hcbi_and_mac(kappa_series_per_m: np.ndarray):
    """Same formula as 04_compute_hcbi_segment_features.py's hcbi_from_kappa2_mean() and MAC."""
    hcbi = R0 * np.sqrt(np.mean(kappa_series_per_m ** 2))
    mac_per_km = np.mean(kappa_series_per_m) * 1000.0  # report in 1/km to match the reference table units
    return hcbi, mac_per_km


def build_synthetic_segment(kappa_per_km: float, curved_km: float, total_km: float, spacing_m: float = 10.0):
    n_total = int(round(total_km * 1000 / spacing_m))
    n_curved = int(round(curved_km * 1000 / spacing_m))
    kappa_per_m = kappa_per_km / 1000.0
    return np.concatenate([np.full(n_curved, kappa_per_m), np.full(n_total - n_curved, 0.0)])


def main():
    rows = []
    print("Synthetic reference check against the methodology document:\n")
    header = f"{'Case':<26}{'HCBI (ours)':>13}{'HCBI (reference)':>18}{'MAC (ours)':>13}{'MAC (reference)':>17}{'match':>8}"
    print(header)
    all_pass = True
    for name, geom, kappa, curved_km, total_km in CASES:
        series = build_synthetic_segment(kappa, curved_km, total_km)
        hcbi, mac = hcbi_and_mac(series)
        exp_hcbi, exp_mac = EXPECTED[name]
        passed = abs(hcbi - exp_hcbi) < TOLERANCE and abs(mac - exp_mac) < TOLERANCE
        all_pass &= passed
        print(f"{name:<26}{hcbi:>13.3f}{exp_hcbi:>18.3f}{mac:>13.3f}{exp_mac:>17.3f}{('PASS' if passed else 'FAIL'):>8}")
        rows.append(dict(case=name, geometry=geom, hcbi_ours=hcbi, hcbi_reference=exp_hcbi,
                          mac_ours=mac, mac_reference=exp_mac, passed=passed))

    pd.DataFrame(rows).to_csv(OUT_DIR / "synthetic_reference_check.csv", index=False)
    print(f"\nSaved {OUT_DIR / 'synthetic_reference_check.csv'}")
    print(f"\nOverall: {'ALL PASSED' if all_pass else 'SOME FAILED -- investigate before trusting HCBI/MAC further'}")


if __name__ == "__main__":
    main()
