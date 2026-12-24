# Methodology

All indices are computed per directed segment: one `(route_id, from_station, to_station)`. Track points are spaced 10 m apart along the segment's chainage `s`, so segment means are length-weighted without extra weights.

## 1. Inputs per point

| Column | Meaning |
|---|---|
| `curvature_1_per_m` | Unsigned three-point (Menger) curvature, $\kappa = 1/R$ |
| `local_curvature_300m` | Least-squares circle fit over 31 points (~300 m) |
| `local_gradient_200m` | Least-squares slope of elevation over 21 points (~200 m), signed in the direction of travel |
| `is_tunnel`, `is_bridge` | OSM structure tags |

## 2. Cleaning before any index

**Curvature spikes.** A point is treated as a numerical artifact of the circle fit when

$$\kappa_i > \tfrac{1}{150} \quad\text{and}\quad \kappa_i \ge 5 \cdot \operatorname{median}_{11}(\kappa)_i$$

where $\operatorname{median}_{11}$ is the centred 11-point median of the same segment. Such points are replaced by that median. 69.7% of the points above the ceiling were spikes of this kind.

**Ceilings.** After spike cleaning, curvature is capped at $1/150$ m⁻¹ and the point gradient at $\pm 0.035$. Both values come from Commission Regulation (EU) No 1299/2014 (TSI INF): minimum horizontal radius 150 m (Sec. 4.2.3.4) and gradients up to 35 mm/m (Sec. 4.2.3.3). They are design limits for new lines, so they are applied only after the spike test, never as a blanket filter. highlighting the OSM data is not strictly applying the centreline for data accumulation.

## 3. Horizontal curvature (HCBI and companions)

$$\mathrm{HCBI} = R_0\sqrt{\frac{1}{n}\sum_{i=1}^{n}\kappa_i^2}, \qquad R_0 = 1000\ \text{m}$$

computed on the cleaned, capped `local_curvature_300m`. A segment on a constant 1 km radius scores exactly 1.

| Column | Definition |
|---|---|
| `HCBI_raw` | Same formula on the unsmoothed `curvature_1_per_m` |
| `HCBI_mid` | Same formula on a 15-point (~150 m) circle fit |
| `MAC` | $\frac{1}{n}\sum \kappa_i$ |
| `P95_curvature` | 95th percentile of $\kappa$ |
| `min_stable_radius_m` | $1/\max\kappa$ |
| `curved_length_share_pct` | % of segment length with $\kappa > 1/2000$ (radius under 2000 m) |
| `sharp_curve_exposure_pct` | % of segment length with $\kappa > 1/500$ (radius under 500 m) |
| `sinuosity` | Path length divided by the straight-line distance between the segment's end points |
| `HCBI_rolling_extreme` | HCBI of the worst full 300-point (~3 km) window; whole-segment HCBI if the segment is shorter |

The 2000 m and 500 m thresholds were chosen from the national curvature distribution (step 02) and tested against 1500 to 2500 m and 400 to 600 m (step 09); segment rankings stayed stable (pairwise correlation 0.967 to 0.998 and 0.838 to 0.994).

## 4. Signed curvature and reversals

The stored curvature has no direction. The sign is recovered from the coordinates: for three consecutive points projected to local metres, the signed triangle area $A$ gives

$$\kappa_i^{\pm} = \frac{4A(P_{i-1}, P_i, P_{i+1})}{|P_{i-1}P_i|\,|P_iP_{i+1}|\,|P_{i+1}P_{i-1}|}$$

positive for a left turn, negative for a right turn. Its magnitude reproduces `curvature_1_per_m` with 0 mismatches over 16,571,971 points (max difference 3.5e-8).

A reversal is a sign change between consecutive points that both have $|\kappa^{\pm}| > 1/2000$; gentler points are ignored so measurement jitter on straight track does not count. `reversal_density_raw_per_km` is the count divided by segment length in km.

## 5. Gradient (GBI)

$$\mathrm{GBI} = \min\left(\frac{G_{RMS}}{g_0},\ 3.5\right), \qquad g_0 = 0.01$$

$G_{RMS}$ is the RMS of `local_gradient_200m` over the segment. A segment at a constant 10‰ grade scores 1; the cap corresponds to the 35 mm/m TSI limit.

| Column | Definition |
|---|---|
| `mean_gradient_signed` | Mean capped gradient, keeps its sign |
| `net_grade_raw` | (total climb − total descent) / segment length |

## 6. Vertical curvature

A quadratic $z(s) = a s^2 + b s + c$ is fitted to elevation over 21 points (~200 m), requiring at least 18 valid points so segment edges do not bias the fit. Then

$$k_v = \frac{2a}{(1 + b^2)^{3/2}}$$

positive in a sag, negative on a crest. Points with $|k_v| \ge 5\times$ their 11-point median are replaced by that median, and $|k_v|$ is capped at $1/1584$ m⁻¹, the tightest vertical radius listed in EN 13803. Elevation through tunnels and over bridges is interpolated upstream, so those points are left out of the segment summaries `k_v_rms`, `k_v_mean_abs` and `k_v_max_abs`.

## 7. Percentiles

`HCBI_percentile_national` and `GBI_percentile_national` are rank percentiles among all usable segments (pandas `rank(pct=True) × 100`). Rank is used instead of min-max scaling so that a handful of extreme mountain segments cannot compress everyone else's range. The `_by_usage_class` versions rank within the OSM usage class (main or branch line).

## 8. Data-quality rules

| Rule | Effect |
|---|---|
| Segment marked degenerate | All computed metrics nulled; excluded from rankings and from the final index |
| Path longer than 2× the straight-line distance between the two stations (station registry coordinates) | Flagged `path_reconstruction_failed_excluded`, treated as degenerate. 543 segments |
| Manually verified elevations | 26 locations corrected from a field check of satellite and map elevations; 2 more left out because of points mismatch (wrong points) |

## 9. Joining the index to train legs

Each leg is matched on its own `route_id` when the adjacency table maps its train to exactly one route (`match_method = route_exact`). Otherwise it takes the median over the routes sharing that station pair (`pair_fallback`), with `geometry_confidence_HCBI_range` giving the spread across those routes. Excluded segments are never joined; legs that only have excluded geometry stay `unmatched`.

## 10. Validation

| Check | Result |
|---|---|
| G_RMS recomputed independently from raw points | Max difference 1e-16 |
| Synthetic segments (straight, gentle curve, half curve, sharp curve) | HCBI and MAC match the reference values |
| Gradient sign on reversed directions (A→B vs B→A) | Correlation 0.9995 with the negated value |
| Tunnel and bridge points vs open track, mean $\lvert k_v \rvert$ | 0.20×, consistent with interpolated elevation |
| Brenner Pass line | GBI and the rolling extreme rank high near the summit, as expected for a mountain crossing |
