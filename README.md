# Railway Track Geometry Index (HCBI / GBI)

Segment-level curvature and gradient burden indices for the Italian national railway network, built for a master's project and peer-review article on train delay prediction. Every directed station-to-station track segment gets a horizontal curvature index (HCBI), a gradient index (GBI), vertical curvature measures and a set of companion metrics, ranked nationally and within line class.

## Output

`outputs/HCBI_index.csv`: one row per directed segment, 28 columns. Output files are not stored in the repository; the pipeline writes them to the outputs folder.

| Count | Value |
|---|---|
| Segments in the final index | 10,185 |
| Directed station pairs | 3,344 |
| Routes | 1,277 |
| HCBI median / mean | 0.740 / 0.851 |
| GBI median / mean / max | 1.112 / 1.141 / 3.5 |

Formulas, constants and their sources are in [METHODOLOGY.md](METHODOLOGY.md).

## Data

- **Operations and stations:** Italian Railway Network Dataset, Wu et al. (2025), *Scientific Data*, [doi:10.1038/s41597-025-06385-8](https://doi.org/10.1038/s41597-025-06385-8). January to June 2024, 2,678,291 station-stop records. CC BY 4.0.
- **Track geometry:** national track library of 16,571,971 points at 10 m spacing over 10,747 directed segments, built from the Geofabrik OpenStreetMap extract for Italy, with SRTM GL1 elevation cross-checked against Copernicus GLO-30.

The data is not in the repository. [data/README.md](data/README.md) lists every file and where it comes from.

### Data credits

© OpenStreetMap contributors. OpenStreetMap data is available under the Open Database License (ODbL): https://www.openstreetmap.org/copyright

Produced using Copernicus WorldDEM-30 © DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH 2014-2018 provided under COPERNICUS by the European Union and ESA; all rights reserved. The organisations in charge of the Copernicus programme by law or by delegation do not incur any liability for any use of the Copernicus WorldDEM-30.

The MIT License in this repository covers the code only. The data keep their own licenses.

## Pipeline

Run the scripts in number order from the repository folder. Each one reads from `data/` or `outputs/` and writes to `outputs/`.

### Upstream inputs (run once, before this pipeline)

| File | Role |
|---|---|
| `build_track_library.py` | Builds station-to-station paths on the OSM rail graph, resamples to 10 m, attaches elevation |
| `enrich_track_library.py` | Adds rolling gradient (21 points, ~200 m) and curvature (31 points, ~300 m) per point |
| `aggregate_track_features.py` | Aggregates points into segment features (length, climb, G_RMS) |
| `00_rebuild_segment_features.py` | Rebuilds the segment table from the cleaned point library |

Between enrichment and step 00 the point library went through a separate gradient-cleaning stage (Copernicus cross-check, tunnel and bridge interpolation) that is not part of this repository. Its output is the `ABSOLUTEFINAL` parquet the pipeline starts from.

### Index 

| Step | File | What it does | Main output |
|---|---|---|---|
| 01 | `01_extract_line_class_osm.py` | OSM maxspeed and usage (main/branch) per station pair | `line_class_osm.csv` |
| 02 | `02_analyze_hcbi_thresholds.py` | Picks the curved (2000 m) and sharp (500 m) radius thresholds | `candidate_curvature_thresholds.csv` |
| 03 | `03_derive_signed_curvature.py` | Gives curvature a left/right sign, counts curve reversals | `signed_curvature_points.parquet`, `reversal_counts_by_segment.csv` |
| 04 | `04_compute_hcbi_segment_features.py` | Spike cleaning, ceilings, HCBI, GBI, companions, percentiles | `hcbi_segment_features.csv` |
| 05 | `05_compute_mid_resolution_curvature.py` | Curvature at a 150 m window | `mid_resolution_curvature.parquet` |
| 06 | `06_compute_resolution_stability.py` | Compares 3 resolutions, adds `HCBI_mid` | `resolution_stability_3way.csv` |
| 07 | `07_compute_vertical_curvature.py` | Vertical curvature from a local quadratic fit | `vertical_curvature_segment_summary.csv` |
| 08 | `08_merge_vertical_curvature.py` | Adds `k_v_rms`, `k_v_mean_abs`, `k_v_max_abs` | updates `hcbi_segment_features.csv` |
| 09 | `09_analyze_threshold_sensitivity.py` | Checks the 2000 m / 500 m thresholds are not fragile | `threshold_sensitivity_*.csv` |

### Data-quality corrections

| Step | File | What it does |
|---|---|---|
| 10 | `10_apply_gbi_ceiling.py` | Caps GBI at 3.5 (already done inside step 04 on a fresh run; kept as the record of the fix) |
| 11 | `11_flag_route_length_failures.py` | Excludes segments whose path is more than 2x the straight-line station distance |
| 12 | `12_fix_28point_gradient_corrections.py` | Applies manually verified elevations at 26 locations |
| 13 | `13_build_clean_index.py` | Writes the final 28-column index |
| 14 | `14_join_hcbi_route_exact.py` | Joins the index onto train legs, using each train's own route where known |

### Validation

| Step | File | What it checks |
|---|---|---|
| 15 | `15_validate_hcbi.py` | Correlations, resolution stability, Brenner Pass real-world check |
| 16 | `16_validate_synthetic_reference.py` | Formula against hand-built synthetic segments |
| 17 | `17_verify_fixes.py` | The data-quality corrections above actually landed |
| 18 | `18_independent_grms_gbi_check.ipynb` | Recomputes G_RMS from the raw points |

## Running

```bash
pip install -r requirements.txt
# put the input files in data/ (see data/README.md)
python 02_analyze_hcbi_thresholds.py
python 03_derive_signed_curvature.py
# ... continue in number order
```

Step 01 needs the OSM extract and is slow; most steps from 02 to 12 read the 805 MB point library and take a few minutes each. Start Jupyter from the repository folder so the notebook can import `config.py`.

## Data-quality findings

An independent audit of the first version of this index raised several issues. Each one was checked against the data before acting on it.

- **Broken path reconstruction.** 543 segments had a reconstructed path more than twice the straight-line distance between their stations. The cause is a missing local link in the OSM rail graph, which sends the shortest-path search around a distant corridor. These segments are excluded, together with 19 segments that were already unusable, 562 in total (5.23%).
- **GBI ceiling.** GBI reused an upstream gradient summary that never passed through the 3.5% point cap. GBI is now capped at 3.5, and 26 locations were corrected with manually verified elevations instead of only being capped.
- **Shared station pairs.** Several routes share a station pair but carried different HCBI values. The point geometry is identical; the difference comes from the 300 m smoothing window reaching past short segments into each route's own continuation. The leg join now uses each train's own route where the adjacency data resolves it.
- **Signed curvature.** The audit reported that curvature reversals could not be reproduced from the supplied files. Step 03 derives the sign from the coordinates; its magnitude matches the stored curvature with 0 mismatches over 16,571,971 points (max difference 3.5e-8).

## Known limitations

- Broken paths are excluded, not repaired in the OSM graph.
- Two of the 28 manually checked locations are not applied because OSM points mismatch.
- Vertical curvature has not been checked for the shared-pair smoothing effect described above.
- The upstream gradient-cleaning stage is not included, so the pipeline starts from the cleaned point library.

## Citation

If you use the index, please also cite the dataset: Wu et al. (2025), *Scientific Data*, doi:10.1038/s41597-025-06385-8.
