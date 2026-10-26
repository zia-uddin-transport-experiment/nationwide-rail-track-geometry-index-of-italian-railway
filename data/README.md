# data/

Input files are not stored in the repository because of their size. 

| File | Size | Where it comes from |
|---|---|---|
| `enriched_track_library_national_ABSOLUTEFINAL.parquet` | ~805 MB | Upstream national track library (16,571,971 points at 10 m) |
| `segment_features_national_ABSOLUTEFINAL2.csv` | ~2 MB | Built from the parquet by `00_rebuild_segment_features.py` |
| `Train_station_locations_data.csv` | small | Italian Railway Network Dataset (Wu et al., 2025) |
| `Adjacent_railway_stations_mileage_data.csv` | small | Italian Railway Network Dataset (Wu et al., 2025) |
| `joined_legs_national_train.parquet` | large | Train legs with delay decomposition (upstream Paper 2 pipeline) |
| `joined_legs_national_holdout.parquet` | large | Same, unseen-segment holdout split |

Only `01_extract_line_class_osm.py` and the upstream track-library build also need:

- `osm_geofabrik/` with the Geofabrik Italy extract (`italy-*.osm.pbf`)
- `elevation_srtm/` with SRTM GL1 tiles

Dataset: Wu et al. (2025), *Scientific Data*, https://doi.org/10.1038/s41597-025-06385-8.
Files on figshare: https://doi.org/10.6084/m9.figshare.28891607.v2 (CC BY 4.0).
