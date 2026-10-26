"""File locations for the whole pipeline. Edit DATA_DIR if your inputs live elsewhere."""
from pathlib import Path

REPO_DIR = Path(__file__).resolve().parent
DATA_DIR = REPO_DIR / "data"
OUTPUT_DIR = REPO_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

# Upstream national track library (see README, "Upstream inputs")
POINTS_PARQUET = DATA_DIR / "enriched_track_library_national_ABSOLUTEFINAL.parquet"
SEGMENT_FEATURES_CSV = DATA_DIR / "segment_features_national_ABSOLUTEFINAL2.csv"

# Raw dataset files (Wu et al., 2025)
STATIONS_CSV = DATA_DIR / "Train_station_locations_data.csv"
ADJACENCY_CSV = DATA_DIR / "Adjacent_railway_stations_mileage_data.csv"

# Train legs from the upstream delay decomposition
TRAIN_LEGS_PARQUET = DATA_DIR / "joined_legs_national_train.parquet"
HOLDOUT_LEGS_PARQUET = DATA_DIR / "joined_legs_national_holdout.parquet"
