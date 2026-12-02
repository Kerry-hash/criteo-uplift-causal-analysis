"""Project-wide configuration and reproducibility settings."""

from __future__ import annotations

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
REPORTS_DIR = ROOT_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
METRICS_PATH = REPORTS_DIR / "metrics.json"

DEFAULT_CSV_PATH = RAW_DATA_DIR / "criteo_uplift.csv"
DEFAULT_GZ_PATH = RAW_DATA_DIR / "criteo_uplift.csv.gz"
OFFICIAL_GZ_PATH = RAW_DATA_DIR / "criteo-research-uplift-v2.1.csv.gz"
SYNTHETIC_PATH = RAW_DATA_DIR / "synthetic_rct.csv"
VALIDATION_PREDICTIONS_PATH = PROCESSED_DATA_DIR / "validation_predictions.csv.gz"

FEATURES = [f"f{i}" for i in range(12)]
BINARY_COLUMNS = ["treatment", "visit", "conversion", "exposure"]
REQUIRED_COLUMNS = FEATURES + BINARY_COLUMNS
PRIMARY_OUTCOME = "visit"
SECONDARY_OUTCOME = "conversion"

SEED = 42
VALIDATION_FRACTION = 0.30
SAMPLE_SIZE = 1_000_000
SYNTHETIC_ROWS = 30_000

XGBOOST_PARAMS = {
    "n_estimators": 180,
    "max_depth": 4,
    "learning_rate": 0.05,
    "subsample": 0.85,
    "colsample_bytree": 0.85,
    "min_child_weight": 5,
    "reg_lambda": 1.0,
    "tree_method": "hist",
    "n_jobs": 4,
    "random_state": SEED,
}

DATA_REVISION = "82811785048bb633de2d55c02bab4e57066e6423"
DATA_URL = (
    "https://huggingface.co/datasets/criteo/criteo-uplift/resolve/"
    f"{DATA_REVISION}/criteo-research-uplift-v2.1.csv.gz"
)
DATA_SHA256 = "2716e1bf0fd157a93b5bf86924d9088419dfbac2022c6cd90030220634f616dc"
CRITEO_TOTAL_ROWS = 13_979_592
DATA_LICENSE = "CC BY-NC-SA 4.0"
DATA_PAGE = "https://ailab.criteo.com/criteo-uplift-prediction-dataset/"


def ensure_directories() -> None:
    for directory in (
        RAW_DATA_DIR,
        PROCESSED_DATA_DIR,
        REPORTS_DIR,
        FIGURES_DIR,
        ROOT_DIR / "notebooks",
        ROOT_DIR / "docs",
    ):
        directory.mkdir(parents=True, exist_ok=True)
