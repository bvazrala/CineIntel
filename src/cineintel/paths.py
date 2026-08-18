from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MOVIELENS_DIR = RAW_DATA_DIR / "ml-latest-small"
REPORTS_DIR = PROJECT_ROOT / "reports"
