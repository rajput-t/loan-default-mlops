"""Paths and names shared by train.py, predict.py and api.py.

Paths are resolved from the repository root, so the scripts work from any
working directory (e.g. `python src/train.py` from the repo root).
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

DATA_PATH  = ROOT / "data" / "loan_data.csv"   # Kaggle "Give Me Some Credit" cs-training.csv
MLRUNS_URI = (ROOT / "mlruns").as_uri()        # local MLflow tracking + model registry

EXPERIMENT_NAME  = "loan_default_prediction"
REGISTERED_MODEL = "loan_default_classifier"   # every candidate is a version of this model
CHAMPION_ALIAS   = "champion"                  # train.py points this at the best version
CHAMPION_URI     = f"models:/{REGISTERED_MODEL}@{CHAMPION_ALIAS}"
