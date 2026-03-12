# src/constants.py
"""Project-wide constants."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]  # repo/src/.. -> repo
DATA_DIR = ROOT / "data"
RESOURCES_DIR = ROOT / "resources"

# Filenames
X_FILENAME = "x_data.npy"
Y_FILENAME = "y_data.npy"
PREDICTIONS_FILENAME = "predictions.txt"

# Model/tag naming
MODEL_NAME_TAG = "sheykh_ruslan_fcn"

# Training defaults
RANDOM_SEED = 42
TEST_SIZE = 0.20
VAL_SIZE = 0.10

# MLflow
MLFLOW_TRACKING_URI = "http://kamnsv.com:55000/"
MLFLOW_EXPERIMENT_NAME = "LIne Regression HH"
