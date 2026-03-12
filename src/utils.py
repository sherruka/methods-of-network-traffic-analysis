# src/utils.py
"""Utility functions: metrics and saving predictions."""

from pathlib import Path
from typing import Optional, Sequence

import numpy as np
from sklearn.metrics import mean_squared_error, r2_score

from constants import PREDICTIONS_FILENAME, RESOURCES_DIR


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Compute regression metrics: mse, rmse, r2."""
    mse = float(mean_squared_error(y_true, y_pred))
    rmse = float(mse**0.5)
    r2 = float(r2_score(y_true, y_pred))
    return {"mse": mse, "rmse": rmse, "r2": r2}


def save_predictions(
    y_pred: Sequence[float],
    out_dir: Optional[Path] = None,
    filename: str = PREDICTIONS_FILENAME,
) -> Path:
    """
    Save predictions to a text file, one value per line with 2 decimals.
    Returns full path to saved file.
    """
    out_dir = Path(out_dir) if out_dir is not None else RESOURCES_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / filename
    with open(out_path, "w", encoding="utf8") as fh:
        for p in y_pred:
            fh.write(f"{p:.2f}\n")
    return out_path
