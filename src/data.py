# src/data.py
"""Data loading and splitting utilities."""

from pathlib import Path
from typing import Optional, Tuple

import numpy as np
from sklearn.model_selection import train_test_split

from constants import DATA_DIR, RANDOM_SEED, TEST_SIZE, VAL_SIZE, X_FILENAME, Y_FILENAME


def load_numpy_data(
    x_path: Optional[Path] = None, y_path: Optional[Path] = None
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Load X and y numpy arrays from disk.

    If paths are not provided, default paths from constants are used.

    Raises
    ------
    FileNotFoundError
        If either file does not exist.
    """
    x_path = Path(x_path) if x_path is not None else DATA_DIR / X_FILENAME
    y_path = Path(y_path) if y_path is not None else DATA_DIR / Y_FILENAME

    if not x_path.exists() or not y_path.exists():
        raise FileNotFoundError(f"Data files not found at {x_path} and/or {y_path}")

    X = np.load(x_path)
    y = np.load(y_path).ravel()
    return X, y


def train_val_test_split(
    X: np.ndarray,
    y: np.ndarray,
    test_size: float = TEST_SIZE,
    val_size: float = VAL_SIZE,
    seed: int = RANDOM_SEED,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Split data into train, val and test sets and return them in order:
    X_train, X_val, X_test, y_train, y_val, y_test
    """
    X_train_full, X_test, y_train_full, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed
    )
    rel_val = val_size / (1.0 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_full, y_train_full, test_size=rel_val, random_state=seed
    )
    return X_train, X_val, X_test, y_train, y_val, y_test
