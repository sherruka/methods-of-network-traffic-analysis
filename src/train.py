# src/train.py
"""Training loop using PyTorch."""

import time
from typing import Any, Dict

import mlflow
import mlflow.pytorch
import numpy as np
import torch
from torch import optim
from torch.utils.data import DataLoader, TensorDataset

from constants import (
    MLFLOW_EXPERIMENT_NAME,
    MLFLOW_TRACKING_URI,
    MODEL_NAME_TAG,
    RANDOM_SEED,
    RESOURCES_DIR,
)
from model import FCNRegressor
from utils import compute_metrics, save_predictions


def set_seed(seed: int = RANDOM_SEED) -> None:
    """Set seeds for reproducibility."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_model(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    params: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Train a PyTorch FCN with given params and return results dict.

    params keys: hidden_units (tuple), dropout (float), lr (float),
                 batch_size (int), epochs (int), patience (int)
    """
    set_seed()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    input_dim = X_train.shape[1]
    model = FCNRegressor(
        input_dim=input_dim,
        hidden_units=params["hidden_units"],
        dropout=params.get("dropout", 0.0),
    )
    model.to(device)

    optimizer = optim.Adam(model.parameters(), lr=params.get("lr", 1e-3))
    loss_fn = torch.nn.MSELoss()

    train_ds = TensorDataset(
        torch.from_numpy(X_train).float(), torch.from_numpy(y_train).float()
    )
    val_ds = TensorDataset(
        torch.from_numpy(X_val).float(), torch.from_numpy(y_val).float()
    )
    test_ds = TensorDataset(
        torch.from_numpy(X_test).float(), torch.from_numpy(y_test).float()
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=int(params.get("batch_size", 32)),
        shuffle=True,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_ds, batch_size=max(1, int(params.get("batch_size", 32))), shuffle=False
    )
    test_loader = DataLoader(
        test_ds, batch_size=max(1, int(params.get("batch_size", 32))), shuffle=False
    )

    best_val_loss = float("inf")
    best_epoch = -1
    patience = int(params.get("patience", 10))
    epochs = int(params.get("epochs", 50))
    history = {"train_loss": [], "val_loss": []}
    start_time = time.time()
    best_state = None

    for epoch in range(1, epochs + 1):
        model.train()
        train_losses = []
        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            optimizer.zero_grad()
            pred = model(xb)
            loss = loss_fn(pred, yb)
            loss.backward()
            optimizer.step()
            train_losses.append(float(loss.item()))
        train_loss = float(np.mean(train_losses)) if train_losses else 0.0

        # validation
        model.eval()
        val_losses = []
        with torch.no_grad():
            for xb, yb in val_loader:
                xb = xb.to(device)
                yb = yb.to(device)
                pred = model(xb)
                loss = loss_fn(pred, yb)
                val_losses.append(float(loss.item()))
        val_loss = float(np.mean(val_losses)) if val_losses else 0.0

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)

        # early stopping
        if val_loss < best_val_loss - 1e-8:
            best_val_loss = val_loss
            best_epoch = epoch
            # store CPU copy of state dict
            best_state = {k: v.cpu() for k, v in model.state_dict().items()}
        elif epoch - best_epoch >= patience:
            print(
                f"Early stopping at epoch {epoch}, best_epoch={best_epoch}, best_val_loss={best_val_loss:.6f}"
            )
            break

        if epoch % 5 == 0 or epoch == 1:
            print(
                f"Epoch {epoch}/{epochs}: train_loss={train_loss:.6f}, val_loss={val_loss:.6f}"
            )

    total_time = time.time() - start_time

    if best_state is not None:
        model.load_state_dict(best_state)
    model.to(device)

    # evaluate on test
    model.eval()
    all_preds = []
    all_targets = []
    with torch.no_grad():
        for xb, yb in test_loader:
            xb = xb.to(device)
            pred = model(xb).cpu().numpy()
            all_preds.extend(pred.tolist())
            all_targets.extend(yb.numpy().tolist())

    all_preds_np = np.array(all_preds)
    all_targets_np = np.array(all_targets)
    metrics = compute_metrics(all_targets_np, all_preds_np)

    # save model locally
    RESOURCES_DIR.mkdir(parents=True, exist_ok=True)
    model_path = RESOURCES_DIR / f"{MODEL_NAME_TAG}_pth.pt"
    torch.save(model.state_dict(), model_path)

    # save predictions
    preds_path = save_predictions(all_preds_np.tolist())

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)

    with mlflow.start_run(run_name=MODEL_NAME_TAG) as run:

        mlflow.log_params(params)

        # log final metrics
        for k, v in metrics.items():
            mlflow.log_metric(f"{k}_test", v)

        mlflow.log_metric("r2_score_test", metrics["r2"])
        mlflow.log_metric("train_time_sec", total_time)

        # log model
        mlflow.pytorch.log_model(model, artifact_path="model")

        run_id = run.info.run_id

    result = {
        "model_path": str(model_path),
        "predictions_path": str(preds_path),
        "metrics": metrics,
        "train_history": history,
        "train_time_sec": total_time,
        "run_id": run_id,
    }
    return result


if __name__ == "__main__":
    # Local entrypoint for script execution
    # Import data utilities here to avoid circular import at module import time
    import sys

    from data import load_numpy_data, train_val_test_split

    print("Running src.train as script — loading data...")

    try:
        X, y = load_numpy_data()
    except FileNotFoundError as exc:
        print(
            "ERROR: data files not found. Put 'x_data.npy' and 'y_data.npy' into the 'data/' folder."
        )
        print("Details:", exc)
        sys.exit(1)

    # split
    X_train, X_val, X_test, y_train, y_val, y_test = train_val_test_split(X, y)

    print(
        f"Data shapes: X_train={X_train.shape}, X_val={X_val.shape}, X_test={X_test.shape}"
    )

    # training parameters
    params = {
        "model_name": MODEL_NAME_TAG,
        "hidden_units": (128, 64),
        "dropout": 0.1,
        "lr": 1e-3,
        "batch_size": 32,
        "epochs": 150,
        "patience": 7,
    }

    print("Starting training with params:", params)
    result = train_model(X_train, y_train, X_val, y_val, X_test, y_test, params)

    print("\nTraining finished.")
    print("Train time (sec):", f"{result['train_time_sec']:.2f}")
    print("Metrics:", result["metrics"])
    print("Model saved to:", result["model_path"])
    print("Predictions saved to:", result["predictions_path"])
    if result.get("run_id") is not None:
        print("MLflow run_id:", result["run_id"])
    else:
        print("MLflow is disabled in this draft (run_id=None).")
