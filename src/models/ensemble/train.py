import argparse
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import torch
import xgboost as xgb
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler

from src.common.config import settings
from src.models.neural_net.model import FraudNet

ROOT = Path(__file__).resolve().parents[3]
TRAIN_PATH = ROOT / "data" / "processed" / "train.parquet"
TEST_PATH = ROOT / "data" / "processed" / "test.parquet"
ARTIFACT_DIR = ROOT / "mlflow" / "artifacts"
TARGET = "Class"


def latest(pattern: str) -> Path:
    files = sorted(ARTIFACT_DIR.glob(pattern), key=lambda p: p.stat().st_mtime)
    if not files:
        raise FileNotFoundError(f"No artifact matching {pattern} in {ARTIFACT_DIR}")
    return files[-1]


def load_xgb(path: Path) -> xgb.XGBClassifier:
    model = xgb.XGBClassifier()
    model.load_model(str(path))
    return model


def load_nn(path: Path, input_dim: int, device: torch.device) -> FraudNet:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    state = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
    model = FraudNet(input_dim=input_dim).to(device)
    model.load_state_dict(state)
    model.eval()
    return model


def nn_proba(model: FraudNet, X: np.ndarray, device: torch.device, batch_size: int = 1024) -> np.ndarray:
    out = []
    with torch.no_grad():
        for i in range(0, len(X), batch_size):
            xb = torch.tensor(X[i : i + batch_size], dtype=torch.float32, device=device)
            out.append(torch.sigmoid(model(xb)).cpu().numpy())
    return np.concatenate(out)


def metrics(y, probs, threshold: float = 0.5) -> dict:
    preds = (probs >= threshold).astype(int)
    return {
        "accuracy": accuracy_score(y, preds),
        "precision": precision_score(y, preds, zero_division=0),
        "recall": recall_score(y, preds, zero_division=0),
        "f1": f1_score(y, preds, zero_division=0),
        "auc_roc": roc_auc_score(y, probs),
    }


def run(
    xgb_weight: float = 0.5,
    threshold: float = 0.5,
    xgb_path: Path | None = None,
    nn_path: Path | None = None,
):
    nn_weight = 1.0 - xgb_weight
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_df = pd.read_parquet(TRAIN_PATH)
    test_df = pd.read_parquet(TEST_PATH)
    feature_cols = [c for c in train_df.columns if c != TARGET]
    X_train = train_df[feature_cols].select_dtypes(include="number")
    X_test_df = test_df[feature_cols].select_dtypes(include="number")
    y_test = test_df[TARGET].astype(int).values

    scaler = StandardScaler().fit(X_train.values)
    X_test_scaled = scaler.transform(X_test_df.values)

    xgb_path = xgb_path or latest("xgboost_*.json")
    nn_path = nn_path or latest("fraud_nn_*.pt")

    xgb_model = load_xgb(xgb_path)
    nn_model = load_nn(nn_path, input_dim=X_test_scaled.shape[1], device=device)

    xgb_probs = xgb_model.predict_proba(X_test_df.values)[:, 1]
    nn_probs = nn_proba(nn_model, X_test_scaled.astype(np.float32), device)
    ens_probs = xgb_weight * xgb_probs + nn_weight * nn_probs

    xgb_metrics = metrics(y_test, xgb_probs, threshold)
    nn_metrics = metrics(y_test, nn_probs, threshold)
    ens_metrics = metrics(y_test, ens_probs, threshold)

    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    mlflow.set_experiment(settings.mlflow_experiment_name)

    with mlflow.start_run(run_name="ensemble-fraud") as mlrun:
        mlflow.log_params({
            "model": "ensemble",
            "xgb_weight": xgb_weight,
            "nn_weight": nn_weight,
            "threshold": threshold,
            "xgb_artifact": xgb_path.name,
            "nn_artifact": nn_path.name,
            "n_test": len(y_test),
            "n_features": X_test_scaled.shape[1],
        })
        mlflow.log_metrics({f"xgb_{k}": v for k, v in xgb_metrics.items()})
        mlflow.log_metrics({f"nn_{k}": v for k, v in nn_metrics.items()})
        mlflow.log_metrics(ens_metrics)

        print(f"Run: {mlrun.info.run_id}")
        print(f"XGBoost: {xgb_metrics}")
        print(f"NeuralNet: {nn_metrics}")
        print(f"Ensemble (xgb={xgb_weight}, nn={nn_weight}): {ens_metrics}")
        return ens_metrics


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--xgb-weight", type=float, default=0.5)
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--xgb-path", type=Path, default=None)
    p.add_argument("--nn-path", type=Path, default=None)
    args = p.parse_args()
    run(
        xgb_weight=args.xgb_weight,
        threshold=args.threshold,
        xgb_path=args.xgb_path,
        nn_path=args.nn_path,
    )


if __name__ == "__main__":
    main()
