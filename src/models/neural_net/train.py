import argparse
from pathlib import Path

import mlflow
import mlflow.pytorch
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from src.models.neural_net.model import FraudNet

ROOT = Path(__file__).resolve().parents[3]
TRAIN_PATH = ROOT / "data" / "processed" / "train.parquet"
TEST_PATH = ROOT / "data" / "processed" / "test.parquet"
ARTIFACT_DIR = ROOT / "mlflow" / "artifacts"
TARGET = "Class"


def load_data():
    train_df = pd.read_parquet(TRAIN_PATH)
    test_df = pd.read_parquet(TEST_PATH)
    feature_cols = [c for c in train_df.columns if c != TARGET]
    scaler = StandardScaler()
    X_train = scaler.fit_transform(train_df[feature_cols].values)
    X_test = scaler.transform(test_df[feature_cols].values)
    y_train = train_df[TARGET].values.astype(np.float32)
    y_test = test_df[TARGET].values.astype(np.float32)
    return X_train, y_train, X_test, y_test, feature_cols


def make_loader(X, y, batch_size, shuffle):
    ds = TensorDataset(torch.tensor(X, dtype=torch.float32), torch.tensor(y, dtype=torch.float32))
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)


def evaluate(model, loader, device):
    model.eval()
    probs, ys = [], []
    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device)
            p = torch.sigmoid(model(xb)).cpu().numpy()
            probs.append(p)
            ys.append(yb.numpy())
    probs = np.concatenate(probs)
    ys = np.concatenate(ys)
    preds = (probs >= 0.5).astype(int)
    return {
        "accuracy": accuracy_score(ys, preds),
        "precision": precision_score(ys, preds, zero_division=0),
        "recall": recall_score(ys, preds, zero_division=0),
        "f1": f1_score(ys, preds, zero_division=0),
        "auc_roc": roc_auc_score(ys, probs),
    }


def train(
    epochs: int = 50,
    batch_size: int = 512,
    lr: float = 1e-3,
    patience: int = 5,
    val_frac: float = 0.1,
    seed: int = 42,
):
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    X_train, y_train, X_test, y_test, feature_cols = load_data()

    n_val = int(len(X_train) * val_frac)
    idx = np.random.permutation(len(X_train))
    val_idx, tr_idx = idx[:n_val], idx[n_val:]
    X_tr, y_tr = X_train[tr_idx], y_train[tr_idx]
    X_val, y_val = X_train[val_idx], y_train[val_idx]

    train_loader = make_loader(X_tr, y_tr, batch_size, True)
    val_loader = make_loader(X_val, y_val, batch_size, False)
    test_loader = make_loader(X_test, y_test, batch_size, False)

    pos = float(y_tr.sum())
    neg = float(len(y_tr) - pos)
    pos_weight = torch.tensor([neg / max(pos, 1.0)], device=device)

    model = FraudNet(input_dim=X_tr.shape[1]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(f"file://{ROOT / 'mlflow'}")
    mlflow.set_experiment("fraud_detection_nn")

    with mlflow.start_run() as run:
        mlflow.log_params({
            "epochs": epochs,
            "batch_size": batch_size,
            "lr": lr,
            "patience": patience,
            "input_dim": X_tr.shape[1],
            "hidden_dims": "128,64,32",
            "dropout": 0.3,
            "pos_weight": float(pos_weight.item()),
        })

        best_val_auc = -1.0
        best_state = None
        epochs_no_improve = 0

        for epoch in range(1, epochs + 1):
            model.train()
            total_loss = 0.0
            for xb, yb in train_loader:
                xb, yb = xb.to(device), yb.to(device)
                optimizer.zero_grad()
                logits = model(xb)
                loss = criterion(logits, yb)
                loss.backward()
                optimizer.step()
                total_loss += loss.item() * xb.size(0)
            train_loss = total_loss / len(train_loader.dataset)

            val_metrics = evaluate(model, val_loader, device)
            mlflow.log_metric("train_loss", train_loss, step=epoch)
            for k, v in val_metrics.items():
                mlflow.log_metric(f"val_{k}", v, step=epoch)
            print(f"epoch {epoch}: train_loss={train_loss:.4f} val_auc={val_metrics['auc_roc']:.4f}")

            if val_metrics["auc_roc"] > best_val_auc:
                best_val_auc = val_metrics["auc_roc"]
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1
                if epochs_no_improve >= patience:
                    print(f"Early stopping at epoch {epoch}")
                    break

        if best_state is not None:
            model.load_state_dict(best_state)

        test_metrics = evaluate(model, test_loader, device)
        for k, v in test_metrics.items():
            mlflow.log_metric(f"test_{k}", v)
        print("Test metrics:", test_metrics)

        artifact_path = ARTIFACT_DIR / f"fraud_nn_{run.info.run_id}.pt"
        torch.save({"state_dict": model.state_dict(), "feature_cols": feature_cols}, artifact_path)
        mlflow.pytorch.log_model(model, artifact_path="model")
        mlflow.log_artifact(str(artifact_path))

        return test_metrics


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--patience", type=int, default=5)
    args = p.parse_args()
    train(epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, patience=args.patience)


if __name__ == "__main__":
    main()
