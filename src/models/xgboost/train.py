from pathlib import Path

import mlflow
import mlflow.xgboost
import pandas as pd
import xgboost as xgb
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.model_selection import RandomizedSearchCV

from src.common.config import settings

PROJECT_ROOT = Path(__file__).resolve().parents[3]
TRAIN_PATH = PROJECT_ROOT / "data" / "processed" / "train.parquet"
ARTIFACT_DIR = PROJECT_ROOT / "mlflow" / "artifacts"
TARGET_COLUMN = "Class"

PARAM_DISTRIBUTIONS = {
    "n_estimators": [100, 200, 400, 800],
    "max_depth": [3, 5, 7, 9],
    "learning_rate": [0.01, 0.05, 0.1, 0.2],
    "subsample": [0.6, 0.8, 1.0],
    "colsample_bytree": [0.6, 0.8, 1.0],
    "min_child_weight": [1, 3, 5],
    "gamma": [0, 0.1, 0.3],
}


def load_data(path: Path, target: str):
    df = pd.read_parquet(path)
    y = df[target].astype(int)
    X = df.drop(columns=[target]).select_dtypes(include="number")
    return X, y


def evaluate(model, X, y) -> dict:
    preds = model.predict(X)
    proba = model.predict_proba(X)[:, 1]
    return {
        "accuracy": accuracy_score(y, preds),
        "precision": precision_score(y, preds, zero_division=0),
        "recall": recall_score(y, preds, zero_division=0),
        "f1": f1_score(y, preds, zero_division=0),
        "auc_roc": roc_auc_score(y, proba),
    }


def train(
    train_path: Path = TRAIN_PATH,
    target: str = TARGET_COLUMN,
    test_size: float = 0.2,
    n_iter: int = 5,
    cv_folds: int = 2,
    random_state: int = 42,
) -> str:
    X, y = load_data(train_path, target)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )

    scale_pos_weight = float((y_train == 0).sum()) / max((y_train == 1).sum(), 1)
    base = xgb.XGBClassifier(
        objective="binary:logistic",
        eval_metric="auc",
        tree_method="hist",
        scale_pos_weight=scale_pos_weight,
        random_state=random_state,
        n_jobs=-1,
    )

    search = RandomizedSearchCV(
        estimator=base,
        param_distributions=PARAM_DISTRIBUTIONS,
        n_iter=n_iter,
        scoring="roc_auc",
        cv=StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state),
        random_state=random_state,
        n_jobs=-1,
        refit=True,
        verbose=1,
    )

    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    mlflow.set_experiment(settings.mlflow_experiment_name)
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

    with mlflow.start_run(run_name="xgboost-fraud") as run:
        mlflow.log_params(
            {
                "model": "xgboost",
                "n_iter": n_iter,
                "cv_folds": cv_folds,
                "test_size": test_size,
                "scale_pos_weight": scale_pos_weight,
                "n_features": X_train.shape[1],
                "n_train": len(X_train),
                "n_test": len(X_test),
            }
        )

        search.fit(X_train, y_train)
        best = search.best_estimator_

        mlflow.log_params({f"best_{k}": v for k, v in search.best_params_.items()})
        mlflow.log_metric("cv_best_auc", float(search.best_score_))

        metrics = evaluate(best, X_test, y_test)
        mlflow.log_metrics(metrics)

        local_path = ARTIFACT_DIR / f"xgboost_{run.info.run_id}.json"
        best.get_booster().save_model(str(local_path))
        mlflow.xgboost.log_model(best, artifact_path="model")
        mlflow.log_artifact(str(local_path), artifact_path="model_file")

        print(f"Run: {run.info.run_id}")
        print(f"Best params: {search.best_params_}")
        print(f"Test metrics: {metrics}")
        print(f"Saved model: {local_path}")
        return run.info.run_id


if __name__ == "__main__":
    train()
