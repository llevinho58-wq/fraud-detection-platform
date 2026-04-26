"""Preprocessing pipeline for the credit card fraud dataset.

Steps:
  1. Load raw CSV from data/raw/
  2. Explore: shape, missing values, class distribution
  3. Drop duplicates and any rows with missing values
  4. Scale `Amount` and `Time` with StandardScaler (V1..V28 are already PCA components)
  5. Stratified train/test split
  6. Apply SMOTE to the training split only (never resample test data)
  7. Persist processed splits to data/processed/ as parquet
"""
from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger("preprocess")

TARGET = "Class"
SCALE_COLS = ("Amount", "Time")


@dataclass
class PreprocessConfig:
    raw_path: Path
    processed_dir: Path
    test_size: float = 0.2
    random_state: int = 42
    smote_k_neighbors: int = 5


def _explore(df: pd.DataFrame) -> None:
    log.info("Shape: %s", df.shape)
    missing = df.isna().sum()
    missing = missing[missing > 0]
    if missing.empty:
        log.info("Missing values: none")
    else:
        log.info("Missing values:\n%s", missing.to_string())
    if TARGET in df.columns:
        counts = df[TARGET].value_counts().to_dict()
        total = len(df)
        fraud = counts.get(1, 0)
        log.info(
            "Class distribution: %s (fraud rate=%.4f%%)",
            counts,
            100.0 * fraud / total if total else 0.0,
        )


def _clean(df: pd.DataFrame) -> pd.DataFrame:
    n0 = len(df)
    df = df.drop_duplicates().dropna().reset_index(drop=True)
    log.info("Cleaning removed %d rows (%d -> %d)", n0 - len(df), n0, len(df))
    return df


def _split_scale(
    df: pd.DataFrame, cfg: PreprocessConfig
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, StandardScaler]:
    X = df.drop(columns=[TARGET])
    y = df[TARGET].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=cfg.test_size, random_state=cfg.random_state, stratify=y
    )

    scaler = StandardScaler()
    X_train.loc[:, list(SCALE_COLS)] = scaler.fit_transform(X_train[list(SCALE_COLS)])
    X_test.loc[:, list(SCALE_COLS)] = scaler.transform(X_test[list(SCALE_COLS)])
    return X_train, X_test, y_train, y_test, scaler


def _resample(X: pd.DataFrame, y: pd.Series, cfg: PreprocessConfig) -> tuple[pd.DataFrame, pd.Series]:
    log.info("Pre-SMOTE class counts: %s", dict(y.value_counts()))
    smote = SMOTE(random_state=cfg.random_state, k_neighbors=cfg.smote_k_neighbors)
    X_res, y_res = smote.fit_resample(X, y)
    log.info("Post-SMOTE class counts: %s", dict(pd.Series(y_res).value_counts()))
    return pd.DataFrame(X_res, columns=X.columns), pd.Series(y_res, name=TARGET)


def run(cfg: PreprocessConfig) -> None:
    cfg.processed_dir.mkdir(parents=True, exist_ok=True)
    log.info("Loading raw data from %s", cfg.raw_path)
    df = pd.read_csv(cfg.raw_path)
    _explore(df)
    df = _clean(df)

    X_train, X_test, y_train, y_test, scaler = _split_scale(df, cfg)
    X_train_res, y_train_res = _resample(X_train, y_train, cfg)

    train_out = cfg.processed_dir / "train.parquet"
    test_out = cfg.processed_dir / "test.parquet"
    pd.concat([X_train_res, y_train_res], axis=1).to_parquet(train_out, index=False)
    pd.concat([X_test.reset_index(drop=True), y_test.reset_index(drop=True)], axis=1).to_parquet(
        test_out, index=False
    )
    joblib.dump(scaler, cfg.processed_dir / "scaler.joblib")

    log.info("Wrote %s (%d rows)", train_out, len(X_train_res))
    log.info("Wrote %s (%d rows)", test_out, len(X_test))


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-path", type=Path, default=root / "data" / "raw" / "creditcard.csv")
    parser.add_argument("--processed-dir", type=Path, default=root / "data" / "processed")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args()

    run(
        PreprocessConfig(
            raw_path=args.raw_path,
            processed_dir=args.processed_dir,
            test_size=args.test_size,
            random_state=args.random_state,
        )
    )


if __name__ == "__main__":
    main()
