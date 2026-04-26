"""Download the Credit Card Fraud Detection dataset from Kaggle and run initial exploration.

Requires the Kaggle CLI to be authenticated (`~/.kaggle/kaggle.json`).
Dataset: mlg-ulb/creditcardfraud
"""
from __future__ import annotations

import argparse
import logging
import subprocess
import sys
import zipfile
from pathlib import Path

import pandas as pd

DATASET = "mlg-ulb/creditcardfraud"
FILE_NAME = "creditcard.csv"

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger("download_dataset")


def download(raw_dir: Path) -> Path:
    raw_dir.mkdir(parents=True, exist_ok=True)
    target = raw_dir / FILE_NAME
    if target.exists():
        log.info("Dataset already present at %s", target)
        return target

    log.info("Downloading %s via Kaggle CLI...", DATASET)
    subprocess.run(
        ["kaggle", "datasets", "download", "-d", DATASET, "-p", str(raw_dir)],
        check=True,
    )
    zip_path = raw_dir / "creditcardfraud.zip"
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(raw_dir)
    zip_path.unlink(missing_ok=True)
    return target


def explore(csv_path: Path) -> None:
    df = pd.read_csv(csv_path)
    log.info("Shape: %s", df.shape)
    log.info("Columns: %s", list(df.columns))
    log.info("Missing values total: %d", int(df.isna().sum().sum()))
    log.info("Class distribution:\n%s", df["Class"].value_counts().to_string())
    fraud_pct = df["Class"].mean() * 100
    log.info("Fraud rate: %.4f%%", fraud_pct)
    log.info("Amount stats:\n%s", df["Amount"].describe().to_string())


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "data" / "raw",
    )
    args = parser.parse_args()

    csv_path = download(args.raw_dir)
    explore(csv_path)
    log.info("Done. Raw data at %s", csv_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
