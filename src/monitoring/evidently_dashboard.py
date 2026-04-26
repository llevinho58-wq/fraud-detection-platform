from pathlib import Path

import pandas as pd
from evidently import Report, Dataset, DataDefinition, BinaryClassification
from evidently.presets import DataDriftPreset, ClassificationPreset

ROOT = Path(__file__).resolve().parents[2]
REF_PATH = ROOT / "data" / "processed" / "train.parquet"
CUR_PATH = ROOT / "data" / "processed" / "test.parquet"
OUT_DIR = ROOT / "logs" / "monitoring"
TARGET = "Class"
PREDICTION = "prediction"


def load_data():
    reference = pd.read_parquet(REF_PATH)
    current = pd.read_parquet(CUR_PATH)
    return reference, current


def build_data_definition(df: pd.DataFrame, with_prediction: bool) -> DataDefinition:
    numerical = [
        c for c in df.columns
        if c not in {TARGET, PREDICTION} and pd.api.types.is_numeric_dtype(df[c])
    ]
    classification = None
    if with_prediction:
        classification = [BinaryClassification(target=TARGET, prediction_labels=PREDICTION)]
    return DataDefinition(
        numerical_columns=numerical,
        classification=classification,
    )


def to_dataset(df: pd.DataFrame, data_definition: DataDefinition) -> Dataset:
    return Dataset.from_pandas(df, data_definition=data_definition)


def generate_reports():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    reference, current = load_data()

    drift_def = build_data_definition(reference, with_prediction=False)
    ref_ds = to_dataset(reference, drift_def)
    cur_ds = to_dataset(current, drift_def)

    drift = Report(metrics=[DataDriftPreset()])
    drift_snapshot = drift.run(reference_data=ref_ds, current_data=cur_ds)
    drift_path = OUT_DIR / "data_drift_report.html"
    drift_snapshot.save_html(str(drift_path))

    perf_path = None
    if PREDICTION in current.columns and PREDICTION in reference.columns:
        perf_def = build_data_definition(reference, with_prediction=True)
        ref_perf = to_dataset(reference, perf_def)
        cur_perf = to_dataset(current, perf_def)
        performance = Report(metrics=[ClassificationPreset()])
        perf_snapshot = performance.run(reference_data=ref_perf, current_data=cur_perf)
        perf_path = OUT_DIR / "model_performance_report.html"
        perf_snapshot.save_html(str(perf_path))
    else:
        print(f"Skipping performance report: '{PREDICTION}' column not found in data.")

    return drift_path, perf_path


if __name__ == "__main__":
    drift_path, perf_path = generate_reports()
    print(f"Drift report:       {drift_path}")
    print(f"Performance report: {perf_path}")
