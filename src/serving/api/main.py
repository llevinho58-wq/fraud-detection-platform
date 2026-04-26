from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import xgboost as xgb
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from sklearn.preprocessing import StandardScaler

from src.models.neural_net.model import FraudNet

ROOT = Path(__file__).resolve().parents[3]
ARTIFACT_DIR = ROOT / "mlflow" / "artifacts"
TRAIN_PATH = ROOT / "data" / "processed" / "train.parquet"
TARGET = "Class"

XGB_WEIGHT = 0.5
NN_WEIGHT = 0.5
THRESHOLD = 0.5

state: dict = {}


def _latest(pattern: str) -> Path:
    files = sorted(ARTIFACT_DIR.glob(pattern), key=lambda p: p.stat().st_mtime)
    if not files:
        raise FileNotFoundError(f"No artifact matching {pattern} in {ARTIFACT_DIR}")
    return files[-1]


@asynccontextmanager
async def lifespan(app: FastAPI):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_df = pd.read_parquet(TRAIN_PATH)
    feature_cols = [c for c in train_df.columns if c != TARGET]
    X_train = train_df[feature_cols].values

    scaler = StandardScaler().fit(X_train)

    xgb_model = xgb.XGBClassifier()
    xgb_model.load_model(str(_latest("xgboost_*.json")))

    nn_path = _latest("fraud_nn_*.pt")
    ckpt = torch.load(nn_path, map_location=device, weights_only=False)
    nn_state = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
    nn_model = FraudNet(input_dim=len(feature_cols)).to(device)
    nn_model.load_state_dict(nn_state)
    nn_model.eval()

    state.update({
        "feature_cols": feature_cols,
        "scaler": scaler,
        "xgb": xgb_model,
        "nn": nn_model,
        "device": device,
    })
    yield
    state.clear()


app = FastAPI(title="Fraud Detection API", version="1.0.0", lifespan=lifespan)


class TransactionFeatures(BaseModel):
    Time: float = Field(..., description="Seconds since first transaction")
    Amount: float = Field(..., ge=0, description="Transaction amount")
    V1: float; V2: float; V3: float; V4: float; V5: float; V6: float; V7: float
    V8: float; V9: float; V10: float; V11: float; V12: float; V13: float; V14: float
    V15: float; V16: float; V17: float; V18: float; V19: float; V20: float; V21: float
    V22: float; V23: float; V24: float; V25: float; V26: float; V27: float; V28: float


class PredictionResponse(BaseModel):
    fraud_probability: float
    prediction: int
    xgb_probability: float
    nn_probability: float
    threshold: float


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok" if state else "loading",
        "models_loaded": bool(state),
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(features: TransactionFeatures) -> PredictionResponse:
    if not state:
        raise HTTPException(status_code=503, detail="Models not loaded")

    feature_cols = state["feature_cols"]
    payload = features.model_dump()
    try:
        row = np.array([[payload[c] for c in feature_cols]], dtype=np.float64)
    except KeyError as e:
        raise HTTPException(status_code=422, detail=f"Missing feature: {e}")

    row_scaled = state["scaler"].transform(row).astype(np.float32)

    xgb_p = float(state["xgb"].predict_proba(row)[0, 1])

    with torch.no_grad():
        xb = torch.tensor(row_scaled, dtype=torch.float32, device=state["device"])
        nn_p = float(torch.sigmoid(state["nn"](xb)).cpu().numpy().ravel()[0])

    ens = XGB_WEIGHT * xgb_p + NN_WEIGHT * nn_p
    return PredictionResponse(
        fraud_probability=ens,
        prediction=int(ens >= THRESHOLD),
        xgb_probability=xgb_p,
        nn_probability=nn_p,
        threshold=THRESHOLD,
    )
