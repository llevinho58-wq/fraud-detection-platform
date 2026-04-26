# Real-Time Fraud Detection ML Platform

Production-grade fraud detection platform combining streaming ingestion, a feature store, an ensemble ML model, low-latency serving, and drift monitoring.

## Stack

| Layer | Technology |
|-------|------------|
| Streaming | Apache Kafka |
| Feature Store | Feast |
| Experiment Tracking | MLflow |
| Models | XGBoost + Neural Network ensemble |
| Serving | FastAPI |
| Monitoring | Evidently AI |
| Orchestration | Docker / Docker Compose |

## Project Layout

```
fraud-detection-platform/
├── src/
│   ├── ingestion/        # Kafka producers/consumers
│   ├── features/         # Feature engineering + Feast definitions
│   ├── models/           # XGBoost, NN, ensemble training code
│   ├── serving/          # FastAPI inference service
│   ├── monitoring/       # Evidently drift / quality reports
│   └── common/           # Shared utils, schemas, config loaders
├── feast/feature_repo/   # Feast feature repository
├── mlflow/               # MLflow tracking server data
├── configs/              # Per-environment config (dev/staging/prod)
├── data/                 # Raw, processed, feature, external datasets
├── docker/               # Per-service Dockerfiles
├── notebooks/            # Exploration notebooks
├── scripts/              # CLI utilities (train, backfill, deploy)
├── tests/                # unit / integration / e2e
├── docs/
├── docker-compose.yml
├── requirements.txt
└── README.md
```

## Quick Start

```bash
# 1. Install Python dependencies
pip install -r requirements.txt

# 2. Bring up the platform (Kafka, MLflow, Feast, API, monitoring)
docker compose up -d

# 3. Train an initial model
python scripts/train.py --config configs/dev/train.yaml

# 4. Hit the inference API
curl -X POST http://localhost:8000/predict -d @sample_transaction.json
```

## Phases

- [x] Phase 1 — Project structure
- [ ] Phase 2 — Data ingestion (Kafka)
- [ ] Phase 3 — Feature engineering + Feast
- [ ] Phase 4 — Model training (XGBoost + NN ensemble) with MLflow
- [ ] Phase 5 — FastAPI inference service
- [ ] Phase 6 — Evidently monitoring + drift alerts
- [ ] Phase 7 — CI/CD + production hardening
