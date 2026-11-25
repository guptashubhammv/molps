# G068 · MP164 — Housing Society Water Demand (Jaipur)

| | |
|---|---|
| Group | **G068** |
| Problem | **MP164** — Housing Society Water Demand (Jaipur) |
| Course | SCSE3040 MLOps mini project, Batch 17 |
| Faculty | Dhananjay Kumar |

## Members

| Enrolment no. | Name |
|---|---|
| S24CSEU1272 | Alankrit Jain |
| S24CSEU1275 | Tejeshv Dixit |
| S24CSEU1265 | Shubham Gupta |
| S24CSEU1274 | Aditya Gorsi |

## Problem

The Jaipur Residents' Welfare Association buys extra water by tanker when its tanks run low. We predict
`litres_per_day`, the society's daily water use, so tankers can be ordered a day early. It is a regression
problem scored by MAE in litres.

## Repository layout

```
params.yaml                  all settings, read with yaml.safe_load
src/mp164/config.py          params loader and data SHA-256
src/mp164/data_checks.py     detection of the seven data problems
src/mp164/findings.py        writes results into reports/findings.yaml
src/mp164/cleaning.py        cleaning of train.csv and feature normalisation
src/mp164/features.py        sklearn preprocessing and model pipelines
src/mp164/train.py           v1 candidate training with MLflow tracking
src/mp164/registry.py        model registration and the champion alias
src/mp164/monitoring.py      PSI drift and MAE per tower
src/mp164/retrain.py         v2 retraining and the promotion rule
src/mp164/predict.py         holdout predictions from the champion
app/                         FastAPI service with JSON logging
tests/                       pytest suite (no CSVs needed)
k8s/                         Kubernetes Deployment and Service
data/raw/*.dvc               DVC pointers to the raw data
mlflow.db                    MLflow tracking and registry database
models/model.joblib          champion model served by the API
reports/findings.yaml        filled findings form
predictions/                 holdout predictions
```

## Setup

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install dvc
dvc pull
export PYTHONPATH=src
```

## Reproduce every stage

```bash
python -m mp164.data_checks
python -m mp164.train
python -m mp164.registry
python -m mp164.monitoring
python -m mp164.retrain
python -m mp164.predict
pytest
```

## Data problems found in `train.csv`

| Problem | Present | Details |
|---|---|---|
| leaking_column | no | holdout has every feature column, only the target is missing |
| unit_mixup | yes | `supply_hours` for `Tower C` recorded in minutes, factor 60 |
| sentinel_value | yes | `flats_occupied` = -1 in 39 rows |
| duplicate_rows | no | 0 extra copies |
| stuck_sensor | yes | `tank_level_morning_pct` stuck at 76 from 2026-04-26 to 2026-05-12 |
| target_typos | no | no gap of 10x in the target |
| spelling_variants | yes | `supply_source`, 3 true levels (borewell, municipal, tanker) |

Cleaning normalises spellings, turns the sentinel and the stuck readings into missing values (imputed with the
training median inside the pipeline), and divides Tower C `supply_hours` by 60.

## Models

Four v1 candidates were tracked in the `mp164-water-demand` MLflow experiment, each logging `data_sha256` and
`mae_val`. Ridge regression was best (validation MAE about 1544 litres) and is registered as version 1 of
`mp164-water-demand-model`.

## Monitoring and retraining

| Metric | Value |
|---|---|
| Most drifted feature (PSI) | `temp_c` (5.26) |
| Worst served tower (v1 MAE on later.csv) | `Tower B` (14840) |
| v1 MAE on last 30% of later.csv | 6200.9 |
| v2 MAE on last 30% of later.csv | 4356.5 |
| Improvement | 29.7% (rule: at least 12%) |
| Decision | **promote**, v2 is `@champion` |

## Service

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
curl localhost:8000/health
curl -X POST localhost:8000/predict -H 'Content-Type: application/json' -d '{"flats_occupied": 180, "temp_c": 35, "garden_area_m2": 900, "tank_level_morning_pct": 60, "leak_complaints": 5, "supply_hours": 6.5, "supply_source": "municipal", "tower": "Tower A"}'
```

`temp_c` above 70 and `supply_hours` below 0 are rejected with status 422 by the pydantic schema. Every
prediction is logged as one JSON line on stdout.

## Docker and Kubernetes

```bash
docker build -t mp164-api:1.0 .
docker run -p 8000:8000 mp164-api:1.0
kubectl apply -f k8s/
```

The Deployment `mp164-api` runs 4 replicas on port 8000 with readiness and liveness probes on `/health`. The
Service `mp164-svc` forwards port 80 to 8000.
