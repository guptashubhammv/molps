import time
from contextlib import asynccontextmanager

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
 
from app.logging_config import get_logger
from app.schemas import PredictRequest, PredictResponse
from mp164.cleaning import clean_features
from mp164.config import load_params, resolve
from mp164.features import feature_columns

PARAMS = load_params()
LEVELS = PARAMS["cleaning"]["spelling"]["levels"]
logger = get_logger()


def load_model():
    path = resolve(PARAMS["paths"]["model"])
    return joblib.load(path) if path.exists() else None


@asynccontextmanager
async def lifespan(app):
    if getattr(app.state, "model", None) is None:
        app.state.model = load_model()
    logger.info("model loaded", extra={"extra_fields": {"model_loaded": app.state.model is not None}})
    yield


app = FastAPI(title="MP164 Water Demand API", version="1.0", lifespan=lifespan)
app.state.model = None


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": app.state.model is not None}


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest):
    if app.state.model is None:
        app.state.model = load_model()
    if app.state.model is None:
        raise HTTPException(status_code=503, detail="model not loaded")
    start = time.perf_counter()
    frame = clean_features(pd.DataFrame([request.model_dump()]), PARAMS, LEVELS)
    prediction = float(app.state.model.predict(frame[feature_columns(PARAMS)])[0])
    logger.info(
        "prediction",
        extra={
            "extra_fields": {
                "features": request.model_dump(),
                "prediction": round(prediction, 2),
                "latency_ms": round((time.perf_counter() - start) * 1000, 2),
            }
        },
    )
    return PredictResponse(prediction=prediction, model_version="champion")
