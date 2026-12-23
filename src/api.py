import asyncio
import json
import os
import threading
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

import joblib
import numpy as np
import pandas as pd
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from prometheus_client import make_asgi_app
from pydantic import BaseModel, ConfigDict, Field

from src.config import ROOT, load_params
from src.drift import calculate_drift, read_prediction_frames
from src.features import MODEL_FEATURES, NUMERIC_FEATURES
from src.monitoring import (
    HTTP_LATENCY,
    HTTP_REQUESTS,
    PREDICTION_PROBABILITY,
    PREDICTIONS,
    retraining_decision,
    update_gauges,
)
from src.online import calculate_online_metrics

MODEL_PATH = Path(os.getenv("MODEL_PATH", ROOT / "models/model.joblib"))
METADATA_PATH = Path(os.getenv("METADATA_PATH", ROOT / "models/metadata.json"))
PREDICTIONS_PATH = Path(os.getenv("PREDICTIONS_LOG", ROOT / "logs/predictions.jsonl"))
FEEDBACK_PATH = Path(os.getenv("FEEDBACK_LOG", ROOT / "logs/feedback.jsonl"))
REFERENCE_PATH = Path(os.getenv("REFERENCE_PATH", ROOT / "data/reference/reference.csv"))
DRIFT_REPORT_PATH = Path(os.getenv("DRIFT_REPORT_PATH", ROOT / "metrics/drift_report.json"))
ONLINE_REPORT_PATH = Path(os.getenv("ONLINE_REPORT_PATH", ROOT / "metrics/online_metrics.json"))
BASELINE_METRICS_PATH = Path(os.getenv("BASELINE_METRICS_PATH", ROOT / "metrics/final_metrics.json"))
MONITORING_INTERVAL = float(os.getenv("MONITORING_INTERVAL_SECONDS", "30"))

MODEL = None
METADATA = {}
LOG_LOCK = threading.Lock()


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    features: dict[str, int | float | str | None]
    request_id: str | None = Field(default=None, min_length=1, max_length=100)


class FeedbackRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    request_id: str = Field(min_length=1, max_length=100)
    actual_target: Literal[0, 1]


def append_jsonl(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with LOG_LOCK, path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")


def json_value(value):
    if value is None or pd.isna(value):
        return None
    if isinstance(value, np.generic):
        return value.item()
    return value


def refresh_monitoring() -> dict:
    params = load_params()["monitoring"]
    reference = pd.read_csv(REFERENCE_PATH)
    current = read_prediction_frames(PREDICTIONS_PATH, params["drift_window"])
    drift = calculate_drift(reference, current, params)
    threshold = float(METADATA.get("decision_threshold", 0.5))
    online = calculate_online_metrics(PREDICTIONS_PATH, FEEDBACK_PATH, threshold)
    baseline_report = json.loads(BASELINE_METRICS_PATH.read_text(encoding="utf-8"))
    decision = retraining_decision(drift, online, baseline_report["metrics"], params)
    drift["retraining"] = decision
    DRIFT_REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    DRIFT_REPORT_PATH.write_text(json.dumps(drift, ensure_ascii=False, indent=2), encoding="utf-8")
    ONLINE_REPORT_PATH.write_text(json.dumps(online, ensure_ascii=False, indent=2), encoding="utf-8")
    update_gauges(drift, online, decision)
    return {"drift": drift, "online": online, "decision": decision}


async def monitoring_loop() -> None:
    while True:
        try:
            await asyncio.to_thread(refresh_monitoring)
        except Exception as error:
            print(f"Monitoring refresh failed: {error}")
        await asyncio.sleep(MONITORING_INTERVAL)


@asynccontextmanager
async def lifespan(app: FastAPI):
    global MODEL, METADATA
    if not MODEL_PATH.exists() or not METADATA_PATH.exists():
        raise RuntimeError("Model artifacts are missing. Run 'dvc repro' before starting the API")
    MODEL = joblib.load(MODEL_PATH)
    METADATA = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    await asyncio.to_thread(refresh_monitoring)
    task = asyncio.create_task(monitoring_loop())
    yield
    task.cancel()
    try:
        await task
    except asyncio.CancelledError:
        pass


app = FastAPI(
    title="MI Mortality Prediction API",
    version="1.0.0",
    description="Educational MLOps service; not intended for clinical use",
    lifespan=lifespan,
)
app.mount("/metrics", make_asgi_app())


@app.middleware("http")
async def measure_requests(request, call_next):
    started = time.perf_counter()
    status = "500"
    try:
        response = await call_next(request)
        status = str(response.status_code)
        return response
    finally:
        endpoint = request.url.path
        HTTP_REQUESTS.labels(method=request.method, endpoint=endpoint, status=status).inc()
        HTTP_LATENCY.labels(method=request.method, endpoint=endpoint).observe(time.perf_counter() - started)


@app.get("/")
def root() -> dict:
    return {"service": "mi-mortality-api", "docs": "/docs", "health": "/health"}


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok" if MODEL is not None else "unavailable",
        "model_version": METADATA.get("model_version"),
        "model_name": METADATA.get("model_name"),
    }


@app.post("/predict")
def predict(request: PredictRequest) -> dict:
    if MODEL is None:
        raise HTTPException(status_code=503, detail="Model is not loaded")
    unknown = sorted(set(request.features) - set(MODEL_FEATURES))
    if unknown:
        raise HTTPException(status_code=422, detail=f"Unknown features: {unknown}")

    started = time.perf_counter()
    row = {feature: np.nan for feature in MODEL_FEATURES}
    row.update(request.features)
    for feature in NUMERIC_FEATURES:
        if row[feature] is not None:
            try:
                row[feature] = float(row[feature])
            except (TypeError, ValueError) as error:
                raise HTTPException(status_code=422, detail=f"Feature {feature} must be numeric") from error
    frame = pd.DataFrame([row], columns=MODEL_FEATURES)
    try:
        probability = float(MODEL.predict_proba(frame)[0, 1])
    except Exception as error:
        raise HTTPException(status_code=422, detail=f"Prediction failed: {error}") from error

    threshold = float(METADATA["decision_threshold"])
    request_id = request.request_id or str(uuid.uuid4())
    prediction = int(probability >= threshold)
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "request_id": request_id,
        "model_version": METADATA["model_version"],
        "features": {key: json_value(value) for key, value in row.items()},
        "probability": probability,
        "prediction": prediction,
        "threshold": threshold,
        "latency_seconds": time.perf_counter() - started,
    }
    append_jsonl(PREDICTIONS_PATH, record)
    PREDICTIONS.inc()
    PREDICTION_PROBABILITY.observe(probability)
    return {
        "request_id": request_id,
        "prediction": prediction,
        "probability": probability,
        "threshold": threshold,
        "model_version": METADATA["model_version"],
    }


@app.post("/feedback", status_code=201)
def feedback(request: FeedbackRequest) -> dict:
    known_ids = set()
    if PREDICTIONS_PATH.exists():
        with PREDICTIONS_PATH.open(encoding="utf-8") as handle:
            for line in handle:
                try:
                    known_ids.add(json.loads(line)["request_id"])
                except (json.JSONDecodeError, KeyError):
                    continue
    if request.request_id not in known_ids:
        raise HTTPException(status_code=404, detail="request_id not found in prediction logs")
    append_jsonl(FEEDBACK_PATH, {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "request_id": request.request_id,
        "actual_target": request.actual_target,
    })
    return {"status": "accepted", "request_id": request.request_id}


@app.get("/monitoring")
def monitoring() -> dict:
    try:
        return refresh_monitoring()
    except Exception as error:
        return JSONResponse(status_code=503, content={"detail": str(error)})


if __name__ == "__main__":
    uvicorn.run("src.api:app", host="0.0.0.0", port=8000, reload=False)
