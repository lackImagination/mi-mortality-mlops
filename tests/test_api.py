import json

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from src import api
from src.features import MODEL_FEATURES


def clean(value):
    if pd.isna(value):
        return None
    return value.item() if isinstance(value, np.generic) else value


def client_with_tmp_logs(tmp_path):
    api.PREDICTIONS_PATH = tmp_path / "predictions.jsonl"
    api.FEEDBACK_PATH = tmp_path / "feedback.jsonl"
    api.DRIFT_REPORT_PATH = tmp_path / "drift.json"
    api.ONLINE_REPORT_PATH = tmp_path / "online.json"
    return TestClient(api.app)


def test_health_predict_feedback_and_metrics(tmp_path):
    with client_with_tmp_logs(tmp_path) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["status"] == "ok"

        row = pd.read_csv("data/processed/test.csv").iloc[0]
        payload = {"features": {name: clean(row[name]) for name in MODEL_FEATURES}}
        response = client.post("/predict", json=payload)
        assert response.status_code == 200, response.text
        body = response.json()
        assert 0 <= body["probability"] <= 1
        assert body["prediction"] in (0, 1)

        feedback = client.post("/feedback", json={
            "request_id": body["request_id"], "actual_target": int(row["target"])
        })
        assert feedback.status_code == 201
        assert client.get("/metrics").status_code == 200
        monitoring = client.get("/monitoring")
        assert monitoring.status_code == 200
        assert monitoring.json()["online"]["feedback_count"] == 1

    logged = json.loads(api.PREDICTIONS_PATH.read_text(encoding="utf-8").splitlines()[0])
    assert set(logged["features"]) == set(MODEL_FEATURES)


def test_unknown_feature_is_rejected(tmp_path):
    with client_with_tmp_logs(tmp_path) as client:
        response = client.post("/predict", json={"features": {"not_a_feature": 1}})
        assert response.status_code == 422
