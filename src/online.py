import json
from pathlib import Path

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    records = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return records


def labeled_predictions(predictions_path: Path, feedback_path: Path) -> list[dict]:
    predictions = {
        record["request_id"]: record
        for record in read_jsonl(predictions_path)
        if "request_id" in record and "probability" in record
    }
    labeled = []
    for feedback in read_jsonl(feedback_path):
        request_id = feedback.get("request_id")
        if request_id in predictions and feedback.get("actual_target") in (0, 1):
            labeled.append({**predictions[request_id], "actual_target": feedback["actual_target"]})
    return labeled


def calculate_online_metrics(
    predictions_path: Path,
    feedback_path: Path,
    threshold: float,
) -> dict:
    labeled = labeled_predictions(predictions_path, feedback_path)
    result = {"feedback_count": len(labeled)}
    if not labeled:
        return result
    actual = np.array([row["actual_target"] for row in labeled], dtype=int)
    probability = np.array([row["probability"] for row in labeled], dtype=float)
    prediction = (probability >= threshold).astype(int)
    result.update({
        "f1": float(f1_score(actual, prediction, zero_division=0)),
        "recall": float(recall_score(actual, prediction, zero_division=0)),
        "precision": float(precision_score(actual, prediction, zero_division=0)),
        "positive_share": float(actual.mean()),
    })
    if len(np.unique(actual)) == 2:
        result.update({
            "pr_auc": float(average_precision_score(actual, probability)),
            "roc_auc": float(roc_auc_score(actual, probability)),
        })
    return result
