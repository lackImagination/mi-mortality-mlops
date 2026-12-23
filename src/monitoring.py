from prometheus_client import Counter, Gauge, Histogram

HTTP_REQUESTS = Counter(
    "mi_http_requests_total",
    "HTTP requests handled by the model service",
    ["method", "endpoint", "status"],
)
HTTP_LATENCY = Histogram(
    "mi_http_request_duration_seconds",
    "HTTP request latency in seconds",
    ["method", "endpoint"],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10),
)
PREDICTIONS = Counter("mi_predictions_total", "Successful model predictions")
PREDICTION_PROBABILITY = Histogram(
    "mi_prediction_probability",
    "Predicted probability of the positive class",
    buckets=(0.01, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99),
)
DRIFT_PSI = Gauge("mi_drift_psi", "Population Stability Index by feature", ["feature"])
DRIFT_SHARE = Gauge("mi_drift_feature_share", "Share of features with PSI >= drift threshold")
DRIFT_DETECTED = Gauge("mi_drift_detected", "Whether significant feature drift is present")
DRIFT_CURRENT_ROWS = Gauge("mi_drift_current_rows", "Prediction rows in the current drift window")
FEEDBACK_COUNT = Gauge("mi_feedback_count", "Number of predictions with observed outcomes")
ONLINE_QUALITY = Gauge("mi_online_quality", "Quality calculated on labeled predictions", ["metric"])
RETRAIN_RECOMMENDED = Gauge("mi_retrain_recommended", "1 when the retraining policy is triggered")


def retraining_decision(drift: dict, online: dict, baseline: dict, config: dict) -> dict:
    feedback_count = online.get("feedback_count", 0)
    enough_feedback = feedback_count >= config["min_feedback"]
    significant_drift = (
        drift.get("status") == "ready"
        and drift.get("drift_share", 0) >= config["drift_share_trigger"]
    )
    pr_drop = None
    recall_drop = None
    if enough_feedback and online.get("pr_auc") is not None:
        pr_drop = baseline["pr_auc"] - online["pr_auc"]
        recall_drop = baseline["recall"] - online["recall"]

    quality_trigger = bool(
        pr_drop is not None
        and (
            pr_drop >= config["pr_auc_drop_trigger"]
            or recall_drop >= config["recall_drop_trigger"]
        )
    )
    drift_quality_trigger = bool(
        significant_drift and pr_drop is not None and pr_drop >= config["drift_pr_auc_drop_trigger"]
    )
    reasons = []
    if significant_drift:
        reasons.append("significant_feature_drift")
    if not enough_feedback:
        reasons.append("insufficient_feedback")
    if quality_trigger:
        reasons.append("quality_drop")
    if drift_quality_trigger:
        reasons.append("drift_with_quality_drop")
    return {
        "retrain_recommended": quality_trigger or drift_quality_trigger,
        "review_recommended": significant_drift,
        "enough_feedback": enough_feedback,
        "significant_drift": significant_drift,
        "pr_auc_drop": pr_drop,
        "recall_drop": recall_drop,
        "reasons": reasons,
    }


def update_gauges(drift: dict, online: dict, decision: dict) -> None:
    DRIFT_PSI.clear()
    for feature, values in drift.get("features", {}).items():
        if values.get("psi") is not None:
            DRIFT_PSI.labels(feature=feature).set(values["psi"])
    DRIFT_SHARE.set(drift.get("drift_share", 0))
    DRIFT_DETECTED.set(int(drift.get("drift_detected", False)))
    DRIFT_CURRENT_ROWS.set(drift.get("current_rows", 0))
    FEEDBACK_COUNT.set(online.get("feedback_count", 0))
    for name in ["pr_auc", "roc_auc", "f1", "recall", "precision", "positive_share"]:
        if online.get(name) is not None:
            ONLINE_QUALITY.labels(metric=name).set(online[name])
    RETRAIN_RECOMMENDED.set(int(decision["retrain_recommended"]))
