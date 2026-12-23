import numpy as np
import pandas as pd

from src.config import load_params
from src.drift import calculate_drift, numeric_psi
from src.monitoring import retraining_decision


def test_numeric_psi_detects_shift():
    rng = np.random.default_rng(42)
    reference = pd.Series(rng.normal(50, 10, 1000))
    stable = pd.Series(rng.normal(50, 10, 500))
    shifted = pd.Series(rng.normal(75, 10, 500))
    assert numeric_psi(reference, stable) < 0.1
    assert numeric_psi(reference, shifted) > 0.2


def test_drift_waits_for_minimum_sample():
    params = load_params()["monitoring"]
    reference = pd.read_csv("data/reference/reference.csv")
    current = reference.iloc[: params["drift_min_rows"] - 1]
    report = calculate_drift(reference, current, params)
    assert report["status"] == "insufficient_data"
    assert report["features"] == {}


def test_retraining_requires_labels_and_quality_drop():
    config = load_params()["monitoring"]
    baseline = {"pr_auc": 0.667, "recall": 0.667}
    drift = {"status": "ready", "drift_share": 0.5}
    no_labels = retraining_decision(drift, {"feedback_count": 20}, baseline, config)
    assert no_labels["review_recommended"]
    assert not no_labels["retrain_recommended"]

    dropped = retraining_decision(
        drift,
        {"feedback_count": 100, "pr_auc": 0.60, "recall": 0.60},
        baseline,
        config,
    )
    assert dropped["retrain_recommended"]
