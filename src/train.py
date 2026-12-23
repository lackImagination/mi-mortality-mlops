import argparse
import hashlib
import json
import os
import platform
from datetime import datetime, timezone
from pathlib import Path

import joblib
import mlflow
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate

from src.config import ROOT, load_params
from src.features import MODEL_FEATURES
from src.model import SCORING, build_pipeline

METRIC_FUNCTIONS = {
    "pr_auc": lambda y, p, h: average_precision_score(y, p),
    "roc_auc": lambda y, p, h: roc_auc_score(y, p),
    "f1": lambda y, p, h: f1_score(y, h),
    "recall": lambda y, p, h: recall_score(y, h),
    "precision": lambda y, p, h: precision_score(y, h, zero_division=0),
    "balanced_accuracy": lambda y, p, h: balanced_accuracy_score(y, h),
    "accuracy": lambda y, p, h: accuracy_score(y, h),
    "brier_score": lambda y, p, h: brier_score_loss(y, p),
}


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_split(path: Path) -> tuple[pd.DataFrame, np.ndarray]:
    frame = pd.read_csv(path)
    return frame[MODEL_FEATURES], frame["target"].to_numpy(dtype=int)


def evaluate_test(
    y_test: np.ndarray,
    probability: np.ndarray,
    prediction: np.ndarray,
    seed: int,
    bootstrap_iterations: int,
) -> tuple[dict, dict]:
    metrics = {
        name: float(function(y_test, probability, prediction))
        for name, function in METRIC_FUNCTIONS.items()
    }
    rng = np.random.default_rng(seed)
    bootstrap = {name: [] for name in METRIC_FUNCTIONS}
    for _ in range(bootstrap_iterations):
        indices = rng.integers(0, len(y_test), len(y_test))
        if len(np.unique(y_test[indices])) < 2:
            continue
        for name, function in METRIC_FUNCTIONS.items():
            bootstrap[name].append(function(y_test[indices], probability[indices], prediction[indices]))
    intervals = {
        name: [float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))]
        for name, values in bootstrap.items()
    }
    return metrics, intervals


def train(args: argparse.Namespace) -> dict:
    params = load_params(args.params)
    seed = params["seed"]
    train_path = Path(args.train_path)
    test_path = Path(args.test_path)
    output_dir = Path(args.output_dir)
    metrics_dir = Path(args.metrics_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    X_train, y_train = load_split(train_path)
    X_test, y_test = load_split(test_path)
    model, dropped = build_pipeline(
        X_train,
        params["model"],
        seed=seed,
        sparse_threshold=params["model"]["sparse_threshold"],
    )
    cv = StratifiedKFold(n_splits=params["split"]["cv_folds"], shuffle=True, random_state=seed)
    scores = cross_validate(
        model,
        X_train,
        y_train,
        cv=cv,
        scoring=SCORING,
        n_jobs=params["training"]["n_jobs"],
    )
    cv_metrics = {}
    for name in SCORING:
        values = scores[f"test_{name}"]
        cv_metrics[name] = {
            "mean": float(values.mean()),
            "std": float(values.std()),
            "standard_error": float(values.std(ddof=1) / np.sqrt(len(values))),
            "folds": values.tolist(),
        }

    threshold = float(params["threshold"]["value"])
    model.fit(X_train, y_train)
    probability = model.predict_proba(X_test)[:, 1]
    prediction = (probability >= threshold).astype(int)
    test_metrics, intervals = evaluate_test(
        y_test,
        probability,
        prediction,
        seed,
        params["training"]["bootstrap_iterations"],
    )
    matrix = confusion_matrix(y_test, prediction)

    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", params["mlflow"]["tracking_uri"])
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(params["mlflow"]["experiment"])
    run_name = args.run_name or "final-hist-gradient-boosting"

    with mlflow.start_run(run_name=run_name) as run:
        run_id = run.info.run_id
        version = f"mi-hgb-{run_id[:8]}"
        mlflow.set_tags({
            "task": "myocardial_infarction_mortality",
            "source": "MLOps_1.ipynb",
            "model_family": "HistGradientBoostingClassifier",
            "data_sha256": params["data"]["sha256"],
        })
        mlflow.log_params({
            "seed": seed,
            "test_size": params["split"]["test_size"],
            "cv_folds": params["split"]["cv_folds"],
            "decision_threshold": threshold,
            "threshold_strategy": params["threshold"]["strategy"],
            "train_rows": len(X_train),
            "test_rows": len(X_test),
            "dropped_sparse": ",".join(dropped),
            **{f"model_{key}": value for key, value in params["model"].items()},
        })
        mlflow.log_metrics({f"cv_{name}_mean": values["mean"] for name, values in cv_metrics.items()})
        mlflow.log_metrics({f"cv_{name}_std": values["std"] for name, values in cv_metrics.items()})
        mlflow.log_metrics({f"test_{name}": value for name, value in test_metrics.items()})

        final_report = {
            "model_version": version,
            "mlflow_run_id": run_id,
            "threshold": threshold,
            "test_rows": len(X_test),
            "metrics": test_metrics,
            "ci95": intervals,
            "confusion_matrix": matrix.tolist(),
            "true_positives": int(matrix[1, 1]),
            "false_negatives": int(matrix[1, 0]),
            "false_positives": int(matrix[0, 1]),
            "true_negatives": int(matrix[0, 0]),
            "quality_gate": {
                "min_pr_auc": params["quality_gate"]["min_pr_auc"],
                "min_roc_auc": params["quality_gate"]["min_roc_auc"],
                "passed": bool(
                    test_metrics["pr_auc"] >= params["quality_gate"]["min_pr_auc"]
                    and test_metrics["roc_auc"] >= params["quality_gate"]["min_roc_auc"]
                ),
            },
        }
        metadata = {
            "model_version": version,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "mlflow_run_id": run_id,
            "mlflow_tracking_uri": tracking_uri,
            "model_name": "HistGradientBoostingClassifier",
            "model_params": params["model"],
            "decision_threshold": threshold,
            "features": MODEL_FEATURES,
            "dropped_sparse": dropped,
            "train_sha256": file_sha256(train_path),
            "test_sha256": file_sha256(test_path),
            "metrics": {"cv": cv_metrics, "test": test_metrics, "test_ci95": intervals},
            "versions": {
                "python": platform.python_version(),
                "numpy": np.__version__,
                "pandas": pd.__version__,
                "scikit-learn": sklearn.__version__,
                "joblib": joblib.__version__,
            },
        }
        joblib.dump(model, output_dir / "model.joblib")
        (output_dir / "metadata.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        (metrics_dir / "final_metrics.json").write_text(
            json.dumps(final_report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        (metrics_dir / "cv_metrics.json").write_text(
            json.dumps(cv_metrics, ensure_ascii=False, indent=2), encoding="utf-8"
        )

        mlflow.log_artifact(str(output_dir / "metadata.json"), artifact_path="metadata")
        mlflow.log_artifact(str(output_dir / "model.joblib"), artifact_path="joblib")
        mlflow.log_artifact(str(metrics_dir / "final_metrics.json"), artifact_path="metrics")
        mlflow.log_artifact(str(metrics_dir / "cv_metrics.json"), artifact_path="metrics")
        try:
            mlflow.sklearn.log_model(
                sk_model=model,
                name="model",
                input_example=X_train.iloc[:3],
                registered_model_name=os.getenv("MLFLOW_REGISTERED_MODEL_NAME") or None,
            )
        except Exception as error:
            mlflow.set_tag("native_model_logging_error", str(error)[:250])
            print(f"Native MLflow model logging failed; joblib artifact is available: {error}")

        if not final_report["quality_gate"]["passed"]:
            mlflow.set_tag("quality_gate", "failed")
            raise RuntimeError("The final model did not pass the configured quality gate")
        mlflow.set_tag("quality_gate", "passed")

    print(json.dumps(final_report, ensure_ascii=False, indent=2))
    return final_report


def main() -> None:
    parser = argparse.ArgumentParser(description="Train, evaluate and log the final model")
    parser.add_argument("--params", default=str(ROOT / "params.yaml"))
    parser.add_argument("--train-path", default=str(ROOT / "data/processed/train.csv"))
    parser.add_argument("--test-path", default=str(ROOT / "data/processed/test.csv"))
    parser.add_argument("--output-dir", default=str(ROOT / "models"))
    parser.add_argument("--metrics-dir", default=str(ROOT / "metrics"))
    parser.add_argument("--run-name")
    train(parser.parse_args())


if __name__ == "__main__":
    main()
