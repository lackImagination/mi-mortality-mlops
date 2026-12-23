import argparse
import os
from pathlib import Path

import mlflow
import pandas as pd
from imblearn.pipeline import Pipeline
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_selection import VarianceThreshold
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate

from src.config import ROOT, load_params
from src.model import SCORING, build_pipeline, dropped_sparse_features, make_preprocessor
from src.train import load_split


def comparison_pipelines(X_train: pd.DataFrame, params: dict) -> dict:
    seed = params["seed"]
    dropped = dropped_sparse_features(X_train, params["model"]["sparse_threshold"])

    def wrap(classifier):
        return Pipeline([
            ("prep", make_preprocessor(dropped)),
            ("var", VarianceThreshold().set_output(transform="pandas")),
            ("sampler", "passthrough"),
            ("clf", classifier),
        ])

    final_hgb, _ = build_pipeline(
        X_train, params["model"], seed, params["model"]["sparse_threshold"]
    )
    return {
        "logistic_regression": wrap(LogisticRegression(max_iter=3000, random_state=seed)),
        "random_forest": wrap(RandomForestClassifier(
            n_estimators=300,
            max_depth=8,
            min_samples_leaf=5,
            max_features="sqrt",
            class_weight="balanced",
            random_state=seed,
            n_jobs=1,
        )),
        "hist_gradient_boosting": final_hgb,
    }


def run_experiments(args: argparse.Namespace) -> pd.DataFrame:
    params = load_params(args.params)
    X_train, y_train = load_split(Path(args.train_path))
    selected = args.models.split(",")
    pipelines = comparison_pipelines(X_train, params)
    unknown = set(selected) - set(pipelines)
    if unknown:
        raise ValueError(f"Unknown models: {sorted(unknown)}")

    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", params["mlflow"]["tracking_uri"]))
    mlflow.set_experiment(params["mlflow"]["experiment"])
    rows = []
    with mlflow.start_run(run_name=args.run_name) as parent:
        mlflow.set_tag("run_type", "model_comparison")
        for name in selected:
            cv = StratifiedKFold(n_splits=args.cv_folds, shuffle=True, random_state=params["seed"])
            with mlflow.start_run(run_name=name, nested=True):
                scores = cross_validate(
                    pipelines[name], X_train, y_train, cv=cv,
                    scoring=SCORING, n_jobs=params["training"]["n_jobs"],
                )
                row = {"model": name, "cv_folds": args.cv_folds, "parent_run_id": parent.info.run_id}
                mlflow.log_params({"model": name, "cv_folds": args.cv_folds, "seed": params["seed"]})
                for metric in SCORING:
                    values = scores[f"test_{metric}"]
                    row[f"{metric}_mean"] = float(values.mean())
                    row[f"{metric}_std"] = float(values.std())
                    mlflow.log_metrics({
                        f"{metric}_mean": row[f"{metric}_mean"],
                        f"{metric}_std": row[f"{metric}_std"],
                    })
                rows.append(row)
                print(name, {key: round(value, 4) for key, value in row.items() if key.endswith("_mean")})

    result = pd.DataFrame(rows).sort_values("pr_auc_mean", ascending=False)
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(destination, index=False)
    with mlflow.start_run(run_id=parent.info.run_id):
        mlflow.log_artifact(str(destination), artifact_path="comparison")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare candidate models with MLflow logging")
    parser.add_argument("--params", default=str(ROOT / "params.yaml"))
    parser.add_argument("--train-path", default=str(ROOT / "data/processed/train.csv"))
    parser.add_argument("--models", default="logistic_regression,random_forest,hist_gradient_boosting")
    parser.add_argument("--cv-folds", type=int, default=5)
    parser.add_argument("--run-name", default="model-comparison")
    parser.add_argument("--output", default=str(ROOT / "metrics/experiments.csv"))
    run_experiments(parser.parse_args())


if __name__ == "__main__":
    main()
