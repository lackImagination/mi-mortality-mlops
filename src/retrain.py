import argparse
import json
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from src.config import ROOT, load_params
from src.features import MODEL_FEATURES
from src.monitoring import retraining_decision
from src.online import calculate_online_metrics, labeled_predictions


def read_json(path: Path, default: dict) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default


def build_retraining_set(destination: Path) -> int:
    labeled = labeled_predictions(
        ROOT / "logs/predictions.jsonl",
        ROOT / "logs/feedback.jsonl",
    )
    if not labeled:
        raise RuntimeError("No labeled predictions are available for retraining")
    base = pd.read_csv(ROOT / "data/processed/train.csv")
    rows = []
    for item in labeled:
        row = {feature: item.get("features", {}).get(feature) for feature in MODEL_FEATURES}
        row["target"] = item["actual_target"]
        rows.append(row)
    additions = pd.DataFrame(rows, columns=base.columns)
    combined = pd.concat([base, additions], ignore_index=True)
    destination.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(destination, index=False)
    return len(additions)


def promotion_gate(candidate: dict, current: dict, config: dict) -> tuple[bool, list[str]]:
    checks = {
        "pr_auc_not_worse": candidate["pr_auc"] >= current["pr_auc"] + config["promotion_min_pr_auc_delta"],
        "roc_auc_within_tolerance": candidate["roc_auc"] >= current["roc_auc"] - config["promotion_max_roc_auc_drop"],
        "recall_within_tolerance": candidate["recall"] >= current["recall"] - config["promotion_max_recall_drop"],
    }
    return all(checks.values()), [name for name, passed in checks.items() if not passed]


def main() -> None:
    parser = argparse.ArgumentParser(description="Check retraining triggers and safely promote a candidate")
    parser.add_argument("--execute", action="store_true", help="Train a candidate when the policy triggers")
    parser.add_argument("--force", action="store_true", help="Retrain without a trigger; promotion gate still applies")
    args = parser.parse_args()
    params = load_params()
    monitoring_params = params["monitoring"]
    baseline = read_json(ROOT / "metrics/final_metrics.json", {})
    drift = read_json(ROOT / "metrics/drift_report.json", {})
    online = calculate_online_metrics(
        ROOT / "logs/predictions.jsonl",
        ROOT / "logs/feedback.jsonl",
        baseline.get("threshold", 0.5),
    )
    if not baseline:
        raise RuntimeError("Run 'dvc repro' first: baseline metrics are missing")
    decision = retraining_decision(drift, online, baseline["metrics"], monitoring_params)
    print(json.dumps(decision, ensure_ascii=False, indent=2))
    if not args.execute:
        return
    if not decision["retrain_recommended"] and not args.force:
        print("Retraining is not recommended; no files changed")
        return

    additions = build_retraining_set(ROOT / "data/processed/retrain_train.csv")
    candidate_dir = ROOT / "models/candidate"
    candidate_metrics = candidate_dir / "metrics"
    subprocess.run([
        sys.executable, "-m", "src.train",
        "--train-path", str(ROOT / "data/processed/retrain_train.csv"),
        "--output-dir", str(candidate_dir),
        "--metrics-dir", str(candidate_metrics),
        "--run-name", "feedback-retraining-candidate",
    ], cwd=ROOT, check=True)

    candidate = read_json(candidate_metrics / "final_metrics.json", {})
    approved, failed_checks = promotion_gate(
        candidate["metrics"], baseline["metrics"], params["quality_gate"]
    )
    promoted = False
    backup_path = None
    if approved:
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        backup_dir = ROOT / "models/rollback" / timestamp
        backup_dir.mkdir(parents=True, exist_ok=False)
        shutil.copy2(ROOT / "models/model.joblib", backup_dir / "model.joblib")
        shutil.copy2(ROOT / "models/metadata.json", backup_dir / "metadata.json")
        shutil.copy2(ROOT / "metrics/final_metrics.json", backup_dir / "final_metrics.json")
        shutil.copy2(candidate_dir / "model.joblib", ROOT / "models/model.joblib")
        shutil.copy2(candidate_dir / "metadata.json", ROOT / "models/metadata.json")
        shutil.copy2(candidate_metrics / "final_metrics.json", ROOT / "metrics/final_metrics.json")
        promoted = True
        backup_path = str(backup_dir)

    report = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "trigger": decision,
        "feedback_rows_added": additions,
        "candidate_metrics": candidate.get("metrics"),
        "promotion_approved": approved,
        "promoted": promoted,
        "failed_checks": failed_checks,
        "backup_path": backup_path,
    }
    (ROOT / "metrics/retraining_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
