import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import ROOT, load_params
from src.features import MODEL_FEATURES, TEXT_FEATURES

MISSING = "__MISSING__"


def read_prediction_frames(path: Path, window: int) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=MODEL_FEATURES)
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            try:
                record = json.loads(line)
                if "features" in record:
                    rows.append(record["features"])
            except (json.JSONDecodeError, TypeError):
                continue
    if not rows:
        return pd.DataFrame(columns=MODEL_FEATURES)
    frame = pd.DataFrame(rows[-window:])
    return frame.reindex(columns=MODEL_FEATURES)


def _proportions(counts: np.ndarray) -> np.ndarray:
    proportions = counts.astype(float) / max(counts.sum(), 1)
    return np.clip(proportions, 1e-6, None)


def numeric_psi(reference: pd.Series, current: pd.Series, bins: int = 10) -> float:
    ref = pd.to_numeric(reference, errors="coerce")
    cur = pd.to_numeric(current, errors="coerce")
    ref_values = ref.dropna().to_numpy(dtype=float)
    cur_values = cur.dropna().to_numpy(dtype=float)
    if len(ref_values) == 0 or len(cur_values) == 0:
        return 0.0
    edges = np.unique(np.nanquantile(ref_values, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return categorical_psi(reference, current)
    edges[0], edges[-1] = -np.inf, np.inf
    ref_counts = np.histogram(ref_values, bins=edges)[0]
    cur_counts = np.histogram(cur_values, bins=edges)[0]
    ref_counts = np.append(ref_counts, int(ref.isna().sum()))
    cur_counts = np.append(cur_counts, int(cur.isna().sum()))
    expected, actual = _proportions(ref_counts), _proportions(cur_counts)
    return float(np.sum((actual - expected) * np.log(actual / expected)))


def categorical_psi(reference: pd.Series, current: pd.Series) -> float:
    ref = reference.astype(object).where(reference.notna(), MISSING).astype(str)
    cur = current.astype(object).where(current.notna(), MISSING).astype(str)
    categories = sorted(set(ref) | set(cur))
    ref_counts = np.array([(ref == category).sum() for category in categories])
    cur_counts = np.array([(cur == category).sum() for category in categories])
    expected, actual = _proportions(ref_counts), _proportions(cur_counts)
    return float(np.sum((actual - expected) * np.log(actual / expected)))


def calculate_drift(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    monitoring_params: dict,
) -> dict:
    min_rows = monitoring_params["drift_min_rows"]
    warning = monitoring_params["psi_warning"]
    drift_threshold = monitoring_params["psi_drift"]
    current = current.reindex(columns=MODEL_FEATURES)
    report = {
        "reference_rows": int(len(reference)),
        "current_rows": int(len(current)),
        "min_rows": min_rows,
        "psi_warning": warning,
        "psi_drift": drift_threshold,
        "status": "insufficient_data" if len(current) < min_rows else "ready",
        "drift_detected": False,
        "drift_share": 0.0,
        "max_psi": 0.0,
        "features": {},
    }
    if len(current) < min_rows:
        return report

    features = {}
    for column in MODEL_FEATURES:
        function = categorical_psi if column in TEXT_FEATURES else numeric_psi
        psi = function(reference[column], current[column])
        features[column] = {
            "psi": psi,
            "status": "drift" if psi >= drift_threshold else "warning" if psi >= warning else "stable",
        }
    drifted = [name for name, value in features.items() if value["status"] == "drift"]
    report.update({
        "features": features,
        "drift_detected": bool(drifted),
        "drift_share": len(drifted) / len(features),
        "max_psi": max(value["psi"] for value in features.values()),
        "drifted_features": drifted,
    })
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Calculate feature drift using PSI")
    parser.add_argument("--reference", default=str(ROOT / "data/reference/reference.csv"))
    parser.add_argument("--predictions", default=str(ROOT / "logs/predictions.jsonl"))
    parser.add_argument("--output", default=str(ROOT / "metrics/drift_report.json"))
    args = parser.parse_args()
    params = load_params()["monitoring"]
    reference = pd.read_csv(args.reference)
    current = read_prediction_frames(Path(args.predictions), params["drift_window"])
    report = calculate_drift(reference, current, params)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "features"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
