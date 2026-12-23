import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import requests

from src.features import MODEL_FEATURES


def clean(value):
    if pd.isna(value):
        return None
    return value.item() if isinstance(value, np.generic) else value


def main() -> None:
    parser = argparse.ArgumentParser(description="Check health and one prediction of a running API")
    parser.add_argument("--url", default="http://localhost:8000")
    args = parser.parse_args()
    health = requests.get(f"{args.url}/health", timeout=10)
    health.raise_for_status()
    print("Health:", health.json())
    row = pd.read_csv("data/processed/test.csv").iloc[0]
    payload = {"features": {name: clean(row[name]) for name in MODEL_FEATURES}}
    response = requests.post(f"{args.url}/predict", json=payload, timeout=20)
    response.raise_for_status()
    print("Prediction:", json.dumps(response.json(), ensure_ascii=False, indent=2))
    metrics = requests.get(f"{args.url}/metrics", timeout=10)
    metrics.raise_for_status()
    print("Prometheus metrics endpoint: OK")


if __name__ == "__main__":
    main()
