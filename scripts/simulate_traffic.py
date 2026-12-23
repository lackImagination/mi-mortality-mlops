import argparse
import sys
import time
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
    parser = argparse.ArgumentParser(description="Send labeled demo traffic; optionally inject feature drift")
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--requests", type=int, default=100)
    parser.add_argument("--drift", action="store_true", help="Shift age and blood pressure to demonstrate drift")
    parser.add_argument("--feedback", action="store_true", help="Return known test outcomes as delayed feedback")
    parser.add_argument("--delay", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    test = pd.read_csv("data/processed/test.csv")
    rng = np.random.default_rng(args.seed)
    indices = rng.integers(0, len(test), args.requests)
    for number, index in enumerate(indices, start=1):
        source = test.iloc[index].copy()
        if args.drift:
            source["AGE"] = min(float(source["AGE"]) + 15, 120)
            if pd.notna(source["S_AD_ORIT"]):
                source["S_AD_ORIT"] = max(float(source["S_AD_ORIT"]) - 25, 0)
        payload = {"features": {name: clean(source[name]) for name in MODEL_FEATURES}}
        response = requests.post(f"{args.url}/predict", json=payload, timeout=20)
        response.raise_for_status()
        if args.feedback:
            feedback = requests.post(
                f"{args.url}/feedback",
                json={"request_id": response.json()["request_id"], "actual_target": int(source["target"])},
                timeout=10,
            )
            feedback.raise_for_status()
        if number % 25 == 0:
            print(f"Sent {number}/{args.requests}")
        time.sleep(args.delay)
    print("Done. Refresh /monitoring or wait for the next monitoring cycle.")


if __name__ == "__main__":
    main()
