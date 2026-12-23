import argparse
import hashlib
import io
import json
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import ROOT, load_params
from src.features import MODEL_FEATURES, clean_data, read_raw


def sha256(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def download_data(params: dict, force: bool = False) -> Path:
    config = params["data"]
    destination = ROOT / config["raw_path"]
    destination.parent.mkdir(parents=True, exist_ok=True)

    if destination.exists() and not force:
        content = destination.read_bytes()
        if sha256(content) != config["sha256"]:
            raise ValueError("Existing MI.data has an unexpected SHA-256 checksum")
        print(f"Dataset is already present: {destination}")
        return destination

    request = urllib.request.Request(config["url"], headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(request, timeout=60) as response:
        archive_bytes = response.read()
    with zipfile.ZipFile(io.BytesIO(archive_bytes)) as archive:
        name = next(n for n in archive.namelist() if n.lower().endswith("mi.data"))
        content = archive.read(name)

    actual_hash = sha256(content)
    if actual_hash != config["sha256"]:
        raise ValueError(f"Dataset checksum mismatch: expected {config['sha256']}, got {actual_hash}")
    destination.write_bytes(content)
    print(f"Downloaded {len(content)} bytes; SHA-256: {actual_hash}")
    return destination


def prepare_data(params: dict) -> None:
    raw_path = ROOT / params["data"]["raw_path"]
    raw = read_raw(raw_path)
    frame = raw.copy()
    frame["target"] = (frame["LET_IS"] > 0).astype(int)
    clean, cleaning_log = clean_data(frame)

    X = clean[MODEL_FEATURES]
    y = clean["target"]
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=params["split"]["test_size"],
        stratify=y,
        random_state=params["seed"],
    )

    processed = ROOT / "data/processed"
    reference = ROOT / "data/reference"
    metrics = ROOT / "metrics"
    processed.mkdir(parents=True, exist_ok=True)
    reference.mkdir(parents=True, exist_ok=True)
    metrics.mkdir(parents=True, exist_ok=True)

    train = X_train.copy()
    train["target"] = y_train
    test = X_test.copy()
    test["target"] = y_test
    train.to_csv(processed / "train.csv", index=False)
    test.to_csv(processed / "test.csv", index=False)
    X_train.to_csv(reference / "reference.csv", index=False)

    summary = {
        "raw_rows": int(len(raw)),
        "clean_rows": int(len(clean)),
        "train_rows": int(len(train)),
        "test_rows": int(len(test)),
        "feature_count": len(MODEL_FEATURES),
        "train_positive_share": float(y_train.mean()),
        "test_positive_share": float(y_test.mean()),
        "raw_sha256": sha256(raw_path.read_bytes()),
        "cleaning": cleaning_log,
    }
    (metrics / "data.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="Download or prepare the UCI dataset")
    parser.add_argument("command", choices=["download", "prepare"])
    parser.add_argument("--force", action="store_true", help="Download the source file again")
    args = parser.parse_args()
    params = load_params()
    if args.command == "download":
        download_data(params, force=args.force)
    else:
        prepare_data(params)


if __name__ == "__main__":
    main()
