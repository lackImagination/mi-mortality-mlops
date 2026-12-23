from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def load_params(path: str | Path = ROOT / "params.yaml") -> dict:
    with Path(path).open(encoding="utf-8") as handle:
        return yaml.safe_load(handle)
