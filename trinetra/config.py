import os
from functools import lru_cache
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


@lru_cache
def load_config(path: str | None = None) -> dict:
    cfg_path = Path(path or os.getenv("TRINETRA_CONFIG", ROOT / "config" / "config.yaml"))
    with open(cfg_path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve(p: str | Path) -> Path:
    p = Path(p)
    return p if p.is_absolute() else ROOT / p


def models_dir() -> Path:
    return resolve(os.getenv("TRINETRA_MODELS_DIR", load_config()["models_dir"]))


def faces_enabled() -> bool:
    return os.getenv("ENABLE_FACES", "0") == "1"
