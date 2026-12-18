"""Chargement centralisé de params.yaml et des chemins du projet."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PARAMS_PATH = PROJECT_ROOT / "params.yaml"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
MODEL_PATH = MODELS_DIR / "model.joblib"
METADATA_PATH = MODELS_DIR / "metadata.json"


def load_params(path: str | Path = PARAMS_PATH) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve(path: str | Path) -> Path:
    """Rend un chemin de params.yaml absolu par rapport à la racine du projet."""
    p = Path(path)
    return p if p.is_absolute() else PROJECT_ROOT / p


def write_json(obj: Any, path: str | Path) -> None:
    """Écrit un JSON avec des fins de ligne LF, pour un hash DVC identique sur tous les OS."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, default=float)
        f.write("\n")
