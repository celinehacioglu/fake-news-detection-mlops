"""
Reads params.yaml and finds the project root, so every file uses the same settings.
"""

import os
from pathlib import Path
from typing import Any

import yaml


def find_project_root() -> Path:
    if "FAKENEWS_ROOT" in os.environ:
        return Path(os.environ["FAKENEWS_ROOT"])
    if (Path.cwd() / "params.yaml").exists():
        return Path.cwd()
    return Path(__file__).resolve().parents[2]


PROJECT_ROOT = find_project_root()
PARAMS_FILE = PROJECT_ROOT / "params.yaml"


def load_params(path: Path = PARAMS_FILE) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve(relative_path: str) -> Path:
    return PROJECT_ROOT / relative_path
