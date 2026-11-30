"""Load pipeline parameters from params.yaml."""

from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PARAMS_FILE = PROJECT_ROOT / "params.yaml"


def load_params(path: Path = PARAMS_FILE) -> dict[str, Any]:
    """Return the full parameter dictionary."""
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve(relative_path: str) -> Path:
    """Turn a path from params.yaml into an absolute path inside the project."""
    return PROJECT_ROOT / relative_path
