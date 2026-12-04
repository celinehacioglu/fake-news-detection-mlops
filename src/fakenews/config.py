"""Load pipeline parameters from params.yaml."""

import os
from pathlib import Path
from typing import Any

import yaml


def find_project_root() -> Path:
    """Locate the directory that holds params.yaml.

    Order: the FAKENEWS_ROOT environment variable, the working directory (the
    case inside the Docker image), then the repository this file belongs to.
    """
    if "FAKENEWS_ROOT" in os.environ:
        return Path(os.environ["FAKENEWS_ROOT"])
    if (Path.cwd() / "params.yaml").exists():
        return Path.cwd()
    return Path(__file__).resolve().parents[2]


PROJECT_ROOT = find_project_root()
PARAMS_FILE = PROJECT_ROOT / "params.yaml"


def load_params(path: Path = PARAMS_FILE) -> dict[str, Any]:
    """Return the full parameter dictionary."""
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve(relative_path: str) -> Path:
    """Turn a path from params.yaml into an absolute path inside the project."""
    return PROJECT_ROOT / relative_path
