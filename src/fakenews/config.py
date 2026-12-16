"""Reads pipeline parameters from params.yaml."""

import os
from pathlib import Path
from typing import Any

import yaml


def find_project_root() -> Path:
    """Find the folder that contains params.yaml.

    Looks in three places in this order: the FAKENEWS_ROOT environment variable, the current
    working directory (that's what happens inside Docker) and finally the repo that this file is
    in.
    """
    if "FAKENEWS_ROOT" in os.environ:
        return Path(os.environ["FAKENEWS_ROOT"])
    if (Path.cwd() / "params.yaml").exists():
        return Path.cwd()
    return Path(__file__).resolve().parents[2]


PROJECT_ROOT = find_project_root()
PARAMS_FILE = PROJECT_ROOT / "params.yaml"


def load_params(path: Path = PARAMS_FILE) -> dict[str, Any]:
    """Return everything in params.yaml as a dict."""
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve(relative_path: str) -> Path:
    """Take a path as specified in params.yaml and make it absolute (relative to the project
    root).
    """
    return PROJECT_ROOT / relative_path
