"""
This file reads the settings from "params.yaml"and passes them to the rest of the project.
First, it locates the project’s root directory by checking three locations in order: first the
"FAKENEWS_ROOT"environment variable,
then the directory where the command is run (which is the case in Docker), and finally the project
where this file is located.
It also converts the relative file paths in "params.yaml"to absolute paths.
This ensures that the code finds the correct files no matter which directory it is run from.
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
