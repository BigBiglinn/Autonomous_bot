"""Config loading and repo-relative paths. Never hard-code E:\\ paths."""
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_config(name: str) -> dict:
    """Load configs/<name>.yaml."""
    with open(PROJECT_ROOT / "configs" / f"{name}.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def project_path(relative: str) -> Path:
    """Turn a repo-relative path from a config into an absolute path."""
    return (PROJECT_ROOT / relative).resolve()
