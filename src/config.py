"""Config loading and repo-relative paths. Never hard-code E:\\ paths."""
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]


_OVERRIDES = []   # raw "file.key.path=value" strings, applied by load_config


def set_overrides(items):
    """Command-line config overrides, e.g. ["model.backbone.layer_nums=[3,3,3]",
    "dataset.nuscenes.pillar.size=[0.256,0.256,8.0]"]. Values are parsed as YAML.
    Keys must already exist in the YAML file (catches typos)."""
    parsed = []
    for it in items or []:
        key, eq, val = it.partition("=")
        if not eq or "." not in key:
            raise ValueError(f"bad override {it!r}: expected file.key.path=value")
        parsed.append(it.strip())
    _OVERRIDES[:] = parsed


def get_overrides():
    return list(_OVERRIDES)


def _apply(cfg, name):
    for it in _OVERRIDES:
        key, _, val = it.partition("=")
        file, *path = key.strip().split(".")
        if file != name:
            continue
        d = cfg
        for k in path[:-1]:
            if not isinstance(d, dict) or k not in d:
                raise KeyError(f"override {it!r}: no key {k!r} in {name}.yaml")
            d = d[k]
        if path[-1] not in d:
            raise KeyError(f"override {it!r}: no key {path[-1]!r} in {name}.yaml")
        d[path[-1]] = yaml.safe_load(val)
    return cfg


def load_config(name: str) -> dict:
    """Load configs/<name>.yaml, with any set_overrides() applied."""
    with open(PROJECT_ROOT / "configs" / f"{name}.yaml", encoding="utf-8") as f:
        return _apply(yaml.safe_load(f), name)


def project_path(relative: str) -> Path:
    """Turn a repo-relative path from a config into an absolute path."""
    return (PROJECT_ROOT / relative).resolve()
