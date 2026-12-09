"""YAML configuration loading with dotted-key access and overrides."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[3]


def deep_merge(base: dict, override: dict) -> dict:
    """Return a new dict where ``override`` is recursively merged into ``base``."""
    out = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def parse_override(text: str) -> dict:
    """Turn ``"a.b.c=3"`` into ``{"a": {"b": {"c": 3}}}`` (value parsed as YAML)."""
    if "=" not in text:
        raise ValueError(f"Override must look like key.path=value, got {text!r}")
    key, raw = text.split("=", 1)
    value = yaml.safe_load(raw)
    node: dict[str, Any] = {}
    cursor = node
    parts = key.strip().split(".")
    for part in parts[:-1]:
        cursor[part] = {}
        cursor = cursor[part]
    cursor[parts[-1]] = value
    return node


def load_config(path: str | Path, overrides: list[str] | dict | None = None) -> dict:
    """Load a YAML config. ``_base`` keys are resolved relative to the file."""
    path = Path(path)
    if not path.exists():
        candidate = PROJECT_ROOT / path
        if candidate.exists():
            path = candidate
        else:
            raise FileNotFoundError(f"Config not found: {path}")
    with path.open() as fh:
        cfg = yaml.safe_load(fh) or {}
    if not isinstance(cfg, dict):
        raise ValueError(f"Config {path} must contain a mapping at top level")
    base = cfg.pop("_base", None)
    if base:
        cfg = deep_merge(load_config(path.parent / base), cfg)
    if isinstance(overrides, dict):
        cfg = deep_merge(cfg, overrides)
    elif overrides:
        for item in overrides:
            cfg = deep_merge(cfg, parse_override(item))
    return cfg


def get(cfg: dict, dotted: str, default: Any = None) -> Any:
    """Read ``cfg["a"]["b"]`` via ``get(cfg, "a.b")``."""
    node: Any = cfg
    for part in dotted.split("."):
        if not isinstance(node, dict) or part not in node:
            return default
        node = node[part]
    return node


def resolve_path(p: str | Path) -> Path:
    """Resolve a path relative to the project root when it is not absolute."""
    p = Path(p)
    return p if p.is_absolute() else PROJECT_ROOT / p
