from __future__ import annotations

from pathlib import Path

import yaml


def load_config(path: str | Path, overrides: dict | None = None) -> dict:
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    for dotted, value in (overrides or {}).items():
        node = cfg
        keys = dotted.split(".")
        for k in keys[:-1]:
            node = node.setdefault(k, {})
        node[keys[-1]] = value
    if len(set(cfg["classes"])) != len(cfg["classes"]):
        raise ValueError("duplicate class names in config")
    return cfg


def parse_overrides(pairs: list[str] | None) -> dict:
    """['paths.season_dir=/x', 'unet.epochs=5'] -> dict with YAML-typed values."""
    out = {}
    for pair in pairs or []:
        key, _, raw = pair.partition("=")
        if not _:
            raise ValueError(f"override must be key=value: {pair}")
        out[key] = yaml.safe_load(raw)
    return out
