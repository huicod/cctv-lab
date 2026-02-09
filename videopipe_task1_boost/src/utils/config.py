from __future__ import annotations

import argparse
import copy
from pathlib import Path
from typing import Any, Dict

import yaml


def _deep_update(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_update(out[key], value)
        else:
            out[key] = value
    return out


def load_yaml(path: str | Path) -> Dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return data or {}


def load_config(path: str | Path) -> Dict[str, Any]:
    cfg = load_yaml(path)
    base_path = cfg.get("base_config")
    if base_path:
        base_cfg = load_config(Path(path).parent / base_path)
        cfg = _deep_update(base_cfg, {k: v for k, v in cfg.items() if k != "base_config"})
    return cfg


def parse_cli_with_config(default_config: str | None = None) -> Dict[str, Any]:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=default_config is None, default=default_config)
    parser.add_argument(
        "--set",
        type=str,
        nargs="*",
        default=[],
        help="Override config with key=value, nested keys supported via dot notation.",
    )
    args = parser.parse_args()
    cfg = load_config(args.config)
    for item in args.set:
        if "=" not in item:
            raise ValueError(f"Invalid override '{item}', expect key=value.")
        key, value = item.split("=", 1)
        value = yaml.safe_load(value)
        _assign_dot_key(cfg, key, value)
    return cfg


def _assign_dot_key(cfg: Dict[str, Any], key: str, value: Any) -> None:
    parts = key.split(".")
    cursor = cfg
    for p in parts[:-1]:
        if p not in cursor or not isinstance(cursor[p], dict):
            cursor[p] = {}
        cursor = cursor[p]
    cursor[parts[-1]] = value

