from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

from src.utils.io import read_json, read_jsonl


def load_manifest(manifest_path: str) -> List[Dict[str, Any]]:
    return read_jsonl(manifest_path)


def load_class_map(class_map_path: str) -> Dict[str, Any]:
    return read_json(class_map_path)


def split_manifest(rows: List[Dict[str, Any]], split: str) -> List[Dict[str, Any]]:
    split = split.lower()
    return [r for r in rows if str(r.get("split", "")).lower() == split]


def attach_abs_paths(rows: List[Dict[str, Any]], data_root: str) -> List[Dict[str, Any]]:
    root = Path(data_root)
    out: List[Dict[str, Any]] = []
    for r in rows:
        rr = dict(r)
        rel = rr.get("relative_path") or rr.get("file_name")
        rr["video_path"] = str((root / rel).resolve())
        out.append(rr)
    return out

