from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import pandas as pd

import logging

from src.utils.io import read_json, write_json, write_jsonl

log = logging.getLogger(__name__)


def _sort_label_key(x: str):
    """Consistent sort key: numeric strings first (by int value), then alpha."""
    return (not x.isdigit(), int(x) if x.isdigit() else x)


@dataclass
class ManifestRow:
    video_id: str
    split: str
    file_name: str
    relative_path: str
    label_names: List[str]
    label_indices: List[int]
    fps: Optional[float]
    duration: Optional[float]
    num_frames: Optional[int]
    source: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "video_id": self.video_id,
            "split": self.split,
            "file_name": self.file_name,
            "relative_path": self.relative_path,
            "label_names": self.label_names,
            "label_indices": self.label_indices,
            "fps": self.fps,
            "duration": self.duration,
            "num_frames": self.num_frames,
            "source": self.source,
        }


def _to_label_list(raw: Any) -> List[str]:
    if raw is None:
        return []
    if isinstance(raw, (list, tuple, set)):
        out: List[str] = []
        for x in raw:
            out.extend(_to_label_list(x))
        return out
    if isinstance(raw, dict):
        if "label" in raw:
            return _to_label_list(raw["label"])
        if "labels" in raw:
            return _to_label_list(raw["labels"])
        return []
    if isinstance(raw, str):
        s = raw.strip()
        if not s:
            return []
        if any(sep in s for sep in [",", ";", "|", " "]):
            parts = [p.strip() for p in re.split(r"[,;|\s]+", s) if p.strip()]
            return parts
        return [s]
    if isinstance(raw, (int, float)):
        return [str(int(raw))]
    return [str(raw)]


def _map_subset(subset: str, mapping: Dict[str, str]) -> str:
    key = str(subset).strip().lower()
    return mapping.get(key, key)


def _resolve_video_filename(
    video_id: str,
    file_name: str | None,
    data_root: Path,
    default_exts: Sequence[str],
    stem_index: Optional[Dict[str, str]] = None,
) -> Tuple[str, str]:
    base = file_name or video_id
    base_path = Path(base)
    if base_path.suffix:
        rel = str(base_path).replace("\\", "/")
        return base_path.name, rel

    if stem_index:
        base_key = base_path.stem
        if base_key in stem_index:
            rel = stem_index[base_key]
            return Path(rel).name, rel
        vid_key = str(video_id)
        if vid_key in stem_index:
            rel = stem_index[vid_key]
            return Path(rel).name, rel

    candidates = [base + ext for ext in default_exts] + [base]
    for c in candidates:
        p = data_root / c
        if p.exists():
            rel = str(Path(c)).replace("\\", "/")
            return Path(c).name, rel
    chosen = candidates[0]
    return Path(chosen).name, str(Path(chosen)).replace("\\", "/")


def _collect_class_names(
    provided_class_names: Sequence[str] | None,
    sample_submission_path: str | None,
    rows: Iterable[Dict[str, Any]],
) -> List[str]:
    class_names: List[str] = []
    if provided_class_names:
        class_names.extend([str(x) for x in provided_class_names])

    if sample_submission_path:
        sample_df = pd.read_csv(sample_submission_path)
        class_names.extend([str(c) for c in sample_df.columns[1:]])

    if not class_names:
        all_labels: List[str] = []
        for r in rows:
            all_labels.extend([str(x) for x in r.get("label_names", [])])
        if all_labels:
            uniq = sorted(set(all_labels), key=lambda x: (not x.isdigit(), int(x) if x.isdigit() else x))
            class_names.extend(uniq)

    # keep order, remove duplicates
    seen = set()
    ordered: List[str] = []
    for c in class_names:
        if c in seen:
            continue
        seen.add(c)
        ordered.append(c)
    return ordered


def parse_activitynet_json(
    ann_path: str,
    data_root: str,
    subset_mapping: Dict[str, str],
    default_exts: Sequence[str],
    stem_index: Optional[Dict[str, str]] = None,
) -> List[Dict[str, Any]]:
    obj = read_json(ann_path)
    database = obj.get("database", obj)
    if not isinstance(database, dict):
        raise ValueError("ActivityNet parser expects a dict with key 'database'.")

    root = Path(data_root)
    rows: List[Dict[str, Any]] = []
    for key, val in database.items():
        video_id = str(key)
        subset = _map_subset(val.get("subset", "train"), subset_mapping)
        raw_file = val.get("file_name") or val.get("filename") or val.get("video_name") or video_id
        file_name, rel_path = _resolve_video_filename(video_id, raw_file, root, default_exts, stem_index=stem_index)

        labels = _to_label_list(val.get("annotations", []))
        labels = sorted(set(labels), key=_sort_label_key)

        rows.append(
            {
                "video_id": video_id,
                "split": subset,
                "file_name": file_name,
                "relative_path": rel_path,
                "label_names": labels,
                "fps": _safe_float(val.get("fps")),
                "duration": _safe_float(val.get("duration")),
                "num_frames": _safe_int(val.get("num_frames")),
                "source": "activitynet_json",
            }
        )
    return rows


def parse_qvpipe_json(
    ann_path: str,
    data_root: str,
    class_names: Sequence[str] | None,
    subset_mapping: Dict[str, str],
    default_exts: Sequence[str],
    default_split: str = "train",
    stem_index: Optional[Dict[str, str]] = None,
) -> List[Dict[str, Any]]:
    """Parse QV-Pipe native JSON format: {video_id: [class_index, ...], ...}.

    Handles the case where annotation values are lists of integer class indices
    rather than ActivityNet-style dicts. Requires ``class_names`` to map indices
    back to label name strings.
    """
    obj = read_json(ann_path)
    database = obj.get("database", obj)
    if not isinstance(database, dict):
        raise ValueError(f"QV-Pipe parser expects a JSON dict, got {type(database).__name__}.")

    root = Path(data_root)
    rows: List[Dict[str, Any]] = []

    for key, val in database.items():
        video_id = str(key)

        # Determine labels -----------------------------------------------
        if isinstance(val, (list, tuple)):
            # Native format: val is a list of integer class indices.
            raw_indices = val
        elif isinstance(val, dict):
            # Allow hybrid format where val is a dict with an "annotations" list.
            raw_indices = val.get("annotations", val.get("labels", []))
        else:
            raw_indices = []

        label_names: List[str] = []
        for idx in raw_indices:
            ii = _safe_int(idx)
            if ii is not None and class_names is not None and 0 <= ii < len(class_names):
                label_names.append(class_names[ii])
            elif isinstance(idx, str):
                label_names.append(idx)
            else:
                log.warning(
                    "QV-Pipe: video_id=%s has label index %r that cannot be mapped "
                    "(class_names length=%d). Skipping this label.",
                    video_id, idx, len(class_names) if class_names else 0,
                )
        label_names = sorted(set(label_names), key=_sort_label_key)

        # Determine split -------------------------------------------------
        if isinstance(val, dict):
            split = _map_subset(val.get("subset", default_split), subset_mapping)
            raw_file = val.get("file_name") or val.get("filename") or val.get("video_name") or video_id
            fps = _safe_float(val.get("fps"))
            duration = _safe_float(val.get("duration"))
            num_frames = _safe_int(val.get("num_frames"))
        else:
            split = _map_subset(default_split, subset_mapping)
            raw_file = video_id
            fps = None
            duration = None
            num_frames = None

        file_name, rel_path = _resolve_video_filename(video_id, raw_file, root, default_exts, stem_index=stem_index)

        rows.append(
            {
                "video_id": video_id,
                "split": split,
                "file_name": file_name,
                "relative_path": rel_path,
                "label_names": label_names,
                "fps": fps,
                "duration": duration,
                "num_frames": num_frames,
                "source": "qvpipe_json",
            }
        )
    return rows


def parse_csv_annotations(
    csv_path: str,
    data_root: str,
    id_col: str,
    label_col: str | None,
    label_cols: Sequence[str] | None,
    split_col: str | None,
    file_col: str | None,
    subset_mapping: Dict[str, str],
    default_exts: Sequence[str],
    stem_index: Optional[Dict[str, str]] = None,
    forced_split: str | None = None,
) -> List[Dict[str, Any]]:
    root = Path(data_root)
    df = pd.read_csv(csv_path)
    for c in [id_col]:
        if c not in df.columns:
            raise ValueError(f"Missing required column '{c}' in {csv_path}.")

    rows: List[Dict[str, Any]] = []
    for _, rec in df.iterrows():
        video_id = str(rec[id_col]).strip()
        if forced_split is not None:
            split = _map_subset(forced_split, subset_mapping)
        elif split_col and split_col in df.columns:
            split = _map_subset(str(rec[split_col]), subset_mapping)
        else:
            split = "train"
        raw_file = str(rec[file_col]).strip() if file_col and file_col in df.columns else video_id
        file_name, rel_path = _resolve_video_filename(video_id, raw_file, root, default_exts, stem_index=stem_index)
        labels: List[str] = []
        if label_col and label_col in df.columns:
            labels = _to_label_list(rec[label_col])
        elif label_cols:
            for lc in label_cols:
                if lc not in df.columns:
                    continue
                v = rec[lc]
                try:
                    vv = float(v)
                except (TypeError, ValueError):
                    vv = 0.0
                if vv > 0:
                    labels.append(str(lc))
        if not labels and split not in {"test", "testing"}:
            # Allow missing labels for some train-like rows, but keep split train.
            labels = []
        rows.append(
            {
                "video_id": video_id,
                "split": split,
                "file_name": file_name,
                "relative_path": rel_path,
                "label_names": sorted(set(labels), key=_sort_label_key),
                "fps": _safe_float(rec["fps"]) if "fps" in df.columns else None,
                "duration": _safe_float(rec["duration"]) if "duration" in df.columns else None,
                "num_frames": _safe_int(rec["num_frames"]) if "num_frames" in df.columns else None,
                "source": "csv",
            }
        )
    return rows


def merge_test_ids_from_sample(
    rows: List[Dict[str, Any]],
    sample_submission_path: str,
    data_root: str,
    default_exts: Sequence[str],
    stem_index: Optional[Dict[str, str]] = None,
) -> List[Dict[str, Any]]:
    sample_df = pd.read_csv(sample_submission_path)
    id_col = sample_df.columns[0]
    existing = {r["video_id"] for r in rows}
    root = Path(data_root)
    for vid in sample_df[id_col].astype(str).tolist():
        if vid in existing:
            continue
        file_name, rel_path = _resolve_video_filename(vid, vid, root, default_exts, stem_index=stem_index)
        rows.append(
            {
                "video_id": vid,
                "split": "test",
                "file_name": file_name,
                "relative_path": rel_path,
                "label_names": [],
                "fps": None,
                "duration": None,
                "num_frames": None,
                "source": "sample_submission",
            }
        )
    return rows


def encode_labels(rows: List[Dict[str, Any]], class_names: Sequence[str]) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    class_to_idx = {c: i for i, c in enumerate(class_names)}
    unmapped_labels: Dict[str, int] = {}
    zero_label_non_test = 0
    for r in rows:
        indices: List[int] = []
        for lbl in r["label_names"]:
            if lbl not in class_to_idx:
                unmapped_labels[lbl] = unmapped_labels.get(lbl, 0) + 1
                continue
            indices.append(class_to_idx[lbl])
        r["label_indices"] = sorted(set(indices))
        if not r["label_indices"] and r.get("label_names") and str(r.get("split", "")).lower() not in {"test", "testing"}:
            zero_label_non_test += 1

    if unmapped_labels:
        top = sorted(unmapped_labels.items(), key=lambda x: -x[1])[:10]
        log.warning(
            "encode_labels: %d label occurrences could not be mapped to class_names. "
            "Top unmapped labels: %s. Available class_names: %s",
            sum(unmapped_labels.values()), top, list(class_names),
        )
    if zero_label_non_test > 0:
        log.warning(
            "encode_labels: %d non-test rows have label_names but ended up with empty "
            "label_indices after mapping. This likely indicates a class name mismatch "
            "between annotations and class_map.",
            zero_label_non_test,
        )
    return rows, class_to_idx


def build_manifest(cfg: Dict[str, Any]) -> Dict[str, Any]:
    data_root = cfg["data_root"]
    output_dir = Path(cfg["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    default_exts = cfg.get("default_extensions", [".mp4", ".avi", ".mov", ".mkv"])
    scan_data_root = bool(cfg.get("scan_data_root", True))
    stem_index = _build_stem_index(Path(data_root), default_exts) if scan_data_root else None
    subset_mapping = {
        "training": "train",
        "train": "train",
        "validation": "val",
        "valid": "val",
        "val": "val",
        "testing": "test",
        "test": "test",
    }
    subset_mapping.update({str(k).lower(): str(v).lower() for k, v in cfg.get("subset_mapping", {}).items()})

    rows: List[Dict[str, Any]] = []
    sources = cfg.get("sources", [])
    if not sources:
        raise ValueError("No sources configured. Please add at least one source in prepare manifest config.")

    # Pre-resolve class_names early so qvpipe_json can map integer indices.
    early_class_names = cfg.get("class_names")
    if not early_class_names and cfg.get("sample_submission"):
        sample_df = pd.read_csv(cfg["sample_submission"])
        early_class_names = [str(c) for c in sample_df.columns[1:]]

    for src in sources:
        stype = src["type"].lower()
        if stype == "activitynet_json":
            rows.extend(
                parse_activitynet_json(
                    ann_path=src["path"],
                    data_root=data_root,
                    subset_mapping=subset_mapping,
                    default_exts=default_exts,
                    stem_index=stem_index,
                )
            )
        elif stype == "qvpipe_json":
            rows.extend(
                parse_qvpipe_json(
                    ann_path=src["path"],
                    data_root=data_root,
                    class_names=early_class_names,
                    subset_mapping=subset_mapping,
                    default_exts=default_exts,
                    default_split=src.get("default_split", "train"),
                    stem_index=stem_index,
                )
            )
        elif stype == "csv":
            rows.extend(
                parse_csv_annotations(
                    csv_path=src["path"],
                    data_root=data_root,
                    id_col=src.get("id_col", "video_id"),
                    label_col=src.get("label_col"),
                    label_cols=src.get("label_cols"),
                    split_col=src.get("split_col"),
                    file_col=src.get("file_col"),
                    subset_mapping=subset_mapping,
                    default_exts=default_exts,
                    stem_index=stem_index,
                    forced_split=src.get("forced_split"),
                )
            )
        else:
            raise ValueError(f"Unsupported source type: {stype}")

    # de-duplicate by video_id while preserving last source row (allows test list override)
    by_id = {r["video_id"]: r for r in rows}
    rows = list(by_id.values())

    sample_submission_path = cfg.get("sample_submission")
    if sample_submission_path:
        rows = merge_test_ids_from_sample(rows, sample_submission_path, data_root, default_exts, stem_index=stem_index)

    class_names = _collect_class_names(cfg.get("class_names"), sample_submission_path, rows)
    if not class_names:
        raise ValueError("Could not infer class names. Provide class_names or sample_submission with class columns.")

    rows, class_to_idx = encode_labels(rows, class_names)

    # final typed rows for stability
    manifest_rows: List[ManifestRow] = []
    for r in rows:
        manifest_rows.append(
            ManifestRow(
                video_id=str(r["video_id"]),
                split=str(r.get("split", "train")).lower(),
                file_name=str(r.get("file_name", "")),
                relative_path=str(r.get("relative_path", r.get("file_name", ""))),
                label_names=[str(x) for x in r.get("label_names", [])],
                label_indices=[int(x) for x in r.get("label_indices", [])],
                fps=_safe_float(r.get("fps")),
                duration=_safe_float(r.get("duration")),
                num_frames=_safe_int(r.get("num_frames")),
                source=str(r.get("source", "unknown")),
            )
        )

    manifest_path = output_dir / cfg.get("manifest_name", "manifest_all.jsonl")
    class_map_path = output_dir / cfg.get("class_map_name", "class_map.json")
    stats_path = output_dir / cfg.get("stats_name", "manifest_stats.json")

    write_jsonl([r.to_dict() for r in manifest_rows], manifest_path)
    write_json(
        {
            "num_classes": len(class_names),
            "class_names": class_names,
            "class_to_idx": class_to_idx,
        },
        class_map_path,
    )

    split_counter = Counter([r.split for r in manifest_rows])
    label_freq = Counter()
    for r in manifest_rows:
        if r.split != "test":
            label_freq.update(r.label_indices)
    write_json(
        {
            "num_rows": len(manifest_rows),
            "split_counter": dict(split_counter),
            "label_freq": {class_names[k]: int(v) for k, v in sorted(label_freq.items())},
            "paths": {
                "manifest": str(manifest_path),
                "class_map": str(class_map_path),
            },
        },
        stats_path,
    )
    return {
        "manifest_path": str(manifest_path),
        "class_map_path": str(class_map_path),
        "stats_path": str(stats_path),
    }


def _build_stem_index(data_root: Path, default_exts: Sequence[str]) -> Dict[str, str]:
    exts = {x.lower() for x in default_exts}
    index: Dict[str, str] = {}
    if not data_root.exists():
        return index
    for p in data_root.rglob("*"):
        if not p.is_file():
            continue
        if p.suffix.lower() not in exts:
            continue
        rel = str(p.relative_to(data_root)).replace("\\", "/")
        stem = p.stem
        # Keep first seen path for stable mapping.
        if stem not in index:
            index[stem] = rel
    return index


def _safe_float(v: Any) -> Optional[float]:
    if v is None:
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _safe_int(v: Any) -> Optional[int]:
    if v is None:
        return None
    try:
        return int(v)
    except (TypeError, ValueError):
        return None
