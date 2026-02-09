from __future__ import annotations

import itertools
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from src.data.manifest import load_class_map, load_manifest, split_manifest
from src.engine.metrics import multilabel_map
from src.utils.config import parse_cli_with_config
from src.utils.io import write_json


def _build_gt_matrix(manifest_rows: List[Dict], class_names: List[str], id_col: str) -> pd.DataFrame:
    rows = []
    n_classes = len(class_names)
    for r in manifest_rows:
        vec = np.zeros((n_classes,), dtype=np.float32)
        for j in r.get("label_indices", []):
            if 0 <= int(j) < n_classes:
                vec[int(j)] = 1.0
        row = {id_col: str(r["video_id"])}
        for i, c in enumerate(class_names):
            row[c] = float(vec[i])
        rows.append(row)
    df = pd.DataFrame(rows).sort_values(id_col).reset_index(drop=True)
    return df


def main() -> None:
    cfg = parse_cli_with_config()
    class_names = load_class_map(cfg["class_map_path"])["class_names"]
    manifest_rows = load_manifest(cfg["manifest_path"])
    split_name = cfg.get("split", "val")
    manifest_rows = split_manifest(manifest_rows, split_name)
    id_col = cfg.get("id_col", "video_id")
    if not manifest_rows:
        raise ValueError(f"No rows in split={split_name}")

    gt_df = _build_gt_matrix(manifest_rows, class_names, id_col=id_col)
    pred_dfs = []
    for src in cfg["inputs"]:
        df = pd.read_csv(src["path"])[[id_col] + class_names].copy()
        df = df.sort_values(id_col).reset_index(drop=True)
        pred_dfs.append(df)

    for df in pred_dfs:
        if not (df[id_col].values == gt_df[id_col].values).all():
            raise ValueError("ID mismatch between prediction files and GT manifest split.")

    n_models = len(pred_dfs)
    step = float(cfg.get("step", 0.05))
    grid_vals = np.arange(0.0, 1.0 + 1e-9, step)

    best_map = -1.0
    best_w = None
    y_true = gt_df[class_names].values

    # Simplex grid search.
    if n_models == 2:
        candidates = [(w, 1.0 - w) for w in grid_vals]
    elif n_models == 3:
        candidates = []
        for w1, w2 in itertools.product(grid_vals, grid_vals):
            w3 = 1.0 - w1 - w2
            if w3 < -1e-9:
                continue
            candidates.append((w1, w2, max(0.0, w3)))
    else:
        # fallback: equal weights
        candidates = [tuple([1.0 / n_models] * n_models)]

    for w in candidates:
        ww = np.array(w, dtype=np.float64)
        if ww.sum() <= 0:
            continue
        ww = ww / ww.sum()
        y_prob = np.zeros_like(y_true, dtype=np.float64)
        for i, df in enumerate(pred_dfs):
            y_prob += ww[i] * df[class_names].values
        m = multilabel_map(y_true=y_true, y_score=y_prob, class_names=class_names)["mAP"]
        if m > best_map:
            best_map = m
            best_w = ww.tolist()

    out = {
        "best_mAP": best_map,
        "best_weights": best_w,
        "inputs": [x["path"] for x in cfg["inputs"]],
    }
    out_path = Path(cfg.get("output_path", "outputs/ensemble/best_weights.json"))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    write_json(out, out_path)
    print(f"Best mAP={best_map:.6f}")
    print(f"Best weights={best_w}")
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()

