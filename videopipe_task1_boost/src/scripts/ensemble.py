from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from src.data.manifest import load_class_map
from src.utils.config import parse_cli_with_config
from src.utils.io import ensure_dir


def main() -> None:
    cfg = parse_cli_with_config()
    inputs = cfg.get("inputs", [])
    if len(inputs) == 0:
        raise ValueError("No ensemble inputs configured.")

    id_col = cfg.get("id_col", "video_id")
    if cfg.get("class_map_path"):
        class_names = load_class_map(cfg["class_map_path"])["class_names"]
    else:
        first_df = pd.read_csv(inputs[0]["path"])
        class_names = [c for c in first_df.columns if c != id_col]

    weights = np.array([float(x.get("weight", 1.0)) for x in inputs], dtype=np.float64)
    if float(weights.sum()) <= 0:
        raise ValueError("Sum of weights must be positive.")
    weights = weights / weights.sum()

    merged = None
    for i, src in enumerate(inputs):
        df = pd.read_csv(src["path"])
        if id_col not in df.columns:
            raise ValueError(f"{src['path']} missing id column '{id_col}'")
        missing = [c for c in class_names if c not in df.columns]
        if missing:
            raise ValueError(f"{src['path']} missing class columns: {missing}")
        cur = df[[id_col] + class_names].copy()
        cur = cur.sort_values(id_col).reset_index(drop=True)
        if merged is None:
            merged = cur
            for c in class_names:
                merged[c] = merged[c] * weights[i]
        else:
            if not (merged[id_col].values == cur[id_col].values).all():
                raise ValueError(f"ID mismatch between ensemble files. Failed at {src['path']}")
            for c in class_names:
                merged[c] += cur[c] * weights[i]

    for c in class_names:
        merged[c] = merged[c].clip(0.0, 1.0)

    out_dir = ensure_dir(cfg.get("output_dir", "outputs/ensemble"))
    out_csv = Path(out_dir) / cfg.get("output_name", "ensemble_pred.csv")
    merged.to_csv(out_csv, index=False)
    print(f"Ensemble prediction saved: {out_csv}")


if __name__ == "__main__":
    main()

