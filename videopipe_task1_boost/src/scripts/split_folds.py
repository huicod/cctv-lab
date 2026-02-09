from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from src.data.manifest import load_manifest, load_class_map
from src.data.split import build_train_val_from_folds, multilabel_greedy_kfold
from src.utils.config import parse_cli_with_config
from src.utils.io import write_json, write_jsonl


def main() -> None:
    cfg = parse_cli_with_config()
    manifest_path = cfg["manifest_path"]
    class_map_path = cfg["class_map_path"]
    output_dir = Path(cfg["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    split_source = cfg.get("split_source", "train")
    n_splits = int(cfg.get("n_splits", 5))
    seed = int(cfg.get("seed", 3407))
    val_fold = int(cfg.get("val_fold", 0))

    rows = load_manifest(manifest_path)
    class_map = load_class_map(class_map_path)
    n_classes = int(class_map["num_classes"])

    source_rows = [r for r in rows if str(r.get("split", "")).lower() == split_source.lower()]
    if len(source_rows) == 0:
        raise ValueError(f"No rows with split={split_source}")

    y = np.zeros((len(source_rows), n_classes), dtype=np.float32)
    for i, r in enumerate(source_rows):
        for c in r.get("label_indices", []):
            if 0 <= int(c) < n_classes:
                y[i, int(c)] = 1.0

    folds = multilabel_greedy_kfold(labels=y, n_splits=n_splits, seed=seed)
    if val_fold < 0 or val_fold >= n_splits:
        raise ValueError(f"val_fold should be in [0, {n_splits - 1}]")

    split_result = build_train_val_from_folds(fold_indices=folds, val_fold=val_fold)
    train_rows = [dict(source_rows[i]) for i in split_result.train_indices]
    val_rows = [dict(source_rows[i]) for i in split_result.val_indices]

    for r in train_rows:
        r["split"] = "train"
    for r in val_rows:
        r["split"] = "val"

    # keep test rows untouched
    test_rows = [dict(r) for r in rows if str(r.get("split", "")).lower() == "test"]

    final_rows = train_rows + val_rows + test_rows
    write_jsonl(final_rows, output_dir / "manifest_folded.jsonl")
    write_jsonl(train_rows, output_dir / f"fold{val_fold}_train.jsonl")
    write_jsonl(val_rows, output_dir / f"fold{val_fold}_val.jsonl")

    fold_stats: Dict[str, Any] = {
        "n_splits": n_splits,
        "val_fold": val_fold,
        "num_train": len(train_rows),
        "num_val": len(val_rows),
        "num_test": len(test_rows),
    }
    write_json(fold_stats, output_dir / "fold_stats.json")
    print("Fold split completed.")
    print(f"- train: {len(train_rows)}")
    print(f"- val: {len(val_rows)}")
    print(f"- test: {len(test_rows)}")


if __name__ == "__main__":
    main()

