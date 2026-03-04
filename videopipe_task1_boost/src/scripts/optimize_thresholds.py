"""
Optimize per-class decision thresholds on the validation set.

For each of the 17 classes, grid-searches the threshold (0.05 to 0.95)
that maximizes per-class AP or F1. Outputs the optimal thresholds to a JSON file.

Usage:
    python -m src.scripts.optimize_thresholds \
        --pred_csv outputs/preds/pred_regnet_val.csv \
        --manifest_path data/qvpipe_meta/folds/manifest_folded.jsonl \
        --class_map_path data/qvpipe_meta/class_map.json \
        --output_json outputs/optimal_thresholds.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, average_precision_score


def main() -> None:
    parser = argparse.ArgumentParser(description="Per-class threshold optimization")
    parser.add_argument("--pred_csv", required=True, help="Prediction CSV (columns = class probs)")
    parser.add_argument("--manifest_path", required=True, help="manifest_folded.jsonl with val labels")
    parser.add_argument("--class_map_path", required=True, help="class_map.json")
    parser.add_argument("--split", default="val", help="Split to evaluate on")
    parser.add_argument("--metric", default="f1", choices=["f1", "ap"], help="Metric to optimize")
    parser.add_argument("--output_json", default="outputs/optimal_thresholds.json")
    args = parser.parse_args()

    # Load class map
    with open(args.class_map_path, "r", encoding="utf-8") as f:
        class_map = json.load(f)
    class_names = class_map["class_names"]
    num_classes = class_map["num_classes"]

    # Load manifest (val split)
    rows = []
    with open(args.manifest_path, "r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            if row.get("split") == args.split:
                rows.append(row)

    if not rows:
        print(f"No rows found for split '{args.split}'")
        return

    # Build ground truth matrix
    vid_to_label = {}
    for row in rows:
        vid = str(row["video_id"])
        label = np.zeros(num_classes, dtype=np.float32)
        for j in row.get("label_indices", []):
            if 0 <= int(j) < num_classes:
                label[int(j)] = 1.0
        vid_to_label[vid] = label

    # Load predictions
    pred_df = pd.read_csv(args.pred_csv)

    # Align predictions with labels
    pred_vids = pred_df.iloc[:, 0].astype(str).tolist()
    # Detect class columns (skip the first column which is video_id)
    class_cols = [c for c in pred_df.columns[1:] if c in class_names]
    if not class_cols:
        # Try using all non-id columns
        class_cols = list(pred_df.columns[1 : 1 + num_classes])

    gt_list = []
    pred_list = []
    for i, vid in enumerate(pred_vids):
        if vid in vid_to_label:
            gt_list.append(vid_to_label[vid])
            pred_list.append(pred_df[class_cols].iloc[i].values)

    gt_array = np.array(gt_list)  # [N, C]
    pred_array = np.array(pred_list)  # [N, C]

    print(f"Loaded {len(gt_list)} samples for threshold optimization")
    print(f"Classes: {class_cols}")

    # Grid search per class
    thresholds = np.arange(0.05, 0.96, 0.05)
    optimal = {}

    for c_idx, c_name in enumerate(class_cols):
        gt_c = gt_array[:, c_idx]
        pred_c = pred_array[:, c_idx]

        best_thr = 0.5
        best_score = 0.0

        for thr in thresholds:
            binary = (pred_c >= thr).astype(np.float32)
            if args.metric == "f1":
                score = f1_score(gt_c, binary, zero_division=0)
            else:
                score = average_precision_score(gt_c, pred_c)
                break  # AP doesn't depend on threshold

            if score > best_score:
                best_score = score
                best_thr = float(round(thr, 2))

        optimal[c_name] = {"threshold": best_thr, f"best_{args.metric}": round(best_score, 4)}
        print(f"  {c_name}: threshold={best_thr:.2f}, {args.metric}={best_score:.4f}")

    # Save results
    output_path = Path(args.output_json)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(optimal, f, indent=2, ensure_ascii=False)
    print(f"\nOptimal thresholds saved to: {output_path}")


if __name__ == "__main__":
    main()
