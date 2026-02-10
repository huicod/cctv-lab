from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.data.collate import collate_clip, collate_superimage
from src.data.dataset_clip import VideoClipDataset
from src.data.dataset_superimage import SuperImageDataset
from src.data.manifest import attach_abs_paths, load_class_map, load_manifest, split_manifest
from src.data.transforms import build_superimage_eval_transform
from src.engine.metrics import multilabel_map
from src.models.superimage_model import SuperImageMILClassifier
from src.models.videoswin_model import VideoSwinClassifier
from src.utils.config import parse_cli_with_config
from src.utils.io import ensure_dir, write_json


def _load_state(model: torch.nn.Module, ckpt_path: str) -> None:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    if isinstance(ckpt, dict) and "model" in ckpt:
        state = ckpt["model"]
    elif isinstance(ckpt, dict) and "state_dict" in ckpt:
        state = ckpt["state_dict"]
    else:
        state = ckpt
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing:
        print(f"[WARN] Missing keys: {len(missing)}")
    if unexpected:
        print(f"[WARN] Unexpected keys: {len(unexpected)}")


@torch.no_grad()
def main() -> None:
    cfg = parse_cli_with_config()
    data_cfg = cfg["data"]
    model_cfg = cfg["model"]
    infer_cfg = cfg.get("inference", {})

    rows = load_manifest(data_cfg["manifest_path"])
    rows = attach_abs_paths(rows, data_cfg["data_root"])
    class_map = load_class_map(data_cfg["class_map_path"])
    class_names = class_map["class_names"]
    num_classes = class_map["num_classes"]

    split = str(infer_cfg.get("split", "test"))
    rows = split_manifest(rows, split)
    if len(rows) == 0:
        raise ValueError(f"No rows found for split={split}")

    model_name = str(model_cfg.get("name", "superimage_mil")).lower()
    if model_name == "superimage_mil":
        transform = build_superimage_eval_transform(data_cfg.get("superimage", {}))
        dataset = SuperImageDataset(
            rows=rows,
            num_classes=num_classes,
            split="val" if split != "train" else "train",
            data_root=data_cfg["data_root"],
            cfg=data_cfg.get("superimage", {}),
            transform=transform,
        )
        loader = DataLoader(
            dataset,
            batch_size=int(infer_cfg.get("batch_size", data_cfg.get("loader", {}).get("val_batch_size", 4))),
            shuffle=False,
            num_workers=int(data_cfg.get("loader", {}).get("num_workers", 4)),
            pin_memory=bool(data_cfg.get("loader", {}).get("pin_memory", True)),
            collate_fn=collate_superimage,
        )
        model = SuperImageMILClassifier(num_classes=num_classes, cfg=model_cfg.get("superimage", {}))
    elif model_name == "videoswin":
        dataset = VideoClipDataset(
            rows=rows,
            num_classes=num_classes,
            split="val" if split != "train" else "train",
            data_root=data_cfg["data_root"],
            cfg=data_cfg.get("clip", {}),
        )
        loader = DataLoader(
            dataset,
            batch_size=int(infer_cfg.get("batch_size", data_cfg.get("loader", {}).get("val_batch_size", 4))),
            shuffle=False,
            num_workers=int(data_cfg.get("loader", {}).get("num_workers", 4)),
            pin_memory=bool(data_cfg.get("loader", {}).get("pin_memory", True)),
            collate_fn=collate_clip,
        )
        model = VideoSwinClassifier(num_classes=num_classes, cfg=model_cfg.get("videoswin", {}))
    else:
        raise ValueError(f"Unsupported model.name={model_name}")

    _load_state(model, infer_cfg["checkpoint"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device).eval()

    enable_tta_hflip = bool(infer_cfg.get("tta_hflip", False))
    pred_rows: List[Dict[str, Any]] = []
    y_true, y_prob = [], []

    pbar = tqdm(loader, total=len(loader), desc=f"Inference [{split}]")
    for batch in pbar:
        labels = batch["labels"].to(device)
        if model_name == "superimage_mil":
            images = batch["images"].to(device)
            mask = batch["mask"].to(device)
            logits = model(images=images, mask=mask)["logits"]
            if enable_tta_hflip:
                logits_flip = model(images=torch.flip(images, dims=[-1]), mask=mask)["logits"]
                logits = 0.5 * (logits + logits_flip)
        else:
            clip = batch["clip"].to(device)
            logits = model(clip=clip)["logits"]
            if enable_tta_hflip:
                logits_flip = model(clip=torch.flip(clip, dims=[-1]))["logits"]
                logits = 0.5 * (logits + logits_flip)

        probs = torch.sigmoid(logits).detach().cpu().numpy()
        gt = labels.detach().cpu().numpy()
        y_true.append(gt)
        y_prob.append(probs)

        video_ids = batch["video_id"]
        for i, vid in enumerate(video_ids):
            row = {"video_id": vid}
            for c, cls_name in enumerate(class_names):
                row[cls_name] = float(probs[i, c])
            pred_rows.append(row)

    out_dir = ensure_dir(infer_cfg.get("output_dir", "outputs/infer"))
    pred_csv = Path(out_dir) / infer_cfg.get("pred_name", f"pred_{model_name}_{split}.csv")
    pd.DataFrame(pred_rows).to_csv(pred_csv, index=False)
    print(f"Prediction saved: {pred_csv}")

    if split != "test":
        yy_true = np.concatenate(y_true, axis=0)
        yy_prob = np.concatenate(y_prob, axis=0)
        metrics = multilabel_map(yy_true, yy_prob, class_names)
        write_json(metrics, Path(out_dir) / infer_cfg.get("metrics_name", f"metrics_{model_name}_{split}.json"))
        print(f"mAP({split}) = {metrics['mAP']:.6f}")


if __name__ == "__main__":
    main()

