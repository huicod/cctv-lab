from __future__ import annotations

from typing import Any, Dict, List

import torch


def collate_superimage(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    max_m = max(item["images"].shape[0] for item in batch)
    bsz = len(batch)
    c, h, w = batch[0]["images"].shape[1:]

    images = torch.zeros((bsz, max_m, c, h, w), dtype=batch[0]["images"].dtype)
    mask = torch.zeros((bsz, max_m), dtype=torch.bool)
    labels = torch.stack([item["labels"] for item in batch], dim=0)
    video_ids = []

    for i, item in enumerate(batch):
        m = item["images"].shape[0]
        images[i, :m] = item["images"]
        mask[i, :m] = True
        video_ids.append(item["video_id"])

    return {
        "images": images,
        "mask": mask,
        "labels": labels,
        "video_id": video_ids,
    }


def collate_clip(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    clips = torch.stack([item["clip"] for item in batch], dim=0)
    labels = torch.stack([item["labels"] for item in batch], dim=0)
    video_ids = [item["video_id"] for item in batch]
    return {
        "clip": clips,
        "labels": labels,
        "video_id": video_ids,
    }

