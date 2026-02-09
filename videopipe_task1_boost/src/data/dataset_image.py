from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset


class ImageMultiLabelDataset(Dataset):
    """
    Generic multi-label image dataset built from manifest rows.

    Expected row keys:
    - video_path (absolute path attached by manifest.attach_abs_paths)
    - label_indices (list[int])
    - video_id
    """

    def __init__(
        self,
        rows: List[Dict[str, Any]],
        num_classes: int,
        split: str,
        cfg: Dict[str, Any],
        transform=None,
    ) -> None:
        self.rows = rows
        self.num_classes = int(num_classes)
        self.split = split
        self.cfg = cfg
        self.transform = transform

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        row = self.rows[idx]
        image_path = Path(row.get("video_path") or row.get("image_path") or "")
        if not image_path.exists():
            raise FileNotFoundError(f"Image not found: {image_path}")

        img = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if img is None:
            raise RuntimeError(f"Failed to decode image: {image_path}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        if self.transform is not None:
            image = self.transform(image=img)["image"]
        else:
            image = torch.from_numpy(img).permute(2, 0, 1).float().div(255.0)

        label = np.zeros((self.num_classes,), dtype=np.float32)
        for j in row.get("label_indices", []):
            jj = int(j)
            if 0 <= jj < self.num_classes:
                label[jj] = 1.0

        return {
            "image": image,
            "labels": torch.from_numpy(label),
            "video_id": str(row.get("video_id", idx)),
        }

