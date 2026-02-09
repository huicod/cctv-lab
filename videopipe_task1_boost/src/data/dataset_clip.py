from __future__ import annotations

import random
from pathlib import Path
from typing import Any, Dict, List

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from src.data.video_reader import VideoReader


class VideoClipDataset(Dataset):
    def __init__(
        self,
        rows: List[Dict[str, Any]],
        num_classes: int,
        split: str,
        data_root: str,
        cfg: Dict[str, Any],
    ) -> None:
        self.rows = rows
        self.num_classes = num_classes
        self.split = split
        self.data_root = Path(data_root)
        self.cfg = cfg
        self.reader = VideoReader(cfg.get("decode_backend", "decord"))

        self.clip_len = int(cfg.get("clip_len", 16))
        self.frame_interval = int(cfg.get("frame_interval", 4))
        self.input_size = int(cfg.get("input_size", 224))
        self.mean = np.array(cfg.get("mean", [0.485, 0.456, 0.406]), dtype=np.float32).reshape(1, 1, 1, 3)
        self.std = np.array(cfg.get("std", [0.229, 0.224, 0.225]), dtype=np.float32).reshape(1, 1, 1, 3)
        self.hflip_prob = float(cfg.get("hflip_prob", 0.5)) if split == "train" else 0.0

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        row = self.rows[idx]
        video_id = str(row["video_id"])
        rel = row.get("relative_path") or row.get("file_name")
        video_path = Path(row.get("video_path") or (self.data_root / rel))
        if not video_path.exists():
            raise FileNotFoundError(f"Video not found: {video_path}")

        num_frames = row.get("num_frames")
        if not num_frames or num_frames <= 0:
            num_frames = self.reader.probe(str(video_path)).num_frames
        num_frames = max(1, int(num_frames))

        clip_span = self.clip_len * self.frame_interval
        if self.split == "train" and num_frames > clip_span:
            start = random.randint(0, num_frames - clip_span - 1)
        else:
            start = max(0, (num_frames - clip_span) // 2)
        idxs = start + np.arange(self.clip_len) * self.frame_interval
        idxs = np.clip(idxs, 0, num_frames - 1).astype(np.int64)

        frames = self.reader.read_frames(str(video_path), idxs.tolist())
        frames = self._preprocess(frames)

        label = np.zeros((self.num_classes,), dtype=np.float32)
        for j in row.get("label_indices", []):
            if 0 <= int(j) < self.num_classes:
                label[int(j)] = 1.0

        return {
            "clip": frames,  # [C, T, H, W]
            "labels": torch.from_numpy(label),
            "video_id": video_id,
        }

    def _preprocess(self, frames: np.ndarray) -> torch.Tensor:
        resized = []
        for f in frames:
            resized.append(cv2.resize(f, (self.input_size, self.input_size), interpolation=cv2.INTER_AREA))
        arr = np.stack(resized, axis=0).astype(np.float32) / 255.0
        if self.hflip_prob > 0 and random.random() < self.hflip_prob:
            arr = arr[:, :, ::-1, :].copy()
        arr = (arr - self.mean) / self.std
        # [T, H, W, C] -> [C, T, H, W]
        tensor = torch.from_numpy(arr).permute(3, 0, 1, 2).contiguous().float()
        return tensor
