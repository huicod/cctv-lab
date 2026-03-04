from __future__ import annotations

import random
from pathlib import Path
from typing import Any, Dict, List

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from src.data.sampling import sample_multi_window_indices, sample_uniform_indices
from src.data.superimage import build_super_image
from src.data.video_reader import VideoReader


class SuperImageDataset(Dataset):
    def __init__(
        self,
        rows: List[Dict[str, Any]],
        num_classes: int,
        split: str,
        data_root: str,
        cfg: Dict[str, Any],
        transform=None,
    ) -> None:
        self.rows = rows
        self.num_classes = num_classes
        self.split = split
        self.data_root = Path(data_root)
        self.cfg = cfg
        self.transform = transform

        self.reader = VideoReader(cfg.get("decode_backend", "decord"))
        self.frames_per_super = int(cfg.get("frames_per_super", 25))
        self.grid_rows = int(cfg.get("grid_rows", 5))
        self.grid_cols = int(cfg.get("grid_cols", 5))
        self.tile_size = int(cfg.get("tile_size", 192))
        self.output_size = int(cfg.get("input_size", 512))
        self.window_size = cfg.get("window_size")

        self.num_instances_train = int(cfg.get("num_instances_train", 5))
        self.num_instances_eval = int(cfg.get("num_instances_eval", 5))
        self.use_cache = bool(cfg.get("use_cache", True))
        self.cache_ext = cfg.get("cache_ext", ".jpg")
        self.tiles_shuffle = bool(cfg.get("tiles_shuffle", False))

        self.cache_dir = Path(cfg["cache_dir"]) if cfg.get("cache_dir") else None
        self.cache_index: Dict[str, List[Path]] = {}
        if self.use_cache and self.cache_dir and self.cache_dir.exists():
            for p in sorted(self.cache_dir.rglob(f"*{self.cache_ext}")):
                stem = p.stem
                # Use rsplit to handle video_ids that contain "__".
                # Cache filenames are "{video_id}__{instance_idx:02d}".
                parts = stem.rsplit("__", 1)
                vid = parts[0] if len(parts) == 2 else stem
                self.cache_index.setdefault(vid, []).append(p)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        row = self.rows[idx]
        video_id = str(row["video_id"])
        label = np.zeros((self.num_classes,), dtype=np.float32)
        for j in row.get("label_indices", []):
            if 0 <= int(j) < self.num_classes:
                label[int(j)] = 1.0

        if self.split == "train":
            num_instances = self.num_instances_train
        else:
            num_instances = self.num_instances_eval

        images = self._load_superimages(row=row, video_id=video_id, num_instances=num_instances)
        stacked = torch.stack(images, dim=0)  # [M, C, H, W]
        return {
            "images": stacked,
            "labels": torch.from_numpy(label),
            "video_id": video_id,
        }

    def _load_superimages(self, row: Dict[str, Any], video_id: str, num_instances: int) -> List[torch.Tensor]:
        if self.use_cache and video_id in self.cache_index and len(self.cache_index[video_id]) > 0:
            return self._load_from_cache(video_id, num_instances)
        return self._load_from_video(row, num_instances)

    def _load_from_cache(self, video_id: str, num_instances: int) -> List[torch.Tensor]:
        paths = self.cache_index[video_id]
        if self.split == "train":
            if len(paths) >= num_instances:
                chosen = random.sample(paths, num_instances)
            else:
                chosen = paths + [paths[-1]] * (num_instances - len(paths))
            # tiles_shuffle: 训练时随机打乱缓存图像顺序 (冠军 trick, +1 mAP)
            if self.tiles_shuffle:
                random.shuffle(chosen)
        else:
            chosen = sorted(paths)[:num_instances]
            if len(chosen) < num_instances:
                chosen = chosen + [chosen[-1]] * (num_instances - len(chosen))

        out: List[torch.Tensor] = []
        for p in chosen:
            img = cv2.imread(str(p), cv2.IMREAD_COLOR)
            if img is None:
                raise RuntimeError(f"Failed to read cache image: {p}")
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            out.append(self._apply_transform(img))
        return out

    def _load_from_video(self, row: Dict[str, Any], num_instances: int) -> List[torch.Tensor]:
        rel = row.get("relative_path") or row.get("file_name")
        video_path = Path(row.get("video_path") or (self.data_root / rel))
        if not video_path.exists():
            raise FileNotFoundError(f"Video not found: {video_path}")

        num_frames = row.get("num_frames")
        if not num_frames or num_frames <= 0:
            meta = self.reader.probe(str(video_path))
            num_frames = meta.num_frames
        else:
            num_frames = int(num_frames)

        if num_instances <= 1:
            indices_list = [sample_uniform_indices(num_frames=num_frames, k=self.frames_per_super)]
        else:
            indices_list = sample_multi_window_indices(
                num_frames=num_frames,
                k=self.frames_per_super,
                num_instances=num_instances,
                window_size=self.window_size,
            )

        out: List[torch.Tensor] = []
        for indices in indices_list:
            frames = self.reader.read_frames(str(video_path), indices=indices.tolist())
            # tiles_shuffle: 训练时随机打乱帧顺序 (冠军 trick, +1 mAP)
            if self.split == "train" and self.tiles_shuffle:
                random.shuffle(frames)
            sup = build_super_image(
                frames=frames,
                grid_rows=self.grid_rows,
                grid_cols=self.grid_cols,
                tile_size=self.tile_size,
                output_size=self.output_size,
            )
            out.append(self._apply_transform(sup))
        return out

    def _apply_transform(self, image: np.ndarray) -> torch.Tensor:
        if self.transform is not None:
            transformed = self.transform(image=image)
            return transformed["image"]
        x = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0
        return x

