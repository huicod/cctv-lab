from __future__ import annotations

from typing import Tuple

import cv2
import numpy as np


def build_super_image(
    frames: np.ndarray,
    grid_rows: int,
    grid_cols: int,
    tile_size: int,
    output_size: int | Tuple[int, int] | None = None,
) -> np.ndarray:
    """
    frames: [T, H, W, C], RGB uint8/float.
    """
    required = grid_rows * grid_cols
    if frames.shape[0] < required:
        pad = np.repeat(frames[-1:], repeats=required - frames.shape[0], axis=0)
        frames = np.concatenate([frames, pad], axis=0)
    elif frames.shape[0] > required:
        frames = frames[:required]

    tiles = []
    for i in range(required):
        img = frames[i]
        if img.dtype != np.uint8:
            img = np.clip(img, 0, 255).astype(np.uint8)
        img = cv2.resize(img, (tile_size, tile_size), interpolation=cv2.INTER_AREA)
        tiles.append(img)

    rows = []
    for r in range(grid_rows):
        row_imgs = tiles[r * grid_cols : (r + 1) * grid_cols]
        rows.append(np.concatenate(row_imgs, axis=1))
    merged = np.concatenate(rows, axis=0)

    if output_size is not None:
        if isinstance(output_size, int):
            out_hw = (output_size, output_size)
        else:
            out_hw = output_size
        merged = cv2.resize(merged, (out_hw[1], out_hw[0]), interpolation=cv2.INTER_AREA)
    return merged

