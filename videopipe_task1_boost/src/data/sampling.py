from __future__ import annotations

from typing import List

import numpy as np


def sample_uniform_indices(num_frames: int, k: int) -> np.ndarray:
    if num_frames <= 1:
        return np.zeros((k,), dtype=np.int64)
    if k <= 1:
        return np.array([num_frames // 2], dtype=np.int64)
    idx = np.linspace(0, num_frames - 1, num=k, dtype=np.float64)
    return np.round(idx).astype(np.int64)


def sample_window_indices(start: int, end: int, k: int) -> np.ndarray:
    if end <= start:
        return np.full((k,), int(start), dtype=np.int64)
    idx = np.linspace(start, end, num=k, dtype=np.float64)
    return np.round(idx).astype(np.int64)


def sample_multi_window_indices(
    num_frames: int,
    k: int,
    num_instances: int,
    window_size: int | None = None,
) -> List[np.ndarray]:
    if num_instances <= 1:
        return [sample_uniform_indices(num_frames, k)]

    if window_size is None:
        window_size = max(k * 2, 16)

    if num_frames <= window_size:
        base = sample_uniform_indices(num_frames, k)
        return [base.copy() for _ in range(num_instances)]

    centers = np.linspace(window_size // 2, num_frames - 1 - window_size // 2, num=num_instances)
    out: List[np.ndarray] = []
    half = window_size // 2
    for c in centers:
        cc = int(round(c))
        s = max(0, cc - half)
        e = min(num_frames - 1, cc + half)
        out.append(sample_window_indices(s, e, k))
    return out

