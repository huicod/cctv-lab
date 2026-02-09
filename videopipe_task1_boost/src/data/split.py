from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np


@dataclass
class SplitResult:
    train_indices: List[int]
    val_indices: List[int]


def multilabel_greedy_kfold(
    labels: np.ndarray,
    n_splits: int = 5,
    seed: int = 3407,
) -> List[List[int]]:
    """
    Approximate multi-label stratification.

    labels: binary matrix [N, C].
    Returns fold assignment as list of sample indices per fold.
    """
    n_samples, n_classes = labels.shape
    rng = np.random.default_rng(seed)
    order = np.arange(n_samples)
    # Hard samples first: many positive labels.
    rng.shuffle(order)
    order = sorted(order, key=lambda i: labels[i].sum(), reverse=True)

    target_fold_size = n_samples / n_splits
    global_label_counts = labels.sum(axis=0) + 1e-6
    target_per_fold = global_label_counts / n_splits

    fold_indices: List[List[int]] = [[] for _ in range(n_splits)]
    fold_label_counts = np.zeros((n_splits, n_classes), dtype=np.float64)
    fold_sizes = np.zeros(n_splits, dtype=np.float64)

    for idx in order:
        y = labels[idx]
        best_fold = None
        best_score = None
        for f in range(n_splits):
            # Size penalty keeps folds balanced.
            size_penalty = ((fold_sizes[f] + 1) - target_fold_size) ** 2
            label_after = fold_label_counts[f] + y
            label_penalty = np.mean(((label_after - target_per_fold) / (target_per_fold + 1e-6)) ** 2)
            score = size_penalty * 0.05 + label_penalty
            if best_score is None or score < best_score:
                best_score = score
                best_fold = f
        fold_indices[best_fold].append(idx)
        fold_label_counts[best_fold] += y
        fold_sizes[best_fold] += 1

    return fold_indices


def build_train_val_from_folds(
    fold_indices: Sequence[Sequence[int]],
    val_fold: int,
) -> SplitResult:
    val_indices = list(fold_indices[val_fold])
    train_indices: List[int] = []
    for f, idxs in enumerate(fold_indices):
        if f == val_fold:
            continue
        train_indices.extend(idxs)
    return SplitResult(train_indices=sorted(train_indices), val_indices=sorted(val_indices))

