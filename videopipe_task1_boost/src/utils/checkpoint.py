from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import torch


def save_checkpoint(
    path: str | Path,
    model_state: Dict[str, Any],
    optimizer_state: Dict[str, Any] | None,
    scheduler_state: Dict[str, Any] | None,
    epoch: int,
    best_metric: float,
    extra: Dict[str, Any] | None = None,
) -> None:
    ckpt = {
        "model": model_state,
        "optimizer": optimizer_state,
        "scheduler": scheduler_state,
        "epoch": epoch,
        "best_metric": best_metric,
        "extra": extra or {},
    }
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    torch.save(ckpt, p)


def load_checkpoint(path: str | Path, map_location: str = "cpu") -> Dict[str, Any]:
    return torch.load(path, map_location=map_location, weights_only=True)

