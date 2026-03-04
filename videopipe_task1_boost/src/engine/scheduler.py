from __future__ import annotations

from typing import Any, Dict

import torch


def build_scheduler(optimizer: torch.optim.Optimizer, cfg: Dict[str, Any], steps_per_epoch: int):
    name = str(cfg.get("name", "cosine")).lower()
    epochs = int(cfg.get("epochs", 40))

    # --- OneCycle scheduler (冠军方案, +0.5 mAP) ---
    if name == "onecycle":
        max_lr = float(cfg.get("max_lr", 1e-3))
        pct_start = float(cfg.get("pct_start", 0.1))
        return torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=max_lr,
            steps_per_epoch=steps_per_epoch,
            epochs=epochs,
            pct_start=pct_start,
        )

    # --- Cosine with linear warmup (原有逻辑) ---
    warmup_epochs = float(cfg.get("warmup_epochs", 2.0))
    warmup_steps = int(warmup_epochs * steps_per_epoch)
    total_steps = max(1, epochs * steps_per_epoch)
    min_lr_scale = float(cfg.get("min_lr_scale", 0.01))

    if name != "cosine":
        return None

    def lr_lambda(step: int) -> float:
        if step < warmup_steps and warmup_steps > 0:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        cosine = 0.5 * (1.0 + torch.cos(torch.tensor(progress * 3.141592653589793)).item())
        return min_lr_scale + (1.0 - min_lr_scale) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)

