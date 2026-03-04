from __future__ import annotations

from typing import Any, Dict

import torch
import torch.nn as nn

from src.losses.asl import AsymmetricLoss
from src.losses.cb_focal import ClassBalancedFocalLoss
from src.losses.focal_bce import FocalBCELoss


def build_loss(cfg: Dict[str, Any]) -> nn.Module:
    name = str(cfg.get("name", "asl")).lower()
    if name == "asl":
        return AsymmetricLoss(
            gamma_neg=float(cfg.get("gamma_neg", 4.0)),
            gamma_pos=float(cfg.get("gamma_pos", 1.0)),
            clip=float(cfg.get("clip", 0.05)),
        )
    if name == "focal_bce":
        return FocalBCELoss(gamma=float(cfg.get("gamma", 2.0)), alpha=float(cfg.get("alpha", 0.25)))
    if name == "cb_focal":
        return ClassBalancedFocalLoss(
            samples_per_cls=cfg.get("samples_per_cls"),
            beta=float(cfg.get("beta", 0.999)),
            gamma=float(cfg.get("gamma", 0.5)),
            loss_weight=float(cfg.get("loss_weight", 1.0)),
        )
    if name == "bce":
        pos_weight = cfg.get("pos_weight")
        if pos_weight is not None:
            pos_weight = torch.tensor(pos_weight, dtype=torch.float32)
            return nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        return nn.BCEWithLogitsLoss()
    raise ValueError(f"Unsupported loss: {name}")

