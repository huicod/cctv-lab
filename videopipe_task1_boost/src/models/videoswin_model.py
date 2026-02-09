from __future__ import annotations

from typing import Any, Dict

import torch
import torch.nn as nn

from src.models.backbones import create_videoswin_model


class VideoSwinClassifier(nn.Module):
    def __init__(self, num_classes: int, cfg: Dict[str, Any]) -> None:
        super().__init__()
        backbone_cfg = cfg.get("backbone", {})
        self.model = create_videoswin_model(
            name=backbone_cfg.get("name", "swin3d_s"),
            num_classes=num_classes,
            pretrained=bool(backbone_cfg.get("pretrained", True)),
            dropout=float(backbone_cfg.get("dropout", 0.3)),
        )

    def forward(self, clip: torch.Tensor) -> Dict[str, torch.Tensor]:
        logits = self.model(clip)
        return {"logits": logits}

