from __future__ import annotations

from typing import Any, Dict

import torch
import torch.nn as nn

from src.models.backbones import create_image_backbone
from src.models.heads import MLPHead
from src.models.regnet_plus import RegNetPlusBackbone


class ImageClassifier(nn.Module):
    """
    Image multi-label classifier for Sewer-ML pretraining.
    """

    def __init__(self, num_classes: int, cfg: Dict[str, Any]) -> None:
        super().__init__()
        backbone_cfg = cfg.get("backbone", {})
        btype = backbone_cfg.get("type", "regnet_plus")
        pretrained = bool(backbone_cfg.get("pretrained", True))
        drop_path_rate = float(backbone_cfg.get("drop_path_rate", 0.1))

        if btype == "regnet_plus":
            self.backbone = RegNetPlusBackbone(
                model_name=backbone_cfg.get("name", "regnety_016"),
                pretrained=pretrained,
                plus_mode=backbone_cfg.get("plus_mode", "aggressive"),
                leaky_relu_slope=float(backbone_cfg.get("leaky_relu_slope", 0.1)),
                se_dropout=float(backbone_cfg.get("se_dropout", 0.1)),
                drop_path_rate=drop_path_rate,
            )
            feat_dim = self.backbone.num_features
        else:
            self.backbone, feat_dim = create_image_backbone(
                name=backbone_cfg.get("name", "convnext_small"),
                pretrained=pretrained,
                drop_path_rate=drop_path_rate,
            )

        head_cfg = cfg.get("head", {})
        self.head = MLPHead(
            in_dim=feat_dim,
            out_dim=num_classes,
            hidden_dim=int(head_cfg.get("hidden_dim", 1024)),
            dropout=float(head_cfg.get("dropout", 0.5)),
            leaky_relu_slope=float(head_cfg.get("leaky_relu_slope", 0.1)),
        )

    def forward(self, image: torch.Tensor) -> Dict[str, torch.Tensor]:
        feat = self.backbone(image)
        logits = self.head(feat)
        return {"logits": logits, "feat": feat}

