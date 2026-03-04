from __future__ import annotations

from typing import Any, Dict

import torch
import torch.nn as nn

from src.models.backbones import create_image_backbone
from src.models.heads import MLPHead
from src.models.mil import build_mil_pooling
from src.models.regnet_plus import RegNetPlusBackbone


class SuperImageMILClassifier(nn.Module):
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
            # generic backbone via timm (supports DINOv2, ConvNeXt-V2, TResNet, etc.)
            self.backbone, feat_dim = create_image_backbone(
                name=backbone_cfg.get("name", "convnext_small"),
                pretrained=pretrained,
                drop_path_rate=drop_path_rate,
            )
            # Freeze backbone if requested (e.g. DINOv2 frozen + trainable head)
            if backbone_cfg.get("freeze", False):
                for p in self.backbone.parameters():
                    p.requires_grad = False

        mil_cfg = cfg.get("mil", {})
        self.pool = build_mil_pooling(
            name=mil_cfg.get("type", "attention"),
            feat_dim=feat_dim,
            hidden_dim=int(mil_cfg.get("hidden_dim", 256)),
            dropout=float(mil_cfg.get("dropout", 0.1)),
        )

        head_cfg = cfg.get("head", {})
        head_type = str(head_cfg.get("type", "mlp")).lower()

        if head_type == "mldecoder":
            from src.models.mldecoder import MLDecoder
            self.head = MLDecoder(
                num_classes=num_classes,
                feat_dim=feat_dim,
                num_heads=int(head_cfg.get("num_heads", 8)),
                num_layers=int(head_cfg.get("num_layers", 2)),
                hidden_dim=int(head_cfg.get("hidden_dim", 512)),
                dropout=float(head_cfg.get("dropout", 0.1)),
            )
        else:
            # Default MLP head
            self.head = MLPHead(
                in_dim=feat_dim,
                out_dim=num_classes,
                hidden_dim=int(head_cfg.get("hidden_dim", 1024)),
                dropout=float(head_cfg.get("dropout", 0.5)),
                leaky_relu_slope=float(head_cfg.get("leaky_relu_slope", 0.1)),
            )

        self.head_type = head_type
        self.enable_instance_logits = bool(cfg.get("enable_instance_logits", False))

    def forward(self, images: torch.Tensor, mask: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        images: [B, M, C, H, W]
        mask: [B, M] bool
        """
        b, m, c, h, w = images.shape
        x = images.reshape(b * m, c, h, w)
        inst_feat = self.backbone(x)  # [B*M, D]
        inst_feat = inst_feat.view(b, m, -1)

        video_feat = self.pool(inst_feat, mask=mask)
        logits = self.head(video_feat)
        out = {
            "logits": logits,
            "video_feat": video_feat,
            "instance_feat": inst_feat,
        }

        if self.enable_instance_logits and self.head_type != "mldecoder":
            inst_logits = self.head(inst_feat.reshape(b * m, -1)).reshape(b, m, -1)
            out["instance_logits"] = inst_logits
        return out

