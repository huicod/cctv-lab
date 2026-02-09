from __future__ import annotations

from typing import Tuple

import timm
import torch.nn as nn


def create_image_backbone(
    name: str,
    pretrained: bool = True,
    drop_path_rate: float = 0.0,
) -> Tuple[nn.Module, int]:
    model = timm.create_model(
        name,
        pretrained=pretrained,
        num_classes=0,
        global_pool="avg",
        drop_path_rate=drop_path_rate,
    )
    dim = int(getattr(model, "num_features"))
    return model, dim


def create_videoswin_model(name: str, num_classes: int, pretrained: bool = True, dropout: float = 0.3) -> nn.Module:
    from torchvision.models.video import swin3d_b, swin3d_s, swin3d_t

    fn_map = {
        "swin3d_t": swin3d_t,
        "swin3d_s": swin3d_s,
        "swin3d_b": swin3d_b,
    }
    if name not in fn_map:
        raise ValueError(f"Unsupported video swin model: {name}")

    fn = fn_map[name]
    try:
        if pretrained:
            # torchvision API supports `weights="DEFAULT"` in recent versions.
            model = fn(weights="DEFAULT")
        else:
            model = fn(weights=None)
    except Exception:
        # fallback for older torchvision
        model = fn(pretrained=pretrained)

    if not hasattr(model, "head"):
        raise RuntimeError("Expected torchvision video swin model to expose `head`.")
    in_features = model.head.in_features
    model.head = nn.Sequential(
        nn.Dropout(p=dropout),
        nn.Linear(in_features, num_classes),
    )
    return model

