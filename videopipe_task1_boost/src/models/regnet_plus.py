from __future__ import annotations

import torch.nn as nn
import timm


def _replace_relu_with_leakyrelu(module: nn.Module, negative_slope: float) -> None:
    for name, child in list(module.named_children()):
        if isinstance(child, nn.ReLU):
            setattr(module, name, nn.LeakyReLU(negative_slope=negative_slope, inplace=True))
        else:
            _replace_relu_with_leakyrelu(child, negative_slope)


def _inject_dropout_after_se(module: nn.Module, dropout_p: float) -> None:
    for name, child in list(module.named_children()):
        cname = child.__class__.__name__.lower()
        if "squeezeexcite" in cname or cname in {"semodule", "se"}:
            setattr(module, name, nn.Sequential(child, nn.Dropout2d(p=dropout_p)))
        else:
            _inject_dropout_after_se(child, dropout_p)


class RegNetPlusBackbone(nn.Module):
    """
    RegNet+ pragmatic implementation for leaderboard mode:
    - Uses timm RegNet weights for stability.
    - Optional LeakyReLU replacement.
    - Optional SE-branch dropout injection.
    """

    def __init__(
        self,
        model_name: str = "regnety_016",
        pretrained: bool = True,
        plus_mode: str = "aggressive",
        leaky_relu_slope: float = 0.1,
        se_dropout: float = 0.1,
        drop_path_rate: float = 0.1,
    ) -> None:
        super().__init__()
        self.model = timm.create_model(
            model_name,
            pretrained=pretrained,
            num_classes=0,
            global_pool="avg",
            drop_path_rate=drop_path_rate,
        )
        self.num_features = int(getattr(self.model, "num_features"))
        mode = plus_mode.lower()
        if mode in {"aggressive", "full"}:
            _replace_relu_with_leakyrelu(self.model, leaky_relu_slope)
            _inject_dropout_after_se(self.model, se_dropout)
        elif mode in {"lite", "none"}:
            pass
        else:
            raise ValueError(f"Unknown plus_mode: {plus_mode}")

    def forward(self, x):
        return self.model(x)

