from __future__ import annotations

import torch
import torch.nn as nn


def masked_fill_neg_inf(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return x.masked_fill(~mask, torch.finfo(x.dtype).min)


class MeanMIL(nn.Module):
    def forward(self, feats: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # feats: [B, M, D], mask: [B, M]
        m = mask.float().unsqueeze(-1)
        s = (feats * m).sum(dim=1)
        d = m.sum(dim=1).clamp(min=1.0)
        return s / d


class MaxMIL(nn.Module):
    def forward(self, feats: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        m = mask.unsqueeze(-1).expand_as(feats)
        feats = masked_fill_neg_inf(feats, m)
        return feats.max(dim=1).values


class AttentionMIL(nn.Module):
    def __init__(self, feat_dim: int, hidden_dim: int = 256, dropout: float = 0.1) -> None:
        super().__init__()
        self.attn = nn.Sequential(
            nn.Linear(feat_dim, hidden_dim),
            nn.Tanh(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, feats: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # feats: [B, M, D], mask: [B, M]
        score = self.attn(feats).squeeze(-1)
        # Use -1e4 instead of -1e9 to avoid FP16 overflow
        score = score.masked_fill(~mask, -1e4)
        w = torch.softmax(score, dim=1).unsqueeze(-1)
        return (feats * w).sum(dim=1)


def build_mil_pooling(name: str, feat_dim: int, hidden_dim: int = 256, dropout: float = 0.1) -> nn.Module:
    name = name.lower()
    if name == "mean":
        return MeanMIL()
    if name == "max":
        return MaxMIL()
    if name in {"attn", "attention"}:
        return AttentionMIL(feat_dim=feat_dim, hidden_dim=hidden_dim, dropout=dropout)
    raise ValueError(f"Unsupported MIL pooling: {name}")

