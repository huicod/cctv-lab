from __future__ import annotations

import torch
import torch.nn as nn


class MLDecoder(nn.Module):
    """
    ML-Decoder: Cross-Attention head designed for multi-label classification.

    Uses learnable class-specific query embeddings that attend to backbone features
    via a Transformer decoder. Each query independently produces a logit for its class.

    Reference: Ridnik et al., "ML-Decoder: Scalable and Versatile Classification Head", 2021.
    """

    def __init__(
        self,
        num_classes: int = 17,
        feat_dim: int = 1024,
        num_heads: int = 8,
        num_layers: int = 2,
        hidden_dim: int = 512,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.query_embed = nn.Embedding(num_classes, hidden_dim)
        self.input_proj = nn.Linear(feat_dim, hidden_dim)
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            batch_first=True,
        )
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_layers)
        self.fc = nn.Linear(hidden_dim, 1)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """
        Args:
            features: [B, D] global feature from backbone (or [B, N, D] patch features).

        Returns:
            logits: [B, num_classes]
        """
        if features.dim() == 2:
            features = features.unsqueeze(1)  # [B, 1, D]
        features = self.input_proj(features)  # [B, N, hidden_dim]
        queries = self.query_embed.weight.unsqueeze(0).expand(
            features.size(0), -1, -1
        )  # [B, num_classes, hidden_dim]
        decoded = self.decoder(queries, features)  # [B, num_classes, hidden_dim]
        logits = self.fc(decoded).squeeze(-1)  # [B, num_classes]
        return logits
