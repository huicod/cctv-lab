from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ClassBalancedFocalLoss(nn.Module):
    """
    Class-Balanced Focal Loss (from videopipe-icpr-top2 / Cui et al., 2019).

    Combines:
    1. Class-balanced re-weighting: w_i = (1 - beta) / (1 - beta^n_i)
    2. Focal loss modulation: (1 - p_t)^gamma

    Args:
        samples_per_cls: List[int] of sample counts for each class.
        beta: Balancing hyperparameter (default 0.999).
        gamma: Focal loss focusing parameter (default 0.5, as used by top-2).
        loss_weight: Overall loss scaling factor.
    """

    def __init__(
        self,
        samples_per_cls: list | None = None,
        beta: float = 0.999,
        gamma: float = 0.5,
        loss_weight: float = 1.0,
    ) -> None:
        super().__init__()
        self.beta = beta
        self.gamma = gamma
        self.loss_weight = loss_weight

        if samples_per_cls is not None:
            self.register_buffer(
                "class_weights",
                self._compute_weights(samples_per_cls, beta),
            )
        else:
            self.class_weights = None

    @staticmethod
    def _compute_weights(samples_per_cls: list, beta: float) -> torch.Tensor:
        effective_num = 1.0 - torch.pow(torch.tensor(beta), torch.tensor(samples_per_cls, dtype=torch.float32))
        weights = (1.0 - beta) / effective_num.clamp(min=1e-8)
        # Normalize so that sum = num_classes
        weights = weights / weights.sum() * len(samples_per_cls)
        return weights

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Args:
            logits: [B, C] raw logits
            target: [B, C] multi-hot labels (0 or 1)
        """
        bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")

        # Focal modulation
        prob = torch.sigmoid(logits)
        pt = target * prob + (1.0 - target) * (1.0 - prob)
        focal = (1.0 - pt).pow(self.gamma)

        loss = focal * bce

        # Apply class-balanced weights
        if self.class_weights is not None:
            w = self.class_weights.to(loss.device)
            loss = loss * w.unsqueeze(0)

        return loss.mean() * self.loss_weight
