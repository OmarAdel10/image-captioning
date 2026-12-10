"""Projection of CNN feature maps into the decoder's hidden space."""

from __future__ import annotations

import torch
from torch import nn


class Encoder(nn.Module):
    """Linear projection from 2048-D regions to `hidden_dim`-D tokens."""

    def __init__(self, feature_dim: int = 2048, hidden_dim: int = 512) -> None:
        super().__init__()
        self.proj = nn.Linear(feature_dim, hidden_dim)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """features: [B, 2048, H, W] -> [B, H*W, hidden_dim]."""
        batch, channels, _, _ = features.shape
        tokens = features.flatten(2).transpose(1, 2)
        return torch.relu(self.proj(tokens))
