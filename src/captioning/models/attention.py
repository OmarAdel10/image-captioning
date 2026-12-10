"""Bahdanau additive attention over spatial image regions."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class BahdanauAttention(nn.Module):
    """Scores every image region against the current decoder hidden state."""

    def __init__(self, hidden_dim: int, attention_dim: int) -> None:
        super().__init__()
        self.query = nn.Linear(hidden_dim, attention_dim, bias=False)
        self.key = nn.Linear(hidden_dim, attention_dim)
        self.score = nn.Linear(attention_dim, 1, bias=False)

    def forward(
        self, hidden: torch.Tensor, features: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """hidden: [B, H], features: [B, S, H] -> context [B, H], weights [B, S]."""
        query = self.query(hidden).unsqueeze(1)
        keys = self.key(features)
        scores = self.score(torch.tanh(query + keys)).squeeze(-1)
        weights = F.softmax(scores, dim=1)
        context = torch.bmm(weights.unsqueeze(1), features).squeeze(1)
        return context, weights
