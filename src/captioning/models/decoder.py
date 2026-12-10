"""LSTM decoder with optional Bahdanau attention."""

from __future__ import annotations

import torch
from torch import nn

from captioning.models.attention import BahdanauAttention


class Decoder(nn.Module):
    """Word-by-word decoder over projected image regions."""

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 256,
        hidden_dim: int = 512,
        attention_dim: int = 512,
        dropout: float = 0.5,
        use_attention: bool = True,
    ) -> None:
        super().__init__()
        self.use_attention = use_attention
        self.embed = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.attention = BahdanauAttention(hidden_dim, attention_dim) if use_attention else None
        self.init_h = nn.Linear(hidden_dim, hidden_dim)
        self.init_c = nn.Linear(hidden_dim, hidden_dim)
        self.lstm = nn.LSTMCell(embed_dim + hidden_dim, hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim, vocab_size)

    def init_hidden(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """features: [B, S, H] -> (h, c) each [B, H]."""
        pooled = features.mean(dim=1)
        return torch.tanh(self.init_h(pooled)), torch.tanh(self.init_c(pooled))

    def _context(
        self, hidden: torch.Tensor, features: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if self.attention is None:
            return features.mean(dim=1), None
        return self.attention(hidden, features)

    def forward(
        self, features: torch.Tensor, captions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Teacher-forced forward pass.

        features: [B, S, H]; captions: [B, L] input tokens (without the final target).
        Returns logits [B, L, vocab] and attention weights [B, L, S] (or None).
        """
        hidden, cell = self.init_hidden(features)
        embedded = self.dropout(self.embed(captions))
        logits: list[torch.Tensor] = []
        attentions: list[torch.Tensor] = []

        for step in range(captions.size(1)):
            context, weights = self._context(hidden, features)
            hidden, cell = self.lstm(torch.cat([embedded[:, step], context], dim=1), (hidden, cell))
            logits.append(self.fc(self.dropout(hidden)))
            if weights is not None:
                attentions.append(weights)

        stacked_logits = torch.stack(logits, dim=1)
        stacked_attention = torch.stack(attentions, dim=1) if attentions else None
        return stacked_logits, stacked_attention

    def step(
        self, word: torch.Tensor, features: torch.Tensor, hidden: torch.Tensor, cell: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """One decoding step. word: [B, 1]."""
        embedded = self.embed(word.squeeze(1))
        context, weights = self._context(hidden, features)
        hidden, cell = self.lstm(torch.cat([embedded, context], dim=1), (hidden, cell))
        return self.fc(self.dropout(hidden)), hidden, cell, weights
