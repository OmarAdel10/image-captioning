"""Full captioning model: encoder, optional attention, decoder, and search."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from captioning.config import Config
from captioning.data.tokenizer import Tokenizer
from captioning.inference.beam_search import beam_search
from captioning.models.decoder import Decoder
from captioning.models.encoder import Encoder


class CaptionModel(nn.Module):
    """CNN encoder + LSTM decoder, with or without spatial attention."""

    def __init__(self, config: Config, vocab_size: int, use_attention: bool = True) -> None:
        super().__init__()
        self.use_attention = use_attention
        self.encoder = Encoder(config.feature_dim, config.hidden_dim)
        self.decoder = Decoder(
            vocab_size=vocab_size,
            embed_dim=config.embed_dim,
            hidden_dim=config.hidden_dim,
            attention_dim=config.attention_dim,
            dropout=config.dropout,
            use_attention=use_attention,
        )

    def forward(
        self, features: torch.Tensor, captions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        projected = self.encode(features)
        return self.decoder(projected, captions)

    def encode(self, features: torch.Tensor) -> torch.Tensor:
        projected = self.encoder(features)
        if not self.use_attention:
            projected = projected.mean(dim=1, keepdim=True)
        return projected

    @torch.no_grad()
    def generate(
        self,
        features: torch.Tensor,
        tokenizer: Tokenizer,
        beam_size: int = 3,
        max_len: int = 25,
    ) -> dict:
        """Generate a caption. features: [1, 2048, H, W]."""
        self.eval()
        projected = self.encode(features)
        if beam_size > 1:
            result = beam_search(
                self.decoder,
                projected,
                tokenizer.start_idx,
                tokenizer.end_idx,
                beam_size=beam_size,
                max_len=max_len,
            )
            token_ids = result["token_ids"]
            attention = result["attention"]
            score = result["score"]
            beams = result.get("beams", [])
        else:
            token_ids, attention, score = self._greedy(
                projected, tokenizer.start_idx, tokenizer.end_idx, max_len
            )
            beams = [{"token_ids": token_ids, "score": score}]

        attention_array = np.stack(attention) if attention else None
        return {
            "caption": tokenizer.decode(token_ids),
            "token_ids": token_ids,
            "score": float(score),
            "attention": attention_array,
            "beams": [
                {
                    "caption": tokenizer.decode(beam["token_ids"]),
                    "score": float(beam["score"]),
                }
                for beam in beams
            ],
        }

    def _greedy(
        self,
        features: torch.Tensor,
        start_idx: int,
        end_idx: int,
        max_len: int,
    ) -> tuple[list[int], list[np.ndarray], float]:
        hidden, cell = self.decoder.init_hidden(features)
        token_ids = [start_idx]
        attention: list[np.ndarray] = []
        score = 0.0
        for _ in range(max_len):
            word = torch.tensor([[token_ids[-1]]], device=features.device)
            logits, hidden, cell, weights = self.decoder.step(word, features, hidden, cell)
            log_probs = F.log_softmax(logits, dim=-1)
            best_score, best_token = log_probs.max(dim=-1)
            token = int(best_token.item())
            token_ids.append(token)
            score += float(best_score.item())
            if weights is not None:
                attention.append(weights[0].cpu().numpy())
            if token == end_idx:
                break
        return token_ids, attention, score
