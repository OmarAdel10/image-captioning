"""Beam search for a single image."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch
from torch.nn import functional as F


@dataclass
class _Beam:
    score: float
    token_ids: list[int]
    hidden: torch.Tensor
    cell: torch.Tensor
    attention: list[np.ndarray] = field(default_factory=list)


def _length_penalty(beam: _Beam) -> float:
    return beam.score / max(len(beam.token_ids) - 1, 1) ** 0.7


@torch.no_grad()
def beam_search(
    decoder,
    features: torch.Tensor,
    start_idx: int,
    end_idx: int,
    beam_size: int = 3,
    max_len: int = 25,
) -> dict:
    """Return the best sequence, its score, and per-token attention maps."""
    hidden, cell = decoder.init_hidden(features)
    beams = [_Beam(0.0, [start_idx], hidden, cell)]
    completed: list[_Beam] = []

    for _ in range(max_len):
        active: list[_Beam] = []
        for beam in beams:
            if beam.token_ids[-1] == end_idx:
                completed.append(beam)
            else:
                active.append(beam)
        if not active:
            break

        candidates: list[_Beam] = []
        for beam in active:
            word = torch.tensor([[beam.token_ids[-1]]], device=features.device)
            logits, next_h, next_c, weights = decoder.step(word, features, beam.hidden, beam.cell)
            log_probs = F.log_softmax(logits, dim=-1)[0]
            top_scores, top_tokens = torch.topk(log_probs, k=beam_size)
            for token_score, token in zip(top_scores.tolist(), top_tokens.tolist(), strict=True):
                attention = list(beam.attention)
                if weights is not None:
                    attention.append(weights[0].cpu().numpy().copy())
                candidates.append(
                    _Beam(
                        beam.score + float(token_score),
                        [*beam.token_ids, int(token)],
                        next_h,
                        next_c,
                        attention,
                    )
                )
        candidates.sort(key=_length_penalty, reverse=True)
        beams = candidates[:beam_size]
        if all(beam.token_ids[-1] == end_idx for beam in beams):
            completed.extend(beams)
            break

    completed.extend(beams)
    completed.sort(key=_length_penalty, reverse=True)
    best = completed[0]
    return {
        "token_ids": best.token_ids,
        "score": best.score,
        "attention": best.attention,
        "beams": [
            {"token_ids": beam.token_ids, "score": beam.score} for beam in completed[:beam_size]
        ],
    }
