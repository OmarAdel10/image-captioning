"""Checkpoint loading shared by evaluation and the Streamlit app."""

from __future__ import annotations

from pathlib import Path

import torch

from captioning.config import Config, get_device
from captioning.data.tokenizer import Tokenizer
from captioning.models.captioner import CaptionModel


def load_checkpoint(
    path: Path, device: torch.device | None = None
) -> tuple[CaptionModel, Tokenizer, dict]:
    device = device or get_device()
    payload = torch.load(path, map_location=device, weights_only=False)
    tokenizer = Tokenizer(payload["vocab"])
    model = CaptionModel(Config(), tokenizer.vocab_size, payload["use_attention"])
    model.load_state_dict(payload["model_state"])
    model.to(device)
    model.eval()
    return model, tokenizer, payload
