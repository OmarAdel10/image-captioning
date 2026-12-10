"""High-level single-image captioning used by the Streamlit app."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from captioning.config import Config, get_device
from captioning.data.features import build_feature_extractor, build_transform
from captioning.data.tokenizer import END_TOKEN, PAD_TOKEN, START_TOKEN, Tokenizer
from captioning.inference.checkpoint import load_checkpoint
from captioning.models.captioner import CaptionModel


class CaptionPredictor:
    def __init__(
        self,
        model: CaptionModel,
        tokenizer: Tokenizer,
        device: torch.device,
        image_size: int = 224,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.transform = build_transform(image_size)
        self.backbone = build_feature_extractor(device)

    @classmethod
    def from_checkpoint(cls, path: Path, device: torch.device | None = None) -> CaptionPredictor:
        device = device or get_device()
        model, tokenizer, _ = load_checkpoint(path, device)
        return cls(model, tokenizer, device)

    @torch.inference_mode()
    def image_features(self, image: Image.Image) -> torch.Tensor:
        tensor = self.transform(image.convert("RGB")).unsqueeze(0).to(self.device)
        return self.backbone(tensor)[0].cpu()

    def predict(self, image: Image.Image, beam_size: int = 3) -> dict:
        start = time.perf_counter()
        feature = self.image_features(image)
        feature_ms = (time.perf_counter() - start) * 1000
        result = self.predict_from_features(feature, beam_size)
        result["feature_ms"] = round(feature_ms, 1)
        result["latency_ms"] = round((time.perf_counter() - start) * 1000, 1)
        return result

    def predict_from_features(self, feature: torch.Tensor, beam_size: int = 3) -> dict:
        features = feature.unsqueeze(0).to(self.device)
        result = self.model.generate(
            features,
            self.tokenizer,
            beam_size=beam_size,
            max_len=Config().max_decode_len,
        )
        token_ids = result["token_ids"]
        generated = token_ids[1:]
        words = [
            self.tokenizer.idx2word.get(token, "<unk>")
            for token in generated
            if self.tokenizer.idx2word.get(token) not in (END_TOKEN, PAD_TOKEN, START_TOKEN)
        ]
        attention = result["attention"]
        if attention is not None:
            attention = np.asarray(attention)[: len(words)]
        return {
            "caption": result["caption"],
            "words": words,
            "token_ids": token_ids,
            "attention": attention,
            "score": result["score"],
            "beams": result.get("beams", []),
            "latency_ms": 0.0,
        }
