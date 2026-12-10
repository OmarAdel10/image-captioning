"""Central configuration for data, model, and training."""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def get_device(preference: str = "auto") -> torch.device:
    """Resolve the compute device: CUDA when available, otherwise CPU."""
    if preference == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(preference)


def set_seed(seed: int = 42) -> None:
    """Seed Python, NumPy, and Torch for reproducible runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@dataclass(frozen=True)
class Config:
    # Paths
    project_root: Path = PROJECT_ROOT
    data_dir: Path = PROJECT_ROOT / "data" / "flickr8k"
    images_dir: Path = PROJECT_ROOT / "data" / "flickr8k" / "images"
    text_dir: Path = PROJECT_ROOT / "data" / "flickr8k" / "text"
    artifacts_dir: Path = PROJECT_ROOT / "artifacts"
    features_dir: Path = PROJECT_ROOT / "artifacts" / "features"
    checkpoints_dir: Path = PROJECT_ROOT / "artifacts" / "checkpoints"
    reports_dir: Path = PROJECT_ROOT / "artifacts" / "reports"

    # Data
    image_size: int = 224
    max_caption_len: int = 20
    min_word_freq: int = 5
    feature_dim: int = 2048
    feature_grid: int = 7

    # Model
    embed_dim: int = 256
    hidden_dim: int = 512
    attention_dim: int = 512
    dropout: float = 0.5

    # Training
    seed: int = 42
    batch_size: int = 64
    num_workers: int = 2
    epochs: int = 15
    lr: float = 3e-4
    weight_decay: float = 1e-5
    grad_clip: float = 5.0
    patience: int = 3
    lr_factor: float = 0.5
    lr_patience: int = 1

    # Inference
    beam_size: int = 3
    max_decode_len: int = 25

    @property
    def vocab_path(self) -> Path:
        return self.checkpoints_dir / "vocab.json"

    @property
    def splits_path(self) -> Path:
        return self.data_dir / "splits.json"

    @property
    def captions_path(self) -> Path:
        return self.data_dir / "captions.json"

    @property
    def stats_path(self) -> Path:
        return self.data_dir / "stats.json"

    def checkpoint_path(self, model: str) -> Path:
        return self.checkpoints_dir / f"{model}.pt"

    def history_path(self, model: str) -> Path:
        return self.reports_dir / f"history_{model}.json"

    def metrics_path(self, model: str) -> Path:
        return self.reports_dir / f"metrics_{model}.json"

    def predictions_path(self, model: str) -> Path:
        return self.reports_dir / f"predictions_{model}.json"


DEFAULT_CONFIG = Config()
