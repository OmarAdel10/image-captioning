"""Dataset over precomputed CNN features and tokenized captions."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from captioning.data.tokenizer import Tokenizer


class CaptionDataset(Dataset):
    """One sample per (image, caption) pair."""

    def __init__(
        self,
        image_ids: list[str],
        captions: dict[str, list[str]],
        tokenizer: Tokenizer,
        features_dir: Path,
        max_len: int = 20,
        limit: int | None = None,
    ) -> None:
        self.tokenizer = tokenizer
        self.features_dir = Path(features_dir)
        self.max_len = max_len
        self.samples: list[tuple[str, str]] = []
        for image_id in image_ids:
            if image_id not in captions:
                continue
            for caption in captions[image_id]:
                self.samples.append((image_id, caption))
        if limit is not None:
            self.samples = self.samples[:limit]
        if not self.samples:
            raise ValueError("CaptionDataset is empty; check splits, captions, and features")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        image_id, caption = self.samples[index]
        feature_path = self.features_dir / f"{image_id}.npy"
        feature = torch.from_numpy(np.load(feature_path)).float()
        token_ids = torch.tensor(
            self.tokenizer.encode(caption, self.max_len), dtype=torch.long
        )
        return feature, token_ids


def collate_captions(
    batch: list[tuple[torch.Tensor, torch.Tensor]],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    features = torch.stack([item[0] for item in batch])
    sequences = [item[1] for item in batch]
    lengths = torch.tensor([len(sequence) for sequence in sequences], dtype=torch.long)
    padded = torch.zeros(len(batch), int(lengths.max()), dtype=torch.long)
    for row, sequence in enumerate(sequences):
        padded[row, : len(sequence)] = sequence
    return features, padded, lengths
