"""Dataset statistics for the report and the Streamlit dashboard."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np

from captioning.data.tokenizer import Tokenizer, clean_caption


def build_dataset_stats(
    splits: dict[str, list[str]],
    captions: dict[str, list[str]],
    tokenizer: Tokenizer,
    features_dir: Path | None = None,
) -> dict:
    counts: Counter[str] = Counter()
    lengths: list[int] = []
    for image_id in splits["train"]:
        for caption in captions.get(image_id, []):
            words = clean_caption(caption).split()
            counts.update(words)
            lengths.append(len(words))

    lengths_array = np.array(lengths) if lengths else np.array([0])
    stats = {
        "splits": {name: len(ids) for name, ids in splits.items()},
        "captions": {
            "train_pairs": sum(len(captions.get(image_id, [])) for image_id in splits["train"]),
            "val_pairs": sum(len(captions.get(image_id, [])) for image_id in splits["val"]),
            "test_pairs": sum(len(captions.get(image_id, [])) for image_id in splits["test"]),
        },
        "vocabulary": {
            "size": tokenizer.vocab_size,
            "min_word_freq": 5,
            "most_common": counts.most_common(20),
        },
        "caption_length": {
            "mean": float(lengths_array.mean()),
            "median": float(np.median(lengths_array)),
            "max": int(lengths_array.max()),
            "p95": float(np.percentile(lengths_array, 95)),
        },
        "feature_cache": {},
    }
    if features_dir is not None and features_dir.exists():
        files = list(features_dir.glob("*.npy"))
        stats["feature_cache"] = {
            "count": len(files),
            "size_mb": round(sum(path.stat().st_size for path in files) / 1e6, 1),
        }
    return stats


def save_stats(stats: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(stats, indent=2), encoding="utf-8")
