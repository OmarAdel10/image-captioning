"""Download Flickr8k, build splits, vocabulary, and dataset stats."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from captioning.config import Config  # noqa: E402
from captioning.data.download import prepare_dataset  # noqa: E402
from captioning.data.split import build_splits  # noqa: E402
from captioning.data.stats import build_dataset_stats, save_stats  # noqa: E402
from captioning.data.tokenizer import Tokenizer  # noqa: E402


def main() -> None:
    config = Config()
    prepare_dataset(config.data_dir)
    splits = build_splits(
        config.text_dir,
        config.images_dir,
        config.splits_path,
        config.captions_path,
    )
    captions = json.loads(config.captions_path.read_text(encoding="utf-8"))
    train_captions = [
        caption for image_id in splits["train"] for caption in captions.get(image_id, [])
    ]
    tokenizer = Tokenizer.build(train_captions, min_freq=config.min_word_freq)
    tokenizer.save(config.vocab_path)
    stats = build_dataset_stats(splits, captions, tokenizer, config.features_dir)
    save_stats(stats, config.stats_path)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
