"""Cache ResNet50 features for every image in the splits."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from captioning.config import Config, get_device  # noqa: E402
from captioning.data.features import extract_features  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    config = Config()
    splits = json.loads(config.splits_path.read_text(encoding="utf-8"))
    image_ids = splits["train"] + splits["val"] + splits["test"]
    meta = extract_features(
        image_ids,
        config.images_dir,
        config.features_dir,
        get_device(args.device),
        image_size=config.image_size,
        batch_size=args.batch_size,
        limit=args.limit,
        overwrite=args.overwrite,
    )
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
