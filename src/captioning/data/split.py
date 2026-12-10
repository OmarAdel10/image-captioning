"""Parse Flickr8k captions and build train/val/test splits."""

from __future__ import annotations

import json
import re
from pathlib import Path

CAPTION_PATTERN = re.compile(r"^(?P<image>[^#]+)#(?P<index>\d+)\s+(?P<caption>.+)$")
SPLIT_FILES = {
    "train": "Flickr_8k.trainImages.txt",
    "val": "Flickr_8k.devImages.txt",
    "test": "Flickr_8k.testImages.txt",
}


def load_captions(token_file: Path) -> dict[str, list[str]]:
    """Read Flickr8k.token.txt into {image_id: [captions]}."""
    captions: dict[str, list[str]] = {}
    for line in token_file.read_text(encoding="utf-8").splitlines():
        match = CAPTION_PATTERN.match(line.strip())
        if not match:
            continue
        image = match.group("image").strip()
        captions.setdefault(image, []).append(match.group("caption").strip())
    return captions


def load_image_list(path: Path) -> list[str]:
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def build_splits(
    text_dir: Path,
    images_dir: Path,
    output_path: Path,
    captions_path: Path | None = None,
) -> dict[str, list[str]]:
    """Build splits, keeping only images that exist on disk and have captions."""
    captions = load_captions(text_dir / "Flickr8k.token.txt")
    available = {path.name for path in images_dir.glob("*.jpg")}

    splits: dict[str, list[str]] = {}
    for split, filename in SPLIT_FILES.items():
        ids = load_image_list(text_dir / filename)
        kept = [image for image in ids if image in available and image in captions]
        splits[split] = kept
        print(f"{split}: {len(kept)} / {len(ids)} images")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(splits, indent=2), encoding="utf-8")
    if captions_path is not None:
        filtered = {image: captions[image] for split in splits.values() for image in split}
        captions_path.write_text(json.dumps(filtered, indent=2), encoding="utf-8")
    return splits
