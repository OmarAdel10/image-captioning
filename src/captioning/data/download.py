"""Download and normalize the Flickr8k dataset."""

from __future__ import annotations

import shutil
import urllib.request
import zipfile
from pathlib import Path

IMAGES_URL = (
    "https://github.com/jbrownlee/Datasets/releases/download/Flickr8k/Flickr8k_Dataset.zip"
)
TEXT_URL = "https://github.com/jbrownlee/Datasets/releases/download/Flickr8k/Flickr8k_text.zip"


def _download(url: str, destination: Path) -> None:
    if destination.exists() and destination.stat().st_size > 0:
        print(f"Already present: {destination}")
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {url} -> {destination}")
    with urllib.request.urlopen(url) as response, destination.open("wb") as handle:
        total = int(response.headers.get("Content-Length", 0))
        downloaded = 0
        while chunk := response.read(1024 * 1024):
            handle.write(chunk)
            downloaded += len(chunk)
            if total:
                print(f"  {downloaded / total:6.1%}", end="\r")
    print(f"\nSaved {destination} ({destination.stat().st_size / 1e6:.1f} MB)")


def _extract(zip_path: Path, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as archive:
        archive.extractall(destination)


def _normalize(raw_dir: Path, data_dir: Path) -> None:
    images_dir = data_dir / "images"
    text_dir = data_dir / "text"
    text_files = (
        "Flickr8k.token.txt",
        "Flickr_8k.trainImages.txt",
        "Flickr_8k.devImages.txt",
        "Flickr_8k.testImages.txt",
    )

    if not images_dir.exists():
        images_dir.mkdir(parents=True, exist_ok=True)
        candidates = [raw_dir / "Flicker8k_Dataset", raw_dir / "Flickr8k_Dataset"]
        source = next((path for path in candidates if path.exists()), None)
        if source is not None:
            # Move contents of the extracted folder directly into images_dir
            # (the zip may wrap images in a single top-level folder).
            for child in source.iterdir():
                shutil.move(str(child), str(images_dir / child.name))
            shutil.rmtree(source, ignore_errors=True)
        else:
            # Fallback: the zip may have extracted images flat into raw_dir.
            direct_images = [p for p in raw_dir.glob("*.jpg")]
            if not direct_images:
                raise FileNotFoundError("Could not find the extracted Flickr8k image directory")
            for image_path in direct_images:
                shutil.move(str(image_path), str(images_dir / image_path.name))

    if not text_dir.exists():
        text_dir.mkdir(parents=True, exist_ok=True)
        source = next(
            (path for path in (raw_dir / "Flickr8k_text", raw_dir)
             if (path / "Flickr8k.token.txt").exists()),
            None,
        )
        if source is None:
            raise FileNotFoundError("Could not find the extracted Flickr8k text directory")
        if source == raw_dir:
            for name in text_files:
                path = raw_dir / name
                if path.exists():
                    shutil.move(str(path), str(text_dir / name))
        else:
            shutil.move(str(source), str(text_dir))


def prepare_dataset(data_dir: Path, force: bool = False) -> dict[str, Path]:
    """Download, extract, and normalize Flickr8k. Safe to re-run."""
    raw_dir = data_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    images_zip = raw_dir / "Flickr8k_Dataset.zip"
    text_zip = raw_dir / "Flickr8k_text.zip"

    if force:
        for path in (images_zip, text_zip):
            path.unlink(missing_ok=True)

    _download(IMAGES_URL, images_zip)
    _download(TEXT_URL, text_zip)
    _extract(images_zip, raw_dir)
    _extract(text_zip, raw_dir)
    _normalize(raw_dir, data_dir)

    images = list((data_dir / "images").glob("*.jpg"))
    if len(images) < 8000:
        raise RuntimeError(f"Expected at least 8000 images, found {len(images)}")
    print(f"Dataset ready: {len(images)} images in {data_dir / 'images'}")
    return {
        "images": data_dir / "images",
        "text": data_dir / "text",
        "token_file": data_dir / "text" / "Flickr8k.token.txt",
    }
