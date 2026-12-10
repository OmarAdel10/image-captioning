"""Extract and cache ResNet50 spatial features for every image."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, UnidentifiedImageError
from torch import nn
from torchvision import transforms
from torchvision.models import ResNet50_Weights, resnet50
from tqdm import tqdm

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def build_transform(image_size: int = 224) -> transforms.Compose:
    resize = int(image_size * 256 / 224)
    return transforms.Compose(
        [
            transforms.Resize(resize),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


def build_feature_extractor(device: torch.device, pretrained: bool = True) -> nn.Module:
    """ResNet50 without avgpool/fc, returning a 7x7x2048 feature map."""
    weights = ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
    model = resnet50(weights=weights)
    backbone = nn.Sequential(*list(model.children())[:-2])
    backbone.eval()
    backbone.to(device)
    for parameter in backbone.parameters():
        parameter.requires_grad_(False)
    return backbone


def load_image(path: Path, transform: transforms.Compose) -> torch.Tensor:
    with Image.open(path) as image:
        return transform(image.convert("RGB"))


def extract_features(
    image_ids: list[str],
    images_dir: Path,
    out_dir: Path,
    device: torch.device,
    image_size: int = 224,
    batch_size: int = 32,
    limit: int | None = None,
    overwrite: bool = False,
) -> dict:
    """Run the frozen backbone once and save one float16 .npy per image."""
    out_dir.mkdir(parents=True, exist_ok=True)
    transform = build_transform(image_size)
    backbone = build_feature_extractor(device)
    ids = image_ids[:limit] if limit else image_ids

    pending: list[torch.Tensor] = []
    pending_ids: list[str] = []
    failed: list[str] = []
    saved = 0

    def flush() -> int:
        nonlocal pending, pending_ids, saved
        if not pending:
            return 0
        batch = torch.stack(pending).to(device)
        with torch.inference_mode():
            features = backbone(batch).cpu().to(torch.float16).numpy()
        for image_id, feature in zip(pending_ids, features, strict=True):
            np.save(out_dir / f"{image_id}.npy", feature)
            saved += 1
        pending, pending_ids = [], []
        return saved

    for image_id in tqdm(ids, desc="features"):
        destination = out_dir / f"{image_id}.npy"
        if destination.exists() and not overwrite:
            continue
        try:
            pending.append(load_image(images_dir / image_id, transform))
            pending_ids.append(image_id)
        except (UnidentifiedImageError, OSError) as error:
            failed.append(f"{image_id}: {error}")
            continue
        if len(pending) >= batch_size:
            flush()
    flush()

    meta = {
        "backbone": "resnet50_imagenet_v2",
        "feature_shape": [2048, 7, 7],
        "image_size": image_size,
        "requested": len(ids),
        "saved": saved,
        "failed": failed,
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta
