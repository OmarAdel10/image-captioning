"""Attention heatmap overlays for generated captions."""

from __future__ import annotations

import numpy as np
from PIL import Image


def attention_overlay(
    image: Image.Image,
    weights: np.ndarray,
    image_size: int = 224,
    alpha: float = 0.55,
) -> Image.Image:
    """Blend a 7x7 attention grid over the image."""
    import matplotlib

    weights = np.asarray(weights, dtype=np.float32).reshape(-1)
    grid = int(round(np.sqrt(weights.size)))
    if grid * grid != weights.size:
        raise ValueError(f"Attention weights must form a square grid, got {weights.size}")
    grid_values = weights.reshape(grid, grid)
    low, high = float(grid_values.min()), float(grid_values.max())
    normalized = (grid_values - low) / (high - low) if high > low else np.zeros_like(grid_values)

    colormap = matplotlib.colormaps["jet"]
    heat = colormap(normalized)[..., :3]
    heat_image = Image.fromarray((heat * 255).astype(np.uint8)).resize(
        (image_size, image_size), Image.Resampling.BICUBIC
    )
    base = image.convert("RGB").resize((image_size, image_size), Image.Resampling.BICUBIC)
    return Image.blend(base, heat_image, alpha)
