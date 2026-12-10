import numpy as np
from PIL import Image

from captioning.viz.attention_map import attention_overlay


def test_attention_overlay_size():
    image = Image.new("RGB", (320, 240), color=(120, 80, 40))
    weights = np.random.default_rng(0).random(49)
    overlay = attention_overlay(image, weights, image_size=224)
    assert overlay.size == (224, 224)
    assert overlay.mode == "RGB"


def test_attention_overlay_rejects_non_square():
    image = Image.new("RGB", (224, 224))
    weights = np.ones(10)
    try:
        attention_overlay(image, weights)
    except ValueError as error:
        assert "square grid" in str(error)
    else:
        raise AssertionError("Expected ValueError for non-square attention")
