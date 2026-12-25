"""Tests for the Cartoonification engine, all 11 filters, adjustments, and aspect ratio."""

import numpy as np
import pytest

from core.engine import FILTERS, apply_adjustments, apply_filter
from core.pipeline import resize_preserve_aspect


def _sample_bgr(w: int = 180, h: int = 120) -> np.ndarray:
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[:, : w // 2] = (200, 120, 60)
    img[:, w // 2 :] = (60, 180, 220)
    return img


@pytest.mark.parametrize("filter_name", list(FILTERS.keys()))
def test_all_filters_execute_and_preserve_dimensions(filter_name):
    img = _sample_bgr(180, 120)
    out = apply_filter(img, filter_name)
    assert out is not None
    assert out.shape == img.shape
    assert out.dtype == np.uint8


def test_aspect_ratio_preserved_for_portrait_and_landscape():
    portrait = _sample_bgr(w=800, h=2000)
    resized_p = resize_preserve_aspect(portrait, max_dim=1000)
    assert resized_p.shape[:2] == (1000, 400)

    landscape = _sample_bgr(w=2000, h=1000)
    resized_l = resize_preserve_aspect(landscape, max_dim=1000)
    assert resized_l.shape[:2] == (500, 1000)


def test_adjustments_and_transforms():
    img = _sample_bgr(120, 80)
    out = apply_adjustments(
        img,
        {
            "brightness": 15,
            "contrast": 1.2,
            "saturation": 1.3,
            "sharpness": 0.5,
            "blur": 2,
            "grayscale": False,
            "rotation": 90,
            "flip_h": True,
            "flip_v": False,
        },
    )
    # 90-degree rotation swaps width and height
    assert out.shape[:2] == (120, 80)
    assert out.dtype == np.uint8
