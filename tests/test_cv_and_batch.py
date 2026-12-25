"""Tests for CV tools (face detection, GrabCut BG removal/blur, enhance) and batch processing."""

from io import BytesIO
import zipfile

import numpy as np

from core.cv_tools import (
    adjust_portrait_lighting,
    auto_enhance,
    blur_background,
    blur_faces_privacy,
    crop_image,
    detect_faces,
    enhance_low_light,
    remove_background,
    resize_image,
)
from tests.conftest import make_image_bytes


def test_cv_tools_on_synthetic_image():
    img = np.full((120, 160, 3), 128, dtype=np.uint8)
    img[30:90, 50:110] = (40, 180, 220)

    enhanced = auto_enhance(img)
    assert enhanced.shape == img.shape

    bg_removed = remove_background(img)
    assert bg_removed.shape == (120, 160, 4)

    bg_blurred = blur_background(img, blur_strength=15)
    assert bg_blurred.shape == img.shape

    cropped = crop_image(img, 10, 10, 50, 50)
    assert cropped.shape[0] < img.shape[0] and cropped.shape[1] < img.shape[1]

    resized = resize_image(img, width=80, keep_aspect=True)
    assert resized.shape[:2] == (60, 80)

    annotated, boxes = detect_faces(img, draw_boxes=True)
    assert annotated.shape == img.shape
    assert isinstance(boxes, list)

    anonymized, p_boxes = blur_faces_privacy(img)
    assert anonymized.shape == img.shape
    assert isinstance(p_boxes, list)

    low_light = enhance_low_light(img)
    assert low_light.shape == img.shape

    lit = adjust_portrait_lighting(img)
    assert lit.shape == img.shape


def test_batch_processing_isolates_invalid_files_and_builds_zip(client):
    valid1 = make_image_bytes("PNG", (120, 90))
    valid2 = make_image_bytes("JPEG", (100, 140))
    corrupted = BytesIO(b"corrupted bytes")

    res = client.post(
        "/api/batch",
        data={
            "filter_name": "classic_cartoon",
            "output_format": "png",
            "images": [
                (valid1, "one.png"),
                (corrupted, "bad.jpg"),
                (valid2, "two.jpg"),
            ],
        },
        content_type="multipart/form-data",
    )
    assert res.status_code == 200
    data = res.get_json()
    assert data["total"] == 3
    assert data["succeeded"] == 2
    assert data["failed"] == 1
    assert data["zip_download_url"]

    zip_res = client.get(data["zip_download_url"])
    assert zip_res.status_code == 200
    with zipfile.ZipFile(BytesIO(zip_res.data)) as zf:
        assert len(zf.namelist()) == 2
