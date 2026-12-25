"""Unified image loading, aspect-ratio-safe resizing, processing, and export pipeline."""

from collections import OrderedDict
import os
import threading
import time
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageOps

from core.cv_tools import (
    adjust_portrait_lighting,
    auto_enhance,
    blur_background,
    blur_faces_privacy,
    crop_image,
    detect_faces,
    enhance_low_light,
    remove_background,
    replace_background,
    resize_image,
    social_aspect_crop,
)
from core.engine import apply_adjustments, apply_filter, enhance_hd_clarity, realistic_hd
from core.onnx_models import run_animegan_onnx, run_super_res_onnx, run_whitebox_onnx


_IMAGE_CACHE: OrderedDict[tuple[str, float, int], np.ndarray] = OrderedDict()
_CACHE_LOCK = threading.Lock()
_CACHE_MAX_ENTRIES = 4


def _get_cached_resized_image(path: str, max_dim: int) -> np.ndarray:
    """Load and resize an image with a small thread-safe LRU cache."""
    mtime = os.path.getmtime(path)
    key = (path, mtime, max_dim)
    with _CACHE_LOCK:
        cached = _IMAGE_CACHE.get(key)
        if cached is not None:
            _IMAGE_CACHE.move_to_end(key)
            return cached.copy()

    img = load_image_exif_safe(path)
    img = resize_preserve_aspect(img, max_dim=max_dim)

    with _CACHE_LOCK:
        _IMAGE_CACHE[key] = img.copy()
        while len(_IMAGE_CACHE) > _CACHE_MAX_ENTRIES:
            _IMAGE_CACHE.popitem(last=False)
    return img


def load_image_exif_safe(path: str) -> np.ndarray:
    """Load an image from disk, honoring EXIF orientation, returning BGR or BGRA ndarray."""
    with Image.open(path) as pil_img:
        pil_img = ImageOps.exif_transpose(pil_img)
        if pil_img.mode in ("RGBA", "LA") or (
            pil_img.mode == "P" and "transparency" in pil_img.info
        ):
            rgba = pil_img.convert("RGBA")
            arr = np.array(rgba)
            return cv2.cvtColor(arr, cv2.COLOR_RGBA2BGRA)
        rgb = pil_img.convert("RGB")
        arr = np.array(rgb)
        return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)


def resize_preserve_aspect(img: np.ndarray, max_dim: int = 1600) -> np.ndarray:
    """Downscale an image if its longest side exceeds max_dim, preserving aspect ratio."""
    h, w = img.shape[:2]
    longest = max(h, w)
    if longest <= max_dim:
        return img
    scale = max_dim / float(longest)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    return cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)


def save_output_image(
    img: np.ndarray, output_path: str, output_format: str = "png", quality: int = 92
) -> int:
    """Encode and save the processed image in PNG, JPEG, or WebP format.

    Returns:
        File size in bytes.
    """
    fmt = output_format.lower().strip()
    q = max(10, min(100, int(quality)))
    has_alpha = img.ndim == 3 and img.shape[2] == 4

    if fmt in ("jpg", "jpeg"):
        if has_alpha:
            # Composite transparent pixels onto dark neutral canvas before JPEG export
            alpha = img[:, :, 3:4].astype(np.float32) / 255.0
            bgr = img[:, :, :3].astype(np.float32)
            bg = np.full_like(bgr, 23.0)
            to_save = np.clip(bgr * alpha + bg * (1.0 - alpha), 0, 255).astype(np.uint8)
        else:
            to_save = img
        cv2.imwrite(output_path, to_save, [cv2.IMWRITE_JPEG_QUALITY, q])
    elif fmt == "webp":
        cv2.imwrite(output_path, img, [cv2.IMWRITE_WEBP_QUALITY, q])
    else:
        # PNG: lossless compression level 3 (fast + compact)
        cv2.imwrite(output_path, img, [cv2.IMWRITE_PNG_COMPRESSION, 3])

    return os.path.getsize(output_path)


def run_pipeline(
    input_path: str,
    output_path: str,
    filter_name: str = "classic_cartoon",
    filter_params: dict[str, Any] | None = None,
    adjustments: dict[str, Any] | None = None,
    cv_tool: str | None = None,
    cv_params: dict[str, Any] | None = None,
    output_format: str = "png",
    quality: int = 92,
    max_dim: int = 3200,
    hd_clarity: bool = True,
    models_dir: str | None = None,
    preview_mode: bool = False,
    filter_strength: float = 1.0,
) -> dict[str, Any]:
    """Execute the complete image-processing pipeline and return metadata."""
    start = time.perf_counter()

    img = _get_cached_resized_image(input_path, max_dim=max_dim)

    is_neural_style = filter_name in {"whitebox_onnx", "anime_hayao_onnx", "anime_shinkai_onnx", "super_res_onnx"}
    if hd_clarity and filter_name != "none" and not is_neural_style:
        img = enhance_hd_clarity(img, strength=1.0)

    faces_detected = 0
    cv_p = cv_params or {}

    if cv_tool == "auto_enhance":
        img = auto_enhance(img)
    elif cv_tool == "face_detect":
        img, boxes = detect_faces(img, draw_boxes=True, focus_mode=False)
        faces_detected = len(boxes)
    elif cv_tool == "face_focus":
        img, boxes = detect_faces(img, draw_boxes=False, focus_mode=True)
        faces_detected = len(boxes)
    elif cv_tool == "face_privacy_blur":
        img, boxes = blur_faces_privacy(img)
        faces_detected = len(boxes)
    elif cv_tool == "bg_remove":
        img = remove_background(img, models_dir=models_dir)
        output_format = "png"  # Preserve transparency
    elif cv_tool == "bg_blur":
        strength = int(cv_p.get("blur_strength", 25))
        img = blur_background(img, blur_strength=strength, models_dir=models_dir)
    elif cv_tool == "bg_replace":
        color = str(cv_p.get("bg_color", "#22252B"))
        img = replace_background(img, hex_color=color, models_dir=models_dir)
    elif cv_tool == "social_crop":
        preset = str(cv_p.get("preset", "1:1"))
        img = social_aspect_crop(img, preset=preset)
    elif cv_tool == "low_light_restore":
        img = enhance_low_light(img)
    elif cv_tool == "portrait_lighting":
        img = adjust_portrait_lighting(img)
    elif cv_tool == "crop":
        img = crop_image(
            img,
            float(cv_p.get("x", 10)),
            float(cv_p.get("y", 10)),
            float(cv_p.get("w", 80)),
            float(cv_p.get("h", 80)),
        )
    elif cv_tool == "resize":
        img = resize_image(
            img,
            width=cv_p.get("width"),
            height=cv_p.get("height"),
            keep_aspect=bool(cv_p.get("keep_aspect", True)),
        )
    elif cv_tool == "ai_super_res":
        if preview_mode:
            img = realistic_hd(img)
        else:
            img = run_super_res_onnx(img, models_dir=models_dir or "models")

    s = max(0.1, min(1.0, float(filter_strength)))
    base_before_filter = img.copy() if (s < 0.99 and filter_name != "none") else None
    infer_dim = 512 if preview_mode else 1024

    if filter_name == "whitebox_onnx":
        img = run_whitebox_onnx(img, models_dir=models_dir or "models", max_infer_dim=infer_dim)
    elif filter_name == "anime_hayao_onnx":
        img = run_animegan_onnx(img, models_dir=models_dir or "models", model_key="anime_hayao", max_infer_dim=infer_dim)
    elif filter_name == "anime_shinkai_onnx":
        img = run_animegan_onnx(img, models_dir=models_dir or "models", model_key="anime_shinkai", max_infer_dim=infer_dim)
    elif filter_name == "super_res_onnx":
        if preview_mode:
            img = realistic_hd(img)
        else:
            img = run_super_res_onnx(img, models_dir=models_dir or "models")
    elif filter_name and filter_name != "none":
        img = apply_filter(img, filter_name, filter_params)

    # Likeness preservation blend when filter_strength < 1.0 and dimensions match
    if base_before_filter is not None and img.shape == base_before_filter.shape:
        img = cv2.addWeighted(base_before_filter, 1.0 - s, img, s, 0)

    if hd_clarity and is_neural_style and filter_name != "super_res_onnx":
        img = enhance_hd_clarity(img, strength=0.45)

    if adjustments:
        img = apply_adjustments(img, adjustments)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    size_bytes = save_output_image(img, output_path, output_format=output_format, quality=quality)

    elapsed_ms = int(round((time.perf_counter() - start) * 1000))
    h, w = img.shape[:2]
    has_alpha = img.ndim == 3 and img.shape[2] == 4

    return {
        "width": int(w),
        "height": int(h),
        "size_bytes": int(size_bytes),
        "processing_ms": elapsed_ms,
        "faces_detected": faces_detected,
        "has_alpha": has_alpha,
        "output_format": output_format.lower(),
    }
