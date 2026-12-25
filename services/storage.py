"""Secure file validation, storage, path safety, and cleanup utilities."""

from io import BytesIO
import os
import time
import uuid

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError
from werkzeug.datastructures import FileStorage
from werkzeug.utils import secure_filename


# Guard against image decompression bombs (max 25 megapixels)
Image.MAX_IMAGE_PIXELS = 25_000_000

VALID_PIL_FORMATS = {"PNG", "JPEG", "WEBP"}
FORMAT_TO_EXT = {"PNG": "png", "JPEG": "jpg", "WEBP": "webp"}


class UploadValidationError(ValueError):
    """Raised when an uploaded file fails security or format validation."""


def allowed_extension(filename: str, allowed: set[str]) -> bool:
    """Return True if filename has an allowed extension."""
    if not filename or "." not in filename:
        return False
    ext = filename.rsplit(".", 1)[1].lower()
    return ext in allowed


def safe_join(base_dir: str, filename: str) -> str:
    """Safely join a filename to base_dir, preventing path traversal."""
    if not filename or "/" in filename or "\\" in filename or ".." in filename:
        raise ValueError("Invalid filename.")
    cleaned = secure_filename(filename)
    if not cleaned or cleaned != filename:
        # Ensure only safe characters and no hidden directory traversal
        raise ValueError("Unsafe filename.")
    base_real = os.path.realpath(base_dir)
    target_real = os.path.realpath(os.path.join(base_real, cleaned))
    if os.path.commonpath([base_real, target_real]) != base_real or target_real == base_real:
        raise ValueError("Path traversal detected.")
    return target_real


def validate_and_save_upload(
    file_storage: FileStorage | None,
    upload_dir: str,
    allowed_exts: set[str],
    max_bytes: int,
) -> tuple[str, str, str]:
    """Validate an uploaded image and save it with a unique secure filename.

    Returns:
        Tuple of (saved_filename, saved_path, original_display_name).
    """
    if file_storage is None or not file_storage.filename:
        raise UploadValidationError("No image file was provided.")

    original_name = os.path.basename(file_storage.filename)
    if not allowed_extension(original_name, allowed_exts):
        raise UploadValidationError(
            "Unsupported file extension. Allowed formats: PNG, JPG, JPEG, WebP."
        )

    raw_bytes = file_storage.read()
    if not raw_bytes:
        raise UploadValidationError("The uploaded file is empty.")

    if len(raw_bytes) > max_bytes:
        limit_mb = max_bytes / (1024 * 1024)
        raise UploadValidationError(
            f"File exceeds the maximum allowed size of {limit_mb:.1f} MB."
        )

    # Verify actual image headers and structure with Pillow
    try:
        with Image.open(BytesIO(raw_bytes)) as img:
            img_format = (img.format or "").upper()
            img.verify()
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, ValueError) as exc:
        raise UploadValidationError("Invalid, oversized-pixel, or corrupted image file.") from exc

    if img_format not in VALID_PIL_FORMATS:
        raise UploadValidationError(
            "File content does not match an allowed image format (PNG, JPEG, WebP)."
        )

    # Verify OpenCV can decode the image into a valid pixel array
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    decoded = cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)
    if decoded is None or decoded.size == 0:
        raise UploadValidationError("Image could not be decoded for processing.")

    safe_stem = secure_filename(os.path.splitext(original_name)[0]) or "image"
    safe_stem = safe_stem[:40]
    ext = FORMAT_TO_EXT[img_format]
    unique_filename = f"{uuid.uuid4().hex[:12]}_{safe_stem}.{ext}"

    os.makedirs(upload_dir, exist_ok=True)
    save_path = safe_join(upload_dir, unique_filename)
    with open(save_path, "wb") as f:
        f.write(raw_bytes)

    return unique_filename, save_path, original_name


def cleanup_old_files(directories: list[str], max_age_seconds: int) -> int:
    """Remove files older than max_age_seconds from the given directories."""
    if max_age_seconds <= 0:
        return 0
    now = time.time()
    removed = 0
    for directory in directories:
        if not os.path.isdir(directory):
            continue
        for entry in os.scandir(directory):
            if not entry.is_file():
                continue
            # Keep .gitkeep if present
            if entry.name.startswith("."):
                continue
            try:
                if now - entry.stat().st_mtime > max_age_seconds:
                    os.remove(entry.path)
                    removed += 1
            except OSError:
                continue
    return removed
