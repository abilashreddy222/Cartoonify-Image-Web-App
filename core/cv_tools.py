"""CPU-compatible Computer Vision tools built with OpenCV and NumPy."""

import os
from typing import Any
import cv2
import numpy as np


_HAAR_PATH = os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
_FACE_CASCADE = cv2.CascadeClassifier(_HAAR_PATH)


def _split_alpha(img: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
    if img.ndim == 3 and img.shape[2] == 4:
        return img[:, :, :3], img[:, :, 3]
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR), None
    return img, None


def _compute_grabcut_mask(bgr: np.ndarray, margin_ratio: float = 0.08) -> np.ndarray:
    """Compute a soft [0, 255] foreground mask using downscaled GrabCut for CPU speed."""
    h, w = bgr.shape[:2]
    max_side = max(h, w)
    scale = 512.0 / max_side if max_side > 512 else 1.0
    if scale < 1.0:
        small = cv2.resize(
            bgr, (max(32, int(w * scale)), max(32, int(h * scale))), interpolation=cv2.INTER_AREA
        )
    else:
        small = bgr

    sh, sw = small.shape[:2]
    mx = max(4, int(sw * margin_ratio))
    my = max(4, int(sh * margin_ratio))
    rect = (mx, my, max(10, sw - 2 * mx), max(10, sh - 2 * my))

    mask = np.zeros((sh, sw), np.uint8)
    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)

    cv2.grabCut(small, mask, rect, bgd_model, fgd_model, 5, cv2.GC_INIT_WITH_RECT)
    fg_binary = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)

    # Close small interior gaps in the foreground mask
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    fg_binary = cv2.morphologyEx(fg_binary, cv2.MORPH_CLOSE, kernel)

    if scale < 1.0:
        fg_mask = cv2.resize(fg_binary, (w, h), interpolation=cv2.INTER_LINEAR)
    else:
        fg_mask = fg_binary

    # Feather mask edges slightly for cleaner compositing
    fg_mask = cv2.GaussianBlur(fg_mask, (5, 5), 0)
    return fg_mask


def detect_faces(
    img: np.ndarray,
    draw_boxes: bool = True,
    focus_mode: bool = False,
) -> tuple[np.ndarray, list[dict[str, int]]]:
    """Detect frontal faces using OpenCV Haar Cascade.

    Args:
        img: Input BGR or BGRA image.
        draw_boxes: Draw bounding boxes around detected faces.
        focus_mode: Blur background outside detected faces.

    Returns:
        Tuple of (processed_image, list of {x, y, w, h} dicts).
    """
    bgr, alpha = _split_alpha(img)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)

    rects = _FACE_CASCADE.detectMultiScale(
        gray, scaleFactor=1.15, minNeighbors=5, minSize=(30, 30)
    )

    boxes: list[dict[str, int]] = []
    for (x, y, w, h) in rects:
        boxes.append({"x": int(x), "y": int(y), "w": int(w), "h": int(h)})

    out = bgr.copy()

    if focus_mode and boxes:
        mask = np.zeros(bgr.shape[:2], dtype=np.float32)
        for b in boxes:
            pad_x = int(b["w"] * 0.25)
            pad_y = int(b["h"] * 0.35)
            cx = b["x"] + b["w"] // 2
            cy = b["y"] + b["h"] // 2
            axes = (b["w"] // 2 + pad_x, b["h"] // 2 + pad_y)
            cv2.ellipse(mask, (cx, cy), axes, 0, 0, 360, 1.0, -1)
        mask = cv2.GaussianBlur(mask, (31, 31), 0)
        blurred_bg = cv2.GaussianBlur(out, (35, 35), 0)
        mask_3 = mask[:, :, np.newaxis]
        out = np.clip(out * mask_3 + blurred_bg * (1.0 - mask_3), 0, 255).astype(np.uint8)

    if draw_boxes:
        for idx, b in enumerate(boxes, start=1):
            x, y, w, h = b["x"], b["y"], b["w"], b["h"]
            cv2.rectangle(out, (x, y), (x + w, y + h), (216, 137, 100), 2)
            cv2.putText(
                out,
                f"Face {idx}",
                (x, max(18, y - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (216, 137, 100),
                2,
                cv2.LINE_AA,
            )

    if alpha is not None:
        out = cv2.merge([out[:, :, 0], out[:, :, 1], out[:, :, 2], alpha])
    return out, boxes


def blur_faces_privacy(img: np.ndarray) -> tuple[np.ndarray, list[dict[str, int]]]:
    """Detect frontal faces and blur them for privacy-safe sharing."""
    bgr, alpha = _split_alpha(img)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)
    rects = _FACE_CASCADE.detectMultiScale(
        gray, scaleFactor=1.15, minNeighbors=5, minSize=(30, 30)
    )

    out = bgr.copy()
    boxes: list[dict[str, int]] = []
    for (x, y, w, h) in rects:
        x, y, w, h = int(x), int(y), int(w), int(h)
        boxes.append({"x": x, "y": y, "w": w, "h": h})
        roi = out[y : y + h, x : x + w]
        if roi.size > 0:
            # Pixelate + Gaussian blur for strong anonymization
            small = cv2.resize(roi, (max(4, w // 12), max(4, h // 12)), interpolation=cv2.INTER_LINEAR)
            pix = cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)
            out[y : y + h, x : x + w] = cv2.GaussianBlur(pix, (15, 15), 0)

    if alpha is not None:
        out = cv2.merge([out[:, :, 0], out[:, :, 1], out[:, :, 2], alpha])
    return out, boxes


def remove_background(
    img: np.ndarray, margin_ratio: float = 0.08, models_dir: str | None = None
) -> np.ndarray:
    """Return a BGRA image with transparent background using U2NetP ONNX if available, else GrabCut."""
    bgr, _ = _split_alpha(img)
    fg_mask = None
    if models_dir:
        from core.onnx_models import run_u2netp_mask

        fg_mask = run_u2netp_mask(bgr, models_dir)
    if fg_mask is None:
        fg_mask = _compute_grabcut_mask(bgr, margin_ratio=margin_ratio)
    return cv2.merge([bgr[:, :, 0], bgr[:, :, 1], bgr[:, :, 2], fg_mask])


def blur_background(
    img: np.ndarray,
    blur_strength: int = 25,
    margin_ratio: float = 0.08,
    models_dir: str | None = None,
) -> np.ndarray:
    """Blur the background while keeping the foreground subject sharp."""
    bgr, alpha = _split_alpha(img)
    k = max(5, min(61, int(blur_strength)))
    if k % 2 == 0:
        k += 1

    raw_mask = None
    if models_dir:
        from core.onnx_models import run_u2netp_mask

        raw_mask = run_u2netp_mask(bgr, models_dir)
    if raw_mask is None:
        raw_mask = _compute_grabcut_mask(bgr, margin_ratio=margin_ratio)

    fg_mask = raw_mask.astype(np.float32) / 255.0
    blurred_bg = cv2.GaussianBlur(bgr, (k, k), 0)
    mask_3 = fg_mask[:, :, np.newaxis]
    composited = np.clip(bgr * mask_3 + blurred_bg * (1.0 - mask_3), 0, 255).astype(np.uint8)

    if alpha is not None:
        return cv2.merge([composited[:, :, 0], composited[:, :, 1], composited[:, :, 2], alpha])
    return composited


def replace_background(
    img: np.ndarray,
    hex_color: str = "#22252B",
    margin_ratio: float = 0.08,
    models_dir: str | None = None,
) -> np.ndarray:
    """Replace the background with a solid studio backdrop color using U2NetP or GrabCut."""
    bgr, _ = _split_alpha(img)
    raw_mask = None
    if models_dir:
        from core.onnx_models import run_u2netp_mask

        raw_mask = run_u2netp_mask(bgr, models_dir)
    if raw_mask is None:
        raw_mask = _compute_grabcut_mask(bgr, margin_ratio=margin_ratio)

    cleaned = hex_color.lstrip("#")
    if len(cleaned) != 6:
        cleaned = "22252B"
    try:
        r = int(cleaned[0:2], 16)
        g = int(cleaned[2:4], 16)
        b = int(cleaned[4:6], 16)
    except ValueError:
        r, g, b = 34, 37, 43

    backdrop = np.full_like(bgr, (b, g, r), dtype=np.uint8)
    fg_mask = raw_mask.astype(np.float32)[:, :, np.newaxis] / 255.0
    return np.clip(bgr * fg_mask + backdrop * (1.0 - fg_mask), 0, 255).astype(np.uint8)


SOCIAL_RATIOS: dict[str, tuple[int, int]] = {
    "1:1": (1, 1),
    "4:5": (4, 5),
    "16:9": (16, 9),
    "9:16": (9, 16),
}


def social_aspect_crop(img: np.ndarray, preset: str = "1:1") -> np.ndarray:
    """Center-crop image to a social-media aspect ratio without distortion."""
    rw, rh = SOCIAL_RATIOS.get(preset, (1, 1))
    ih, iw = img.shape[:2]
    target_ratio = rw / float(rh)
    curr_ratio = iw / float(ih)

    if curr_ratio > target_ratio:
        new_w = max(16, int(round(ih * target_ratio)))
        x0 = (iw - new_w) // 2
        return img[:, x0 : x0 + new_w].copy()
    new_h = max(16, int(round(iw / target_ratio)))
    y0 = (ih - new_h) // 2
    return img[y0 : y0 + new_h, :].copy()


def enhance_low_light(img: np.ndarray) -> np.ndarray:
    """Restore dark/underexposed photos via gamma lift, LAB CLAHE, and denoising."""
    bgr, alpha = _split_alpha(img)

    # Gentle gamma lift for shadow recovery
    inv_gamma = 1.0 / 1.45
    lut = np.array([((i / 255.0) ** inv_gamma) * 255 for i in range(256)], dtype=np.uint8)
    lifted = cv2.LUT(bgr, lut)

    lab = cv2.cvtColor(lifted, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.8, tileGridSize=(8, 8))
    l_enhanced = clahe.apply(l_ch)
    merged = cv2.cvtColor(cv2.merge([l_enhanced, a_ch, b_ch]), cv2.COLOR_LAB2BGR)

    denoised = cv2.fastNlMeansDenoisingColored(merged, None, h=6, hColor=6, templateWindowSize=7, searchWindowSize=15)
    if alpha is not None:
        return cv2.merge([denoised[:, :, 0], denoised[:, :, 1], denoised[:, :, 2], alpha])
    return denoised


def adjust_portrait_lighting(img: np.ndarray, intensity: float = 1.32) -> np.ndarray:
    """Apply soft studio fill-light centered on detected face or upper-center portrait area."""
    bgr, alpha = _split_alpha(img)
    rows, cols = bgr.shape[:2]

    gray = cv2.equalizeHist(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))
    rects = _FACE_CASCADE.detectMultiScale(gray, scaleFactor=1.15, minNeighbors=5, minSize=(30, 30))
    if len(rects) > 0:
        x, y, w, h = rects[0]
        cx, cy = int(x + w // 2), int(y + h // 2)
    else:
        cx, cy = cols // 2, int(rows * 0.42)

    yy, xx = np.ogrid[:rows, :cols]
    sigma_x = max(1.0, cols * 0.38)
    sigma_y = max(1.0, rows * 0.38)
    mask = np.exp(-(((xx - cx) ** 2) / (2.0 * sigma_x ** 2) + ((yy - cy) ** 2) / (2.0 * sigma_y ** 2))).astype(np.float32)

    img_f = bgr.astype(np.float32) / 255.0
    lit = img_f * (1.0 + mask[:, :, np.newaxis] * (intensity - 1.0))
    out = np.clip(lit * 255.0, 0, 255).astype(np.uint8)

    if alpha is not None:
        return cv2.merge([out[:, :, 0], out[:, :, 1], out[:, :, 2], alpha])
    return out


def auto_enhance(img: np.ndarray) -> np.ndarray:
    """Enhance low-quality images via gentle denoise, LAB CLAHE, and luminance sharpening."""
    bgr, alpha = _split_alpha(img)

    # Gentle edge-preserving denoise (keeps fine textures intact)
    denoised = cv2.bilateralFilter(bgr, 5, 22, 22)

    # CLAHE on Luminance channel + luminance unsharp mask
    lab = cv2.cvtColor(denoised, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
    l_enhanced = clahe.apply(l_ch)
    l_blur = cv2.GaussianBlur(l_enhanced, (0, 0), 1.2)
    l_sharp = cv2.addWeighted(l_enhanced, 1.45, l_blur, -0.45, 0)
    sharpened = cv2.cvtColor(cv2.merge([l_sharp, a_ch, b_ch]), cv2.COLOR_LAB2BGR)

    if alpha is not None:
        return cv2.merge([sharpened[:, :, 0], sharpened[:, :, 1], sharpened[:, :, 2], alpha])
    return sharpened


def resize_image(
    img: np.ndarray, width: int | None = None, height: int | None = None, keep_aspect: bool = True
) -> np.ndarray:
    """Resize image safely within [16, 4096] bounds."""
    orig_h, orig_w = img.shape[:2]
    target_w = int(width) if width else None
    target_h = int(height) if height else None

    if not target_w and not target_h:
        return img

    if keep_aspect:
        if target_w and not target_h:
            ratio = target_w / orig_w
            target_h = max(16, int(round(orig_h * ratio)))
        elif target_h and not target_w:
            ratio = target_h / orig_h
            target_w = max(16, int(round(orig_w * ratio)))
        elif target_w and target_h:
            ratio = min(target_w / orig_w, target_h / orig_h)
            target_w = max(16, int(round(orig_w * ratio)))
            target_h = max(16, int(round(orig_h * ratio)))

    target_w = max(16, min(4096, target_w or orig_w))
    target_h = max(16, min(4096, target_h or orig_h))

    interp = cv2.INTER_AREA if (target_w < orig_w or target_h < orig_h) else cv2.INTER_CUBIC
    return cv2.resize(img, (target_w, target_h), interpolation=interp)


def crop_image(
    img: np.ndarray, x_pct: float, y_pct: float, w_pct: float, h_pct: float
) -> np.ndarray:
    """Crop image using normalized percentage coordinates (0-100)."""
    ih, iw = img.shape[:2]
    x1 = max(0, min(iw - 16, int(round(iw * (x_pct / 100.0)))))
    y1 = max(0, min(ih - 16, int(round(ih * (y_pct / 100.0)))))
    cw = max(16, int(round(iw * (w_pct / 100.0))))
    ch = max(16, int(round(ih * (h_pct / 100.0))))
    x2 = min(iw, x1 + cw)
    y2 = min(ih, y1 + ch)
    return img[y1:y2, x1:x2].copy()
