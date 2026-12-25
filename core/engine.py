"""Classical OpenCV & NumPy image-processing filters and adjustments.

Preserves the original published Cartoonification methodology (grayscale,
median blur, adaptive thresholding, bilateral filtering, and bitwise masking)
while adding configurable parameters, 10 additional classical filters, and
non-destructive image adjustments.
"""

from typing import Any
import cv2
import numpy as np


def _ensure_odd(value: int, minimum: int = 3, maximum: int = 31) -> int:
    """Clamp an integer to [minimum, maximum] and ensure it is odd."""
    clamped = max(minimum, min(maximum, int(value)))
    if clamped % 2 == 0:
        clamped += 1 if clamped < maximum else -1
    return clamped


def _split_alpha(img: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
    """Separate BGR channels from optional alpha channel."""
    if img.ndim == 3 and img.shape[2] == 4:
        return img[:, :, :3], img[:, :, 3]
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR), None
    return img, None


def _merge_alpha(bgr: np.ndarray, alpha: np.ndarray | None) -> np.ndarray:
    """Re-attach alpha channel if present."""
    if alpha is not None:
        return cv2.merge([bgr[:, :, 0], bgr[:, :, 1], bgr[:, :, 2], alpha])
    return bgr


def classic_cartoon(img: np.ndarray, params: dict[str, Any] | None = None) -> np.ndarray:
    """Original published Cartoonification pipeline with configurable parameters.

    Pipeline:
        1. Convert BGR image to grayscale
        2. Apply median blur for noise reduction
        3. Detect edges using adaptive thresholding (MEAN_C)
        4. Apply bilateral filter to smooth color regions while keeping edges
        5. Combine smoothed colors with edge mask via bitwise_and
    """
    p = params or {}
    median_ksize = _ensure_odd(p.get("median_ksize", 5), 3, 15)
    edge_block_size = _ensure_odd(p.get("edge_block_size", 9), 3, 25)
    edge_c = max(1, min(25, int(p.get("edge_c", 9))))
    bilateral_d = max(3, min(15, int(p.get("bilateral_d", 9))))
    sigma_color = max(10, min(500, int(p.get("bilateral_sigma_color", 300))))
    sigma_space = max(10, min(500, int(p.get("bilateral_sigma_space", 300))))

    bgr, alpha = _split_alpha(img)

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.medianBlur(gray, median_ksize)

    edges = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_MEAN_C,
        cv2.THRESH_BINARY,
        edge_block_size,
        edge_c,
    )

    color = cv2.bilateralFilter(bgr, bilateral_d, sigma_color, sigma_space)
    cartoon = cv2.bitwise_and(color, color, mask=edges)
    return _merge_alpha(cartoon, alpha)


def _sharpen_luminance(bgr: np.ndarray, amount: float = 0.25) -> np.ndarray:
    """Apply subtle halo-free unsharp masking strictly to the LAB luminance channel."""
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    l_blur = cv2.GaussianBlur(l_ch, (0, 0), 1.0)
    l_sharp = cv2.addWeighted(l_ch, 1.0 + amount, l_blur, -amount, 0)
    return cv2.cvtColor(cv2.merge([l_sharp, a_ch, b_ch]), cv2.COLOR_LAB2BGR)


def smooth_cartoon(img: np.ndarray, params: dict[str, Any] | None = None) -> np.ndarray:
    """Multi-pass bilateral smoothing with K-means color quantization and crisp edges."""
    p = params or {}
    k_colors = max(4, min(24, int(p.get("color_levels", 12))))
    edge_block_size = _ensure_odd(p.get("edge_block_size", 9), 3, 25)

    bgr, alpha = _split_alpha(img)

    # Smooth via downsampled bilateral pyramid, then upscale with Lanczos4 for crispness
    small = cv2.pyrDown(bgr)
    for _ in range(3):
        small = cv2.bilateralFilter(small, 7, 50, 50)
    smoothed = cv2.resize(small, (bgr.shape[1], bgr.shape[0]), interpolation=cv2.INTER_LANCZOS4)

    # Fast K-means color quantization on smoothed image
    data = np.float32(smoothed).reshape((-1, 3))
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 12, 1.0)
    _, labels, centers = cv2.kmeans(
        data, k_colors, None, criteria, 3, cv2.KMEANS_PP_CENTERS
    )
    quantized = np.uint8(centers)[labels.flatten()].reshape(smoothed.shape)

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.medianBlur(gray, 3)
    edges = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, edge_block_size, 7
    )
    result = _sharpen_luminance(cv2.bitwise_and(quantized, quantized, mask=edges), 0.22)
    return _merge_alpha(result, alpha)


def pencil_sketch(img: np.ndarray, params: dict[str, Any] | None = None) -> np.ndarray:
    """Color pencil sketch using OpenCV's non-photorealistic pencilSketch."""
    p = params or {}
    sigma_s = max(10, min(200, int(p.get("sigma_s", 60))))
    sigma_r = max(0.01, min(1.0, float(p.get("sigma_r", 0.07))))
    shade_factor = max(0.01, min(0.1, float(p.get("shade_factor", 0.05))))

    bgr, alpha = _split_alpha(img)
    _, color_sketch = cv2.pencilSketch(
        bgr, sigma_s=sigma_s, sigma_r=sigma_r, shade_factor=shade_factor
    )
    return _merge_alpha(_sharpen_luminance(color_sketch, 0.25), alpha)


def grayscale_sketch(img: np.ndarray, params: dict[str, Any] | None = None) -> np.ndarray:
    """Graphite-style monochrome sketch using dodge blending."""
    p = params or {}
    blur_ksize = _ensure_odd(p.get("blur_ksize", 21), 5, 51)

    bgr, alpha = _split_alpha(img)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    inverted = 255 - gray
    blurred = cv2.GaussianBlur(inverted, (blur_ksize, blur_ksize), 0)
    sketch = cv2.divide(gray, 255 - blurred, scale=256.0)
    sketch_bgr = _sharpen_luminance(cv2.cvtColor(sketch, cv2.COLOR_GRAY2BGR), 0.25)
    return _merge_alpha(sketch_bgr, alpha)


def sepia_filter(img: np.ndarray, params: dict[str, Any] | None = None) -> np.ndarray:
    """Warm sepia tone using a standard 3x3 color transformation matrix."""
    bgr, alpha = _split_alpha(img)
    # Matrix expects RGB; convert or apply directly in BGR order
    kernel_bgr = np.array(
        [
            [0.131, 0.534, 0.272],
            [0.168, 0.686, 0.349],
            [0.189, 0.769, 0.393],
        ],
        dtype=np.float32,
    )
    transformed = cv2.transform(bgr.astype(np.float32), kernel_bgr)
    sepia = _sharpen_luminance(np.clip(transformed, 0, 255).astype(np.uint8), 0.20)
    return _merge_alpha(sepia, alpha)


def vintage_filter(img: np.ndarray, params: dict[str, Any] | None = None) -> np.ndarray:
    """Vintage film look with warm highlights, faded blacks, and subtle vignette."""
    bgr, alpha = _split_alpha(img)
    h, w = bgr.shape[:2]

    # Warm shift + lifted shadows
    out = bgr.astype(np.float32)
    out[:, :, 2] = out[:, :, 2] * 1.08 + 12  # Red boost
    out[:, :, 1] = out[:, :, 1] * 1.02 + 8   # Green slight boost
    out[:, :, 0] = out[:, :, 0] * 0.88 + 10  # Blue soften

    # Radial vignette mask
    x_kernel = cv2.getGaussianKernel(w, w * 0.45)
    y_kernel = cv2.getGaussianKernel(h, h * 0.45)
    mask = y_kernel @ x_kernel.T
    mask = mask / mask.max()
    mask = 0.55 + 0.45 * mask  # Subtle edge darkening

    out = out * mask[:, :, np.newaxis]
    result = _sharpen_luminance(np.clip(out, 0, 255).astype(np.uint8), 0.20)
    return _merge_alpha(result, alpha)


def black_and_white(img: np.ndarray, params: dict[str, Any] | None = None) -> np.ndarray:
    """High-contrast monochrome conversion with subtle S-curve."""
    bgr, alpha = _split_alpha(img)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    bw_bgr = _sharpen_luminance(cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR), 0.25)
    return _merge_alpha(bw_bgr, alpha)


def edge_detection(img: np.ndarray, params: dict[str, Any] | None = None) -> np.ndarray:
    """Clean Canny edge detection rendered as crisp ink lines."""
    p = params or {}
    low = max(10, min(200, int(p.get("canny_low", 60))))
    high = max(low + 20, min(300, int(p.get("canny_high", 150))))

    bgr, alpha = _split_alpha(img)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    edges = cv2.Canny(blurred, low, high)
    # Invert so edges appear as clean dark ink on white paper
    ink = 255 - edges
    ink_bgr = cv2.cvtColor(ink, cv2.COLOR_GRAY2BGR)
    return _merge_alpha(ink_bgr, alpha)


def watercolor_effect(img: np.ndarray, params: dict[str, Any] | None = None) -> np.ndarray:
    """Watercolor-style stylization using edge-preserving smoothing."""
    p = params or {}
    sigma_s = max(10, min(200, int(p.get("sigma_s", 60))))
    sigma_r = max(0.1, min(1.0, float(p.get("sigma_r", 0.45))))

    bgr, alpha = _split_alpha(img)
    styled = cv2.stylization(bgr, sigma_s=sigma_s, sigma_r=sigma_r)
    detail = cv2.detailEnhance(bgr, sigma_s=8, sigma_r=0.12)
    crisp_water = _sharpen_luminance(cv2.addWeighted(styled, 0.85, detail, 0.15, 0), 0.20)
    return _merge_alpha(crisp_water, alpha)


def pop_art_filter(img: np.ndarray, params: dict[str, Any] | None = None) -> np.ndarray:
    """Bold posterized Pop Art effect with saturated palette and dark outlines."""
    bgr, alpha = _split_alpha(img)

    # Boost saturation first
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * 1.65, 0, 255)
    hsv[:, :, 2] = np.clip(hsv[:, :, 2] * 1.1, 0, 255)
    vivid = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

    # Posterize to clean color bands
    step = 48
    posterized = ((vivid // step) * step + step // 2).clip(0, 255).astype(np.uint8)

    # Add bold ink edges
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.medianBlur(gray, 3)
    edges = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 9, 7
    )
    pop = _sharpen_luminance(cv2.bitwise_and(posterized, posterized, mask=edges), 0.25)
    return _merge_alpha(pop, alpha)


def enhance_hd_clarity(img: np.ndarray, strength: float = 1.0) -> np.ndarray:
    """Boost local detail, micro-contrast, and edge crispness using pure OpenCV.

    Operates primarily on luminance to maximize photorealistic clarity without
    amplifying chroma noise, requiring zero external model downloads.
    """
    bgr, alpha = _split_alpha(img)
    s = max(0.2, min(2.0, float(strength)))

    # 1. Fine edge-preserving detail boost
    detail = cv2.detailEnhance(bgr, sigma_s=8, sigma_r=0.12)
    blended = cv2.addWeighted(bgr, max(0.0, 1.0 - 0.50 * s), detail, min(1.0, 0.50 * s), 0)

    # 2. Luminance-only CLAHE + multi-scale unsharp mask (prevents color artifacts)
    lab = cv2.cvtColor(blended, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_cl = clahe.apply(l_ch)
    l_mix = cv2.addWeighted(l_ch, 0.40, l_cl, 0.60, 0)

    # Fine-detail sharpening on L channel
    l_blur = cv2.GaussianBlur(l_mix, (0, 0), 1.0)
    l_crisp = cv2.addWeighted(l_mix, 1.0 + 0.65 * s, l_blur, -0.65 * s, 0)

    crisp = cv2.cvtColor(cv2.merge([l_crisp, a_ch, b_ch]), cv2.COLOR_LAB2BGR)
    return _merge_alpha(crisp, alpha)


def realistic_hd(img: np.ndarray, params: dict[str, Any] | None = None) -> np.ndarray:
    """Photorealistic HD clarity filter: local contrast, micro-detail, and natural vibrance."""
    p = params or {}
    clarity = max(0.5, min(2.0, float(p.get("clarity", 1.25))))

    bgr, alpha = _split_alpha(img)

    # 1. Light edge-preserving denoise to remove sensor grain before sharpening
    clean = cv2.bilateralFilter(bgr, 5, 20, 20)

    # 2. Luminance-domain local contrast ("Clarity" midtone punch) + fine sharpening
    lab = cv2.cvtColor(clean, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)

    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
    l_clahe = clahe.apply(l_ch)
    l_base = cv2.addWeighted(l_ch, 0.35, l_clahe, 0.65, 0)

    # Mid-radius local contrast (halo-free clarity)
    l_mid = cv2.GaussianBlur(l_base, (0, 0), 6.0)
    l_clarity = cv2.addWeighted(l_base, 1.0 + 0.30 * clarity, l_mid, -0.30 * clarity, 0)

    # Fine-radius micro-detail sharpening
    l_fine = cv2.GaussianBlur(l_clarity, (0, 0), 1.0)
    l_sharp = cv2.addWeighted(l_clarity, 1.0 + 0.70 * clarity, l_fine, -0.70 * clarity, 0)

    hd_bgr = cv2.cvtColor(cv2.merge([l_sharp, a_ch, b_ch]), cv2.COLOR_LAB2BGR)

    # 3. Gentle natural vibrance (boosts muted tones without oversaturating)
    hsv = cv2.cvtColor(hd_bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    sat = hsv[:, :, 1] / 255.0
    boost = 1.0 + 0.18 * (1.0 - sat)
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * boost, 0, 255)
    result = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

    return _merge_alpha(result, alpha)


def hd_cartoon(img: np.ndarray, params: dict[str, Any] | None = None) -> np.ndarray:
    """High-definition cartoon with crisp XDoG/Canny ink lines and preserved fine detail."""
    p = params or {}
    edge_strength = max(0.3, min(1.0, float(p.get("edge_strength", 0.85))))

    bgr, alpha = _split_alpha(img)

    # Edge-preserving recursive smoothing keeps eyes/hair/edges sharp
    smooth = cv2.edgePreservingFilter(bgr, flags=cv2.RECURS_FILTER, sigma_s=35, sigma_r=0.22)
    detail = cv2.detailEnhance(smooth, sigma_s=8, sigma_r=0.12)
    color_base = cv2.addWeighted(smooth, 0.6, detail, 0.4, 0)

    # Clean Difference-of-Gaussians (DoG) line extraction (avoids adaptiveThreshold speckles)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    g1 = cv2.GaussianBlur(gray, (0, 0), 0.9)
    g2 = cv2.GaussianBlur(gray, (0, 0), 2.2)
    dog = g1.astype(np.float32) - 0.96 * g2.astype(np.float32)
    line_mask = np.where(dog < -2.2, 0.0, 1.0).astype(np.float32)
    line_mask = cv2.GaussianBlur(line_mask, (3, 3), 0)

    # Blend clean ink lines softly and sharpen luminance detail
    ink = 1.0 - edge_strength * (1.0 - line_mask)
    cartoon = np.clip(color_base.astype(np.float32) * ink[:, :, np.newaxis], 0, 255).astype(np.uint8)
    return _merge_alpha(_sharpen_luminance(cartoon, 0.30), alpha)


def anime_converter(img: np.ndarray, params: dict[str, Any] | None = None) -> np.ndarray:
    """Pure OpenCV & NumPy Anime Image Converter (cel-shading + fine ink + highlight bloom)."""
    p = params or {}
    vibrance = max(1.0, min(1.8, float(p.get("vibrance", 1.32))))

    bgr, alpha = _split_alpha(img)

    # 1. Anime color grading: richer saturation and clean bright tones
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * vibrance, 0, 255)
    hsv[:, :, 2] = np.clip(hsv[:, :, 2] * 1.06 + 4, 0, 255)
    vivid = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

    # 2. Cel-shaded color planes via edge-preserving filter + gentle quantization blend
    cel_smooth = cv2.edgePreservingFilter(vivid, flags=cv2.RECURS_FILTER, sigma_s=45, sigma_r=0.28)
    cel_smooth = cv2.bilateralFilter(cel_smooth, 7, 45, 45)
    step = 24
    quant = ((cel_smooth // step) * step + step // 2).clip(0, 255).astype(np.uint8)
    cel = cv2.addWeighted(cel_smooth, 0.72, quant, 0.28, 0)

    # 3. Fine anime ink line art using DoG + Canny fusion
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    g1 = cv2.GaussianBlur(gray, (0, 0), 0.8)
    g2 = cv2.GaussianBlur(gray, (0, 0), 2.0)
    dog = g1.astype(np.float32) - 0.97 * g2.astype(np.float32)
    dog_edges = (dog < -2.4).astype(np.uint8) * 255
    canny_edges = cv2.Canny(cv2.GaussianBlur(gray, (3, 3), 0), 75, 175)
    combined_edges = cv2.bitwise_or(dog_edges, canny_edges)
    # Anti-alias & soften ink lines using warm dark charcoal-brown instead of harsh black
    edge_alpha = cv2.GaussianBlur(combined_edges.astype(np.float32) / 255.0, (3, 3), 0) * 0.78
    ink_color = np.array([32, 24, 38], dtype=np.float32)  # Deep anime ink tone (BGR)
    cel_f = cel.astype(np.float32)
    lined = cel_f * (1.0 - edge_alpha[:, :, np.newaxis]) + ink_color * edge_alpha[:, :, np.newaxis]

    # 4. Subtle anime highlight bloom
    lum = cv2.cvtColor(vivid, cv2.COLOR_BGR2GRAY)
    highlights = np.where(lum > 205, (lum - 205) / 50.0, 0.0).astype(np.float32)
    bloom = cv2.GaussianBlur(lined * highlights[:, :, np.newaxis], (0, 0), 9.0)
    anime = np.clip(lined + bloom * 0.28, 0, 255).astype(np.uint8)

    return _merge_alpha(_sharpen_luminance(anime, 0.30), alpha)


def ghibli_illustration(img: np.ndarray, params: dict[str, Any] | None = None) -> np.ndarray:
    """Warm painterly storybook / Ghibli-inspired illustration using pure OpenCV & NumPy."""
    bgr, alpha = _split_alpha(img)

    # 1. Warm golden-hour color balance & lifted soft shadows
    warm = bgr.astype(np.float32)
    warm[:, :, 2] = warm[:, :, 2] * 1.07 + 8   # Warm reds
    warm[:, :, 1] = warm[:, :, 1] * 1.04 + 6   # Lush greens
    warm[:, :, 0] = warm[:, :, 0] * 0.94 + 4   # Soften harsh blues
    warm_u8 = np.clip(warm, 0, 255).astype(np.uint8)

    # Boost natural vibrance in HSV
    hsv = cv2.cvtColor(warm_u8, cv2.COLOR_BGR2HSV).astype(np.float32)
    sat = hsv[:, :, 1] / 255.0
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * (1.15 + 0.25 * (1.0 - sat)), 0, 255)
    vivid = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

    # 2. Painterly brush-smooth surface while keeping facial & object edges crisp
    painted = cv2.edgePreservingFilter(vivid, flags=cv2.RECURS_FILTER, sigma_s=48, sigma_r=0.26)
    painted = cv2.bilateralFilter(painted, 7, 35, 35)

    # 3. Delicate warm-sepia ink outlines (not harsh black)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    g1 = cv2.GaussianBlur(gray, (0, 0), 0.9)
    g2 = cv2.GaussianBlur(gray, (0, 0), 2.1)
    dog = g1.astype(np.float32) - 0.97 * g2.astype(np.float32)
    edge_alpha = cv2.GaussianBlur((dog < -2.3).astype(np.float32), (3, 3), 0) * 0.62
    ink_bgr = np.array([38, 42, 62], dtype=np.float32)
    lined = painted.astype(np.float32) * (1.0 - edge_alpha[:, :, np.newaxis]) + ink_bgr * edge_alpha[:, :, np.newaxis]

    # 4. Soft sunlit atmospheric bloom on highlights
    lum = cv2.cvtColor(vivid, cv2.COLOR_BGR2GRAY)
    highlights = np.where(lum > 195, (lum - 195) / 60.0, 0.0).astype(np.float32)
    bloom = cv2.GaussianBlur(lined * highlights[:, :, np.newaxis], (0, 0), 12.0)
    result = np.clip(lined + bloom * 0.30, 0, 255).astype(np.uint8)

    return _merge_alpha(_sharpen_luminance(result, 0.25), alpha)


def comic_halftone(img: np.ndarray, params: dict[str, Any] | None = None) -> np.ndarray:
    """Graphic-novel comic style with bold ink edges and clean halftone dot shading."""
    bgr, alpha = _split_alpha(img)
    h, w = bgr.shape[:2]

    # Clean smoothed color base
    smooth = cv2.bilateralFilter(bgr, 7, 50, 50)
    poster = ((smooth // 32) * 32 + 16).clip(0, 255).astype(np.uint8)

    # Subtle halftone dot grid modulated by shadow luminance
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    step = 6
    yy, xx = np.mgrid[0:h, 0:w]
    grid = ((np.sin(xx * np.pi / step) * np.sin(yy * np.pi / step)) + 1.0) * 0.5
    shadow_weight = np.clip((180.0 - gray.astype(np.float32)) / 180.0, 0.0, 0.55)
    halftone_mask = 1.0 - (shadow_weight * (grid < 0.32).astype(np.float32) * 0.45)

    # Crisp ink outlines
    edges = cv2.Canny(cv2.GaussianBlur(gray, (3, 3), 0), 70, 160)
    edge_mask = 1.0 - (cv2.GaussianBlur(edges.astype(np.float32) / 255.0, (3, 3), 0) * 0.85)

    combined = poster.astype(np.float32) * halftone_mask[:, :, np.newaxis] * edge_mask[:, :, np.newaxis]
    return _merge_alpha(_sharpen_luminance(np.clip(combined, 0, 255).astype(np.uint8), 0.25), alpha)


def pixel_art(img: np.ndarray, params: dict[str, Any] | None = None) -> np.ndarray:
    """Crisp retro pixel-art stylization with palette quantization."""
    p = params or {}
    pixel_size = max(4, min(20, int(p.get("pixel_size", 8))))

    bgr, alpha = _split_alpha(img)
    h, w = bgr.shape[:2]
    small_w = max(16, w // pixel_size)
    small_h = max(16, h // pixel_size)

    tiny = cv2.resize(bgr, (small_w, small_h), interpolation=cv2.INTER_AREA)
    # Quantize to 24-step retro palette
    quant = ((tiny // 24) * 24 + 12).clip(0, 255).astype(np.uint8)
    pix = cv2.resize(quant, (w, h), interpolation=cv2.INTER_NEAREST)
    return _merge_alpha(pix, alpha)


def oil_painting_effect(img: np.ndarray, params: dict[str, Any] | None = None) -> np.ndarray:
    """CPU-friendly oil-painting-style effect using bilateral + detail preservation."""
    bgr, alpha = _split_alpha(img)

    # Multi-pass edge-preserving smoothing creates brush-stroke regions
    smoothed = bgr.copy()
    for _ in range(3):
        smoothed = cv2.bilateralFilter(smoothed, 9, 65, 65)

    # Subtle color quantization for paint-dab uniformity + crisp brush edges
    quantized = ((smoothed // 16) * 16 + 8).clip(0, 255).astype(np.uint8)
    blended = cv2.addWeighted(smoothed, 0.55, quantized, 0.45, 0)
    return _merge_alpha(_sharpen_luminance(blended, 0.25), alpha)


FILTERS: dict[str, dict[str, Any]] = {
    "none": {"label": "Original (No Filter)", "fn": lambda img, p=None: img.copy()},
    "hd_cartoon": {"label": "Cartoonify (HD)", "fn": hd_cartoon},
    "classic_cartoon": {"label": "Cartoonify (Original Research)", "fn": classic_cartoon},
}


def apply_filter(
    img: np.ndarray, filter_name: str, params: dict[str, Any] | None = None
) -> np.ndarray:
    """Apply a named classical CV filter to an image."""
    entry = FILTERS.get(filter_name)
    if entry is None:
        raise ValueError(f"Unknown filter: {filter_name}")
    return entry["fn"](img, params)


def apply_adjustments(img: np.ndarray, adjustments: dict[str, Any] | None) -> np.ndarray:
    """Apply non-destructive image adjustments while preserving alpha if present."""
    if not adjustments:
        return img

    bgr, alpha = _split_alpha(img)
    out = bgr.astype(np.float32)

    brightness = float(adjustments.get("brightness", 0))  # -100 to 100
    contrast = float(adjustments.get("contrast", 1.0))    # 0.5 to 2.0
    saturation = float(adjustments.get("saturation", 1.0))  # 0.0 to 2.0
    sharpness = float(adjustments.get("sharpness", 0.0))  # 0.0 to 2.0
    blur_amount = int(adjustments.get("blur", 0))         # 0 to 15
    grayscale = bool(adjustments.get("grayscale", False))
    rotation = int(adjustments.get("rotation", 0)) % 360
    flip_h = bool(adjustments.get("flip_h", False))
    flip_v = bool(adjustments.get("flip_v", False))

    # Brightness & Contrast
    if brightness != 0 or contrast != 1.0:
        out = (out - 127.5) * contrast + 127.5 + brightness
        out = np.clip(out, 0, 255)

    out_u8 = out.astype(np.uint8)

    # Saturation
    if saturation != 1.0 and not grayscale:
        hsv = cv2.cvtColor(out_u8, cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[:, :, 1] = np.clip(hsv[:, :, 1] * saturation, 0, 255)
        out_u8 = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

    # Grayscale
    if grayscale:
        g = cv2.cvtColor(out_u8, cv2.COLOR_BGR2GRAY)
        out_u8 = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)

    # Blur
    if blur_amount > 0:
        k = _ensure_odd(blur_amount * 2 + 1, 3, 31)
        out_u8 = cv2.GaussianBlur(out_u8, (k, k), 0)

    # Sharpness (Unsharp mask)
    if sharpness > 0.0:
        blurred = cv2.GaussianBlur(out_u8, (0, 0), 2.0)
        out_u8 = cv2.addWeighted(out_u8, 1.0 + sharpness, blurred, -sharpness, 0)

    result = _merge_alpha(out_u8, alpha)

    # Geometric transforms (affect alpha too)
    if flip_h:
        result = cv2.flip(result, 1)
    if flip_v:
        result = cv2.flip(result, 0)

    if rotation == 90:
        result = cv2.rotate(result, cv2.ROTATE_90_CLOCKWISE)
    elif rotation == 180:
        result = cv2.rotate(result, cv2.ROTATE_180)
    elif rotation == 270:
        result = cv2.rotate(result, cv2.ROTATE_90_COUNTERCLOCKWISE)
    elif rotation != 0:
        h, w = result.shape[:2]
        matrix = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), -rotation, 1.0)
        result = cv2.warpAffine(
            result, matrix, (w, h), borderMode=cv2.BORDER_REFLECT_101
        )

    return result
