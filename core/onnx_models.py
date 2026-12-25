"""Optional ONNX Runtime inference for AnimeGANv3 and Super-Resolution models.

Runs on CPU by default via onnxruntime (and uses CUDAExecutionProvider if
onnxruntime-gpu is installed). All models are optional; the application works
without them using classical OpenCV filters.
"""

import gc
import os
import threading
from typing import Any

import cv2
import numpy as np

try:
    import onnxruntime as ort
except ImportError:  # pragma: no cover
    ort = None


MODEL_SPECS: dict[str, dict[str, str]] = {
    "whitebox": {
        "filename": "whitebox_cartoonizer.onnx",
        "label": "White-box Cartoonify (ONNX)",
        "url": "https://huggingface.co/spaces/sayakpaul/cartoonizer-demo-onnx/resolve/main/cartoonizer.onnx",
    },
    "anime_hayao": {
        "filename": "AnimeGANv3_Hayao_36.onnx",
        "label": "AnimeGANv3 Hayao (ONNX)",
        "url": "https://github.com/TachibanaYoshino/AnimeGANv3/releases/download/v1.1.0/AnimeGANv3_Hayao_36.onnx",
    },
    "anime_shinkai": {
        "filename": "AnimeGANv3_Shinkai_37.onnx",
        "label": "AnimeGANv3 Shinkai (ONNX)",
        "url": "https://github.com/TachibanaYoshino/AnimeGANv3/releases/download/v1.1.0/AnimeGANv3_Shinkai_37.onnx",
    },
    "super_res_x2": {
        "filename": "realesr-general-x4v3.onnx",
        "label": "Real-ESRGAN Clarity (ONNX)",
        "url": "https://huggingface.co/Heliosoph/realesrgan-onnx/resolve/main/realesr-general-x4v3.onnx",
    },
    "u2netp": {
        "filename": "u2netp.onnx",
        "label": "U2NetP Background Matting (ONNX)",
        "url": "https://huggingface.co/edgetools/u2netp/resolve/main/u2netp.onnx",
    },
}

_SESSION_CACHE: dict[str, Any] = {}
_SESSION_LOCK = threading.Lock()


class ModelNotInstalledError(FileNotFoundError):
    """Raised when an optional ONNX model file has not been downloaded yet."""


def get_available_models(models_dir: str) -> dict[str, dict[str, Any]]:
    """Return installation status for each optional ONNX model."""
    status: dict[str, dict[str, Any]] = {}
    for key, spec in MODEL_SPECS.items():
        path = os.path.join(models_dir, spec["filename"])
        exists = os.path.isfile(path) and os.path.getsize(path) > 1024
        status[key] = {
            "key": key,
            "label": spec["label"],
            "filename": spec["filename"],
            "installed": exists,
            "size_mb": round(os.path.getsize(path) / (1024 * 1024), 2) if exists else 0.0,
        }
    return status


def _get_session(model_path: str) -> Any:
    if ort is None:
        raise RuntimeError("onnxruntime is not installed.")
    with _SESSION_LOCK:
        session = _SESSION_CACHE.get(model_path)
        if session is None:
            # Keep only 1 ONNX model in memory at a time for 512 MB cloud containers
            if _SESSION_CACHE:
                _SESSION_CACHE.clear()
                gc.collect()
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 1
            opts.inter_op_num_threads = 1
            opts.enable_cpu_mem_arena = False
            opts.enable_mem_pattern = False
            providers = [
                p
                for p in ("CUDAExecutionProvider", "CPUExecutionProvider")
                if p in ort.get_available_providers()
            ]
            session = ort.InferenceSession(model_path, opts, providers=providers or ["CPUExecutionProvider"])
            _SESSION_CACHE[model_path] = session
        return session


def _round_to_multiple(val: int, base: int = 32) -> int:
    return max(base, int(round(val / base)) * base)


def run_animegan_onnx(
    img: np.ndarray, models_dir: str, model_key: str, max_infer_dim: int = 1024
) -> np.ndarray:
    """Run AnimeGANv3 ONNX style transfer on a BGR or BGRA image.

    Time complexity: O(H_in * W_in) where max(H_in, W_in) <= max_infer_dim.
    Space complexity: O(H_in * W_in) working tensor + O(H * W) output buffer.
    """
    spec = MODEL_SPECS[model_key]
    model_path = os.path.join(models_dir, spec["filename"])
    if not os.path.isfile(model_path) or os.path.getsize(model_path) < 1024:
        raise ModelNotInstalledError(
            f"Optional model '{spec['filename']}' is not installed. "
            "Run 'python scripts/download_models.py' to download free ONNX weights."
        )

    has_alpha = img.ndim == 3 and img.shape[2] == 4
    alpha = img[:, :, 3] if has_alpha else None
    bgr = img[:, :, :3] if has_alpha else img

    orig_h, orig_w = bgr.shape[:2]
    scale = min(1.0, float(max_infer_dim) / max(orig_h, orig_w))
    in_w = _round_to_multiple(int(orig_w * scale), 32)
    in_h = _round_to_multiple(int(orig_h * scale), 32)

    resized = cv2.resize(bgr, (in_w, in_h), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 127.5 - 1.0
    tensor = np.expand_dims(rgb, axis=0)

    session = _get_session(model_path)
    input_name = session.get_inputs()[0].name
    outputs = session.run(None, {input_name: tensor})

    out = np.squeeze(outputs[0], axis=0)
    out = np.clip((out + 1.0) * 127.5, 0, 255).astype(np.uint8)
    out_bgr = cv2.cvtColor(out, cv2.COLOR_RGB2BGR)
    out_bgr = cv2.resize(out_bgr, (orig_w, orig_h), interpolation=cv2.INTER_LANCZOS4)

    # Subtle luminance crispness pass for sharp anime linework
    lab = cv2.cvtColor(out_bgr, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    l_blur = cv2.GaussianBlur(l_ch, (0, 0), 1.0)
    l_crisp = cv2.addWeighted(l_ch, 1.35, l_blur, -0.35, 0)
    out_bgr = cv2.cvtColor(cv2.merge([l_crisp, a_ch, b_ch]), cv2.COLOR_LAB2BGR)

    return _merge_alpha(out_bgr, alpha) if False else (
        cv2.merge([out_bgr[:, :, 0], out_bgr[:, :, 1], out_bgr[:, :, 2], alpha])
        if alpha is not None
        else out_bgr
    )


def run_whitebox_onnx(
    img: np.ndarray, models_dir: str, max_infer_dim: int = 960
) -> np.ndarray:
    """Run White-box Cartoonization ONNX model on a BGR or BGRA image.

    Time complexity: O(H_in * W_in) where max(H_in, W_in) <= max_infer_dim.
    Space complexity: O(H_in * W_in) working tensor.
    """
    spec = MODEL_SPECS["whitebox"]
    model_path = os.path.join(models_dir, spec["filename"])
    if not os.path.isfile(model_path) or os.path.getsize(model_path) < 1024:
        raise ModelNotInstalledError(
            f"Optional model '{spec['filename']}' is not installed. "
            "Run 'python scripts/download_models.py' to download free ONNX weights."
        )

    has_alpha = img.ndim == 3 and img.shape[2] == 4
    alpha = img[:, :, 3] if has_alpha else None
    bgr = img[:, :, :3] if has_alpha else img

    orig_h, orig_w = bgr.shape[:2]
    scale = min(1.0, float(max_infer_dim) / max(orig_h, orig_w))
    in_w = _round_to_multiple(int(orig_w * scale), 8)
    in_h = _round_to_multiple(int(orig_h * scale), 8)

    resized = cv2.resize(bgr, (in_w, in_h), interpolation=cv2.INTER_AREA)
    inp = (resized.astype(np.float32) / 127.5) - 1.0
    tensor = np.expand_dims(inp, axis=0)

    session = _get_session(model_path)
    input_name = session.get_inputs()[0].name
    outputs = session.run(None, {input_name: tensor})

    out = np.squeeze(outputs[0], axis=0)
    out = np.clip((out + 1.0) * 127.5, 0, 255).astype(np.uint8)
    out_bgr = cv2.resize(out, (orig_w, orig_h), interpolation=cv2.INTER_LANCZOS4)

    lab = cv2.cvtColor(out_bgr, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    l_blur = cv2.GaussianBlur(l_ch, (0, 0), 1.0)
    l_crisp = cv2.addWeighted(l_ch, 1.30, l_blur, -0.30, 0)
    out_bgr = cv2.cvtColor(cv2.merge([l_crisp, a_ch, b_ch]), cv2.COLOR_LAB2BGR)

    if alpha is not None:
        return cv2.merge([out_bgr[:, :, 0], out_bgr[:, :, 1], out_bgr[:, :, 2], alpha])
    return out_bgr


def run_super_res_onnx(img: np.ndarray, models_dir: str) -> np.ndarray:
    """Run optional ONNX 2x Super-Resolution model for detail restoration."""
    spec = MODEL_SPECS["super_res_x2"]
    model_path = os.path.join(models_dir, spec["filename"])
    if not os.path.isfile(model_path) or os.path.getsize(model_path) < 1024:
        raise ModelNotInstalledError(
            f"Optional model '{spec['filename']}' is not installed. "
            "Run 'python scripts/download_models.py' to download free ONNX weights."
        )

    has_alpha = img.ndim == 3 and img.shape[2] == 4
    alpha = img[:, :, 3] if has_alpha else None
    bgr = img[:, :, :3] if has_alpha else img

    # Cap input so upscaling stays within laptop memory & CPU bounds
    h, w = bgr.shape[:2]
    if max(h, w) > 640:
        s = 640.0 / max(h, w)
        bgr = cv2.resize(bgr, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)

    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    tensor = np.expand_dims(np.transpose(rgb, (2, 0, 1)), axis=0)

    session = _get_session(model_path)
    input_name = session.get_inputs()[0].name
    outputs = session.run(None, {input_name: tensor})

    out = np.squeeze(outputs[0], axis=0)
    out = np.transpose(out, (1, 2, 0))
    out = np.clip(out * 255.0, 0, 255).astype(np.uint8)
    out_bgr = cv2.cvtColor(out, cv2.COLOR_RGB2BGR)

    # Subtle micro-sharpening on luminance for maximum HD clarity
    lab = cv2.cvtColor(out_bgr, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    l_blur = cv2.GaussianBlur(l_ch, (0, 0), 1.0)
    l_crisp = cv2.addWeighted(l_ch, 1.25, l_blur, -0.25, 0)
    out_bgr = cv2.cvtColor(cv2.merge([l_crisp, a_ch, b_ch]), cv2.COLOR_LAB2BGR)

    if alpha is not None:
        alpha_up = cv2.resize(alpha, (out_bgr.shape[1], out_bgr.shape[0]), interpolation=cv2.INTER_LINEAR)
        return cv2.merge([out_bgr[:, :, 0], out_bgr[:, :, 1], out_bgr[:, :, 2], alpha_up])
    return out_bgr


def run_u2netp_mask(bgr: np.ndarray, models_dir: str) -> np.ndarray | None:
    """Return a [0, 255] foreground alpha mask using optional U2NetP ONNX, or None if missing."""
    spec = MODEL_SPECS["u2netp"]
    model_path = os.path.join(models_dir, spec["filename"])
    if not os.path.isfile(model_path) or os.path.getsize(model_path) < 1024:
        return None

    h, w = bgr.shape[:2]
    input_size = 320
    resized = cv2.resize(bgr, (input_size, input_size), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    norm = (rgb - mean) / std
    blob = np.expand_dims(np.transpose(norm, (2, 0, 1)), axis=0).astype(np.float32)

    session = _get_session(model_path)
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name
    pred = np.array(session.run([output_name], {input_name: blob})[0]).squeeze()

    min_v, max_v = float(np.min(pred)), float(np.max(pred))
    if max_v - min_v > 1e-6:
        pred = (pred - min_v) / (max_v - min_v)
    mask_u8 = np.clip(pred * 255.0, 0, 255).astype(np.uint8)
    return cv2.resize(mask_u8, (w, h), interpolation=cv2.INTER_LANCZOS4)
