"""Zero-DB JSON API, private preview, immediate clear, and secure download routes."""

import json
import os
from typing import Any
import uuid

from flask import Blueprint, current_app, jsonify, request, send_file, url_for

from core.engine import FILTERS
from core.onnx_models import ModelNotInstalledError, get_available_models
from core.pipeline import load_image_exif_safe, run_pipeline
from services.batch import process_batch
from services.storage import (
    UploadValidationError,
    cleanup_old_files,
    safe_join,
    validate_and_save_upload,
)


api_bp = Blueprint("api", __name__)

ALLOWED_FILTER_IDS = set(FILTERS.keys()) | {
    "whitebox_onnx",
    "anime_hayao_onnx",
    "anime_shinkai_onnx",
    "super_res_onnx",
}


def _parse_json_field(raw: Any, default: Any) -> Any:
    if isinstance(raw, (dict, list)):
        return raw
    if isinstance(raw, str) and raw.strip():
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return default
    return default


@api_bp.route("/api/health", methods=["GET"])
def health():
    """Health check endpoint."""
    return jsonify({"status": "ok", "app": current_app.config["APP_NAME"], "zero_db": True})


@api_bp.route("/api/models", methods=["GET"])
def list_models():
    """Return status of optional neural models."""
    return jsonify({"models": get_available_models(current_app.config["MODELS_FOLDER"])})


@api_bp.route("/api/upload", methods=["POST"])
def upload_image():
    """Validate and store an uploaded image in private ephemeral storage."""
    cleanup_old_files(
        [current_app.config["UPLOAD_FOLDER"], current_app.config["OUTPUT_FOLDER"]],
        current_app.config["FILE_RETENTION_SECONDS"],
    )

    file_storage = request.files.get("image")
    try:
        saved_name, saved_path, original_name = validate_and_save_upload(
            file_storage=file_storage,
            upload_dir=current_app.config["UPLOAD_FOLDER"],
            allowed_exts=current_app.config["ALLOWED_EXTENSIONS"],
            max_bytes=current_app.config["MAX_CONTENT_LENGTH"],
        )
        img = load_image_exif_safe(saved_path)
        h, w = img.shape[:2]
    except UploadValidationError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception:
        return jsonify({"error": "Failed to read the uploaded image."}), 400

    return jsonify(
        {
            "upload_filename": saved_name,
            "original_name": original_name,
            "preview_url": url_for("api.preview_upload", filename=saved_name),
            "width": int(w),
            "height": int(h),
        }
    )


@api_bp.route("/api/process", methods=["POST"])
def process_image_route():
    """Process an uploaded image using strict allowlisted parameters."""
    payload = request.get_json(silent=True) or {}
    upload_filename = str(payload.get("upload_filename", ""))
    filter_name = str(payload.get("filter_name", "whitebox_onnx"))
    filter_params = payload.get("filter_params") or {}
    adjustments = payload.get("adjustments") or {}
    cv_tool = payload.get("cv_tool") or None
    cv_params = payload.get("cv_params") or {}
    output_format = str(payload.get("output_format", "png")).lower().strip()
    try:
        quality = max(10, min(100, int(payload.get("quality", 92))))
    except (TypeError, ValueError):
        quality = 92
    hd_clarity = bool(payload.get("hd_clarity", True))
    try:
        filter_strength = max(0.1, min(1.0, float(payload.get("filter_strength", 1.0))))
    except (TypeError, ValueError):
        filter_strength = 1.0
    mode = str(payload.get("mode", "export")).lower().strip()
    is_preview = mode == "preview"

    if filter_name not in ALLOWED_FILTER_IDS:
        return jsonify({"error": "Invalid style selection."}), 400

    if output_format == "jpeg":
        output_format = "jpg"
    if output_format not in {"png", "jpg", "webp"}:
        return jsonify({"error": "Unsupported output format. Use png, jpg, or webp."}), 400

    try:
        input_path = safe_join(current_app.config["UPLOAD_FOLDER"], upload_filename)
    except ValueError:
        return jsonify({"error": "Invalid upload identifier."}), 400

    if not os.path.isfile(input_path):
        return jsonify({"error": "Uploaded image not found or expired. Please re-upload."}), 404

    effective_format = "png" if cv_tool == "bg_remove" else output_format
    out_filename = f"{uuid.uuid4().hex[:12]}_processed.{effective_format}"
    try:
        output_path = safe_join(current_app.config["OUTPUT_FOLDER"], out_filename)
    except ValueError:
        return jsonify({"error": "Could not construct safe output path."}), 500

    target_max_dim = (
        current_app.config["PREVIEW_MAX_DIMENSION"]
        if is_preview
        else current_app.config["MAX_IMAGE_DIMENSION"]
    )

    try:
        meta = run_pipeline(
            input_path=input_path,
            output_path=output_path,
            filter_name=filter_name,
            filter_params=filter_params,
            adjustments=adjustments,
            cv_tool=cv_tool,
            cv_params=cv_params,
            output_format=effective_format,
            quality=quality,
            max_dim=target_max_dim,
            hd_clarity=hd_clarity,
            models_dir=current_app.config["MODELS_FOLDER"],
            preview_mode=is_preview,
            filter_strength=filter_strength,
        )
    except ModelNotInstalledError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception:
        return jsonify({"error": "Image processing failed. Please try different settings."}), 500

    return jsonify(
        {
            "output_filename": out_filename,
            "output_url": url_for("api.preview_output", filename=out_filename),
            "download_url": url_for("api.download_file", filename=out_filename),
            **meta,
        }
    )


@api_bp.route("/api/clear", methods=["POST"])
def clear_ephemeral_files():
    """Immediately delete a user's temporary upload and output files from disk."""
    payload = request.get_json(silent=True) or {}
    removed = 0
    for key, folder in (
        ("upload_filename", current_app.config["UPLOAD_FOLDER"]),
        ("output_filename", current_app.config["OUTPUT_FOLDER"]),
    ):
        fname = payload.get(key)
        if not fname or not isinstance(fname, str):
            continue
        try:
            target = safe_join(folder, fname)
            if os.path.isfile(target):
                os.remove(target)
                removed += 1
        except (ValueError, OSError):
            continue
    return jsonify({"removed": removed})


@api_bp.route("/api/batch", methods=["POST"])
def batch_process_route():
    """Process multiple uploaded images and return individual results plus a ZIP download."""
    cleanup_old_files(
        [current_app.config["UPLOAD_FOLDER"], current_app.config["OUTPUT_FOLDER"]],
        current_app.config["FILE_RETENTION_SECONDS"],
    )

    files = request.files.getlist("images")
    filter_name = str(request.form.get("filter_name", "whitebox_onnx"))
    if filter_name not in ALLOWED_FILTER_IDS:
        return jsonify({"error": "Invalid style selection."}), 400

    output_format = request.form.get("output_format", "png").lower().strip()
    try:
        quality = max(10, min(100, int(request.form.get("quality", 92))))
    except ValueError:
        quality = 92

    filter_params = _parse_json_field(request.form.get("filter_params"), {})
    adjustments = _parse_json_field(request.form.get("adjustments"), {})

    try:
        summary = process_batch(
            files=files,
            upload_dir=current_app.config["UPLOAD_FOLDER"],
            output_dir=current_app.config["OUTPUT_FOLDER"],
            allowed_exts=current_app.config["ALLOWED_EXTENSIONS"],
            max_file_bytes=current_app.config["MAX_CONTENT_LENGTH"],
            max_batch_files=current_app.config["MAX_BATCH_FILES"],
            max_dim=current_app.config["MAX_IMAGE_DIMENSION"],
            filter_name=filter_name,
            filter_params=filter_params,
            adjustments=adjustments,
            output_format=output_format,
            quality=quality,
            models_dir=current_app.config["MODELS_FOLDER"],
        )
    except UploadValidationError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception:
        return jsonify({"error": "Batch processing encountered an unexpected error."}), 500

    for item in summary["items"]:
        if item.get("status") == "success":
            fname = item["output_filename"]
            item["output_url"] = url_for("api.preview_output", filename=fname)
            item["download_url"] = url_for("api.download_file", filename=fname)

    if summary.get("zip_filename"):
        summary["zip_download_url"] = url_for(
            "api.download_file", filename=summary["zip_filename"]
        )

    return jsonify(summary)


@api_bp.route("/preview/upload/<filename>", methods=["GET"])
def preview_upload(filename: str):
    """Serve an ephemeral uploaded image safely without exposing static paths."""
    try:
        target_path = safe_join(current_app.config["UPLOAD_FOLDER"], filename)
    except ValueError:
        return jsonify({"error": "Invalid filename."}), 400
    if not os.path.isfile(target_path):
        return jsonify({"error": "Image not found or expired."}), 404
    return send_file(target_path, as_attachment=False)


@api_bp.route("/preview/output/<filename>", methods=["GET"])
def preview_output(filename: str):
    """Serve an ephemeral processed image safely without exposing static paths."""
    try:
        target_path = safe_join(current_app.config["OUTPUT_FOLDER"], filename)
    except ValueError:
        return jsonify({"error": "Invalid filename."}), 400
    if not os.path.isfile(target_path):
        return jsonify({"error": "Image not found or expired."}), 404
    return send_file(target_path, as_attachment=False)


@api_bp.route("/download/<filename>", methods=["GET"])
def download_file(filename: str):
    """Securely download a processed image or batch ZIP from private ephemeral storage."""
    try:
        target_path = safe_join(current_app.config["OUTPUT_FOLDER"], filename)
    except ValueError:
        return jsonify({"error": "Invalid filename."}), 400

    if not os.path.isfile(target_path):
        return jsonify({"error": "Requested file was not found or expired."}), 404

    return send_file(target_path, as_attachment=True, download_name=filename)
