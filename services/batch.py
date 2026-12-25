"""Fault-tolerant, multi-core batch image processing and ZIP packaging."""

from concurrent.futures import ThreadPoolExecutor
import os
from typing import Any
import uuid
import zipfile

from werkzeug.datastructures import FileStorage

from core.pipeline import run_pipeline
from services.storage import UploadValidationError, safe_join, validate_and_save_upload


def process_batch(
    files: list[FileStorage],
    upload_dir: str,
    output_dir: str,
    allowed_exts: set[str],
    max_file_bytes: int,
    max_batch_files: int,
    max_dim: int,
    filter_name: str = "classic_cartoon",
    filter_params: dict[str, Any] | None = None,
    adjustments: dict[str, Any] | None = None,
    output_format: str = "png",
    quality: int = 92,
    models_dir: str | None = None,
) -> dict[str, Any]:
    """Process multiple uploaded images across CPU cores, isolating per-file errors."""
    if not files:
        raise UploadValidationError("No files were uploaded for batch processing.")

    if len(files) > max_batch_files:
        raise UploadValidationError(
            f"Batch limit exceeded. Maximum {max_batch_files} images allowed per batch."
        )

    fmt = output_format.lower().strip()
    if fmt == "jpeg":
        fmt = "jpg"
    if fmt not in {"png", "jpg", "webp"}:
        fmt = "png"

    results: list[dict[str, Any] | None] = [None] * len(files)
    jobs: list[tuple[int, str, str, str, str, str]] = []

    # Step 1: Validate and save uploads sequentially (Werkzeug FileStorage is not thread-safe)
    for idx, file_storage in enumerate(files):
        raw_name = os.path.basename(file_storage.filename or f"image_{idx + 1}")
        try:
            saved_name, upload_path, orig_name = validate_and_save_upload(
                file_storage, upload_dir, allowed_exts, max_file_bytes
            )
            stem = os.path.splitext(saved_name)[0]
            out_filename = f"{stem}_out.{fmt}"
            out_path = safe_join(output_dir, out_filename)
            jobs.append((idx, orig_name, upload_path, out_filename, out_path, fmt))
        except (UploadValidationError, ValueError, OSError) as exc:
            results[idx] = {
                "original_name": raw_name,
                "status": "error",
                "error": str(exc),
            }

    # Step 2: Process validated images in parallel across CPU cores
    def _run_job(job: tuple[int, str, str, str, str, str]) -> tuple[int, dict[str, Any], str | None, str | None]:
        idx, orig_name, upload_path, out_filename, out_path, out_fmt = job
        try:
            meta = run_pipeline(
                input_path=upload_path,
                output_path=out_path,
                filter_name=filter_name,
                filter_params=filter_params,
                adjustments=adjustments,
                output_format=out_fmt,
                quality=quality,
                max_dim=max_dim,
                models_dir=models_dir,
            )
            return (
                idx,
                {
                    "original_name": orig_name,
                    "status": "success",
                    "output_filename": out_filename,
                    "width": meta["width"],
                    "height": meta["height"],
                    "size_bytes": meta["size_bytes"],
                    "processing_ms": meta["processing_ms"],
                },
                out_path,
                f"{os.path.splitext(orig_name)[0]}_{filter_name}.{out_fmt}",
            )
        except (ValueError, OSError) as exc:
            return (
                idx,
                {
                    "original_name": orig_name,
                    "status": "error",
                    "error": str(exc),
                },
                None,
                None,
            )

    succeeded_paths: list[tuple[str, str]] = []
    if jobs:
        workers = min(4, len(jobs), os.cpu_count() or 2)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for idx, item_res, out_path, arcname in pool.map(_run_job, jobs):
                results[idx] = item_res
                if out_path and arcname:
                    succeeded_paths.append((out_path, arcname))

    zip_filename = None
    if succeeded_paths:
        zip_filename = f"cartoonification_batch_{uuid.uuid4().hex[:10]}.zip"
        zip_path = safe_join(output_dir, zip_filename)
        used_arcnames: set[str] = set()
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for file_path, arcname in succeeded_paths:
                unique_arc = arcname
                counter = 1
                while unique_arc in used_arcnames:
                    base, ext = os.path.splitext(arcname)
                    unique_arc = f"{base}_{counter}{ext}"
                    counter += 1
                used_arcnames.add(unique_arc)
                zf.write(file_path, arcname=unique_arc)

    final_items = [r for r in results if r is not None]
    return {
        "total": len(files),
        "succeeded": len(succeeded_paths),
        "failed": len(files) - len(succeeded_paths),
        "zip_filename": zip_filename,
        "items": final_items,
    }
