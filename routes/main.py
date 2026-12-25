"""Main HTML page routes for Cartoonification."""

from flask import Blueprint, current_app, render_template

from core.engine import FILTERS


main_bp = Blueprint("main", __name__)


@main_bp.route("/", methods=["GET"])
def index():
    """Render the main Cartoonification studio workspace."""
    filters = [
        {"id": "whitebox_onnx", "label": "Cartoonify"},
        {"id": "anime_shinkai_onnx", "label": "Anime Style"},
        {"id": "none", "label": "Original"},
    ]
    return render_template(
        "index.html",
        filters=filters,
        max_upload_mb=round(current_app.config["MAX_CONTENT_LENGTH"] / (1024 * 1024), 1),
        max_batch_files=current_app.config["MAX_BATCH_FILES"],
    )
