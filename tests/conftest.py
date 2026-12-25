"""Pytest fixtures for Cartoonification test suite."""

from io import BytesIO
import pytest
from PIL import Image

from app import create_app


@pytest.fixture()
def app(tmp_path):
    """Create an isolated Flask test application."""
    upload_dir = tmp_path / "uploads"
    output_dir = tmp_path / "outputs"
    db_path = tmp_path / "test_cartoonification.db"

    test_app = create_app(
        "testing",
        config_overrides={
            "UPLOAD_FOLDER": str(upload_dir),
            "OUTPUT_FOLDER": str(output_dir),
            "DATABASE_PATH": str(db_path),
            "MODELS_FOLDER": str(tmp_path / "models"),
            "MAX_CONTENT_LENGTH": 2 * 1024 * 1024,  # 2 MB for fast size-limit tests
            "MAX_BATCH_FILES": 5,
        },
    )
    yield test_app


@pytest.fixture()
def client(app):
    """Return a Flask test client."""
    return app.test_client()


def make_image_bytes(fmt: str = "PNG", size: tuple[int, int] = (160, 100), color=(90, 140, 210)) -> BytesIO:
    """Generate a valid in-memory image buffer."""
    buf = BytesIO()
    img = Image.new("RGB", size, color=color)
    img.save(buf, format=fmt)
    buf.seek(0)
    return buf
