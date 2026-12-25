"""Application configuration for Cartoonification."""

import os
import secrets
import tempfile


BASE_DIR = os.path.abspath(os.path.dirname(__file__))
_EPHEMERAL_ROOT = os.path.join(tempfile.gettempdir(), "cartoonification_ephemeral")


class Config:
    """Base configuration shared across environments."""

    APP_NAME = "Cartoonification"
    SECRET_KEY = os.environ.get("CARTOONIFICATION_SECRET_KEY") or secrets.token_hex(32)

    # Store ephemeral user images outside static/ so they are never exposed as static assets
    UPLOAD_FOLDER = os.environ.get(
        "CARTOONIFICATION_UPLOAD_DIR", os.path.join(_EPHEMERAL_ROOT, "uploads")
    )
    OUTPUT_FOLDER = os.environ.get(
        "CARTOONIFICATION_OUTPUT_DIR", os.path.join(_EPHEMERAL_ROOT, "outputs")
    )
    MODELS_FOLDER = os.environ.get(
        "CARTOONIFICATION_MODELS_DIR", os.path.join(BASE_DIR, "models")
    )

    MAX_CONTENT_LENGTH = int(os.environ.get("MAX_UPLOAD_BYTES", 16 * 1024 * 1024))
    MAX_BATCH_FILES = int(os.environ.get("MAX_BATCH_FILES", 20))
    PREVIEW_MAX_DIMENSION = int(os.environ.get("PREVIEW_MAX_DIMENSION", 720))
    MAX_IMAGE_DIMENSION = int(os.environ.get("MAX_IMAGE_DIMENSION", 1600))
    FILE_RETENTION_SECONDS = int(os.environ.get("FILE_RETENTION_SECONDS", 120))

    ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "webp"}
    ALLOWED_OUTPUT_FORMATS = {"png", "jpg", "jpeg", "webp"}

    DEBUG = False
    TESTING = False


class DevelopmentConfig(Config):
    """Local development configuration."""

    DEBUG = True


class ProductionConfig(Config):
    """Production deployment configuration."""

    DEBUG = False


class TestingConfig(Config):
    """Automated testing configuration."""

    TESTING = True
    DEBUG = False
    FILE_RETENTION_SECONDS = 3600


CONFIG_MAP = {
    "development": DevelopmentConfig,
    "production": ProductionConfig,
    "testing": TestingConfig,
}


def get_config(env_name: str | None = None) -> type[Config]:
    """Return the configuration class for the requested environment."""
    name = (env_name or os.environ.get("FLASK_ENV") or "development").lower()
    return CONFIG_MAP.get(name, ProductionConfig)
