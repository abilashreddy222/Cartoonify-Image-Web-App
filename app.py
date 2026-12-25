"""Cartoonification — Flask application factory with zero-DB ephemeral security."""

import os

from flask import Flask, jsonify, request

from config import get_config
from routes.api import api_bp
from routes.main import main_bp


def create_app(env_name: str | None = None, config_overrides: dict | None = None) -> Flask:
    """Create and configure the Cartoonification Flask application."""
    app = Flask(__name__)
    cfg_class = get_config(env_name)
    app.config.from_object(cfg_class)

    if config_overrides:
        app.config.update(config_overrides)

    os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)
    os.makedirs(app.config["OUTPUT_FOLDER"], exist_ok=True)

    app.register_blueprint(main_bp)
    app.register_blueprint(api_bp)

    @app.after_request
    def apply_security_headers(response):
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Permissions-Policy"] = "camera=(self), microphone=(), geolocation=()"
        if request.path.startswith(("/api/", "/preview/", "/download/")):
            response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
            response.headers["Pragma"] = "no-cache"
        return response

    @app.errorhandler(413)
    def handle_file_too_large(_err):
        limit_mb = app.config["MAX_CONTENT_LENGTH"] / (1024 * 1024)
        return (
            jsonify({"error": f"Upload exceeds the {limit_mb:.1f} MB size limit."}),
            413,
        )

    @app.errorhandler(404)
    def handle_not_found(err):
        if request.path.startswith("/api/"):
            return jsonify({"error": "Endpoint not found."}), 404
        return err

    @app.errorhandler(500)
    def handle_server_error(err):
        if request.path.startswith("/api/"):
            return jsonify({"error": "Internal server error."}), 500
        return err

    return app


app = create_app()


if __name__ == "__main__":
    host = os.environ.get("FLASK_HOST", "127.0.0.1")
    port = int(os.environ.get("FLASK_PORT", "5000"))
    app.run(host=host, port=port, debug=app.config["DEBUG"])
