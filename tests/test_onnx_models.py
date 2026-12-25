"""Tests for optional ONNX model discovery, graceful fallback, and tensor shapes."""

import numpy as np

from core.onnx_models import get_available_models, run_animegan_onnx, run_super_res_onnx
from tests.conftest import make_image_bytes


def test_models_endpoint_and_missing_model_graceful_error(client, tmp_path):
    res = client.get("/api/models")
    assert res.status_code == 200
    models = res.get_json()["models"]
    assert "anime_hayao" in models
    assert "anime_shinkai" in models
    assert "super_res_x2" in models

    status = get_available_models(str(tmp_path))
    assert status["anime_hayao"]["installed"] is False

    # Upload an image and try an ONNX filter when models/ is empty
    buf = make_image_bytes("PNG", (128, 96))
    up = client.post(
        "/api/upload",
        data={"image": (buf, "test.png")},
        content_type="multipart/form-data",
    )
    upload_filename = up.get_json()["upload_filename"]

    proc = client.post(
        "/api/process",
        json={
            "upload_filename": upload_filename,
            "filter_name": "anime_hayao_onnx",
        },
    )
    assert proc.status_code == 400
    assert "download_models.py" in proc.get_json()["error"]


def test_onnx_pre_post_processing_with_mock_session(monkeypatch, tmp_path):
    # Create dummy non-empty files so existence check passes
    (tmp_path / "AnimeGANv3_Hayao_36.onnx").write_bytes(b"0" * 2048)
    (tmp_path / "realesr-general-x4v3.onnx").write_bytes(b"0" * 2048)

    class _FakeInput:
        name = "input"

    class _FakeSession:
        def get_inputs(self):
            return [_FakeInput()]

        def run(self, _outputs, feed):
            tensor = feed["input"]
            # AnimeGANv3: [1, H, W, 3], SuperRes: [1, 3, H, W]
            if tensor.ndim == 4 and tensor.shape[1] == 3:
                _, c, h, w = tensor.shape
                return [np.full((1, c, h * 2, w * 2), 0.5, dtype=np.float32)]
            return [np.zeros_like(tensor, dtype=np.float32)]

    monkeypatch.setattr("core.onnx_models._get_session", lambda _path: _FakeSession())

    img = np.full((96, 128, 3), 120, dtype=np.uint8)
    anime_out = run_animegan_onnx(img, str(tmp_path), "anime_hayao")
    assert anime_out.shape == (96, 128, 3)

    sr_out = run_super_res_onnx(img, str(tmp_path))
    assert sr_out.shape == (192, 256, 3)
