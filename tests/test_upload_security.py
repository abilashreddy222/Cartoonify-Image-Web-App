"""Security and validation tests for image uploads and downloads."""

from io import BytesIO
import pytest

from tests.conftest import make_image_bytes


@pytest.mark.parametrize(
    ("ext", "pil_fmt"),
    [
        ("png", "PNG"),
        ("jpg", "JPEG"),
        ("jpeg", "JPEG"),
        ("webp", "WEBP"),
    ],
)
def test_valid_image_uploads(client, ext, pil_fmt):
    buf = make_image_bytes(pil_fmt, size=(180, 120))
    res = client.post(
        "/api/upload",
        data={"image": (buf, f"sample.{ext}")},
        content_type="multipart/form-data",
    )
    assert res.status_code == 200
    data = res.get_json()
    assert data["width"] == 180
    assert data["height"] == 120
    assert data["upload_filename"].endswith((".png", ".jpg", ".webp"))


def test_empty_upload_rejected(client):
    res = client.post("/api/upload", data={}, content_type="multipart/form-data")
    assert res.status_code == 400
    assert "error" in res.get_json()


def test_zero_byte_file_rejected(client):
    res = client.post(
        "/api/upload",
        data={"image": (BytesIO(b""), "empty.png")},
        content_type="multipart/form-data",
    )
    assert res.status_code == 400
    assert "empty" in res.get_json()["error"].lower()


def test_unsupported_extension_rejected(client):
    res = client.post(
        "/api/upload",
        data={"image": (BytesIO(b"hello world"), "notes.txt")},
        content_type="multipart/form-data",
    )
    assert res.status_code == 400


def test_spoofed_corrupted_image_rejected(client):
    res = client.post(
        "/api/upload",
        data={"image": (BytesIO(b"not really a jpeg file"), "fake.jpg")},
        content_type="multipart/form-data",
    )
    assert res.status_code == 400


def test_oversized_upload_rejected(client):
    # TestingConfig sets MAX_CONTENT_LENGTH = 2 MB
    big_payload = BytesIO(b"x" * (2 * 1024 * 1024 + 512))
    res = client.post(
        "/api/upload",
        data={"image": (big_payload, "huge.png")},
        content_type="multipart/form-data",
    )
    assert res.status_code == 413


def test_download_path_traversal_blocked(client):
    res = client.get("/download/..%2Fapp.py")
    assert res.status_code in (400, 404)

    res2 = client.get("/download/nonexistent_file.png")
    assert res2.status_code == 404
