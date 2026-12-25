"""Integration tests for zero-DB routes, security headers, SQLi/traversal guards, and exports."""

import os
import pytest

from tests.conftest import make_image_bytes


def test_index_health_and_security_headers(client):
    res = client.get("/")
    assert res.status_code == 200
    assert b"Cartoonification" in res.data
    assert b"Secure &amp; Free" in res.data
    assert b"Zero-DB" not in res.data
    assert b"Privacy Policy" in res.data
    assert b"Cookie Notice" in res.data
    assert res.headers.get("X-Content-Type-Options") == "nosniff"
    assert res.headers.get("X-Frame-Options") == "DENY"
    assert res.headers.get("Referrer-Policy") == "no-referrer"

    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.get_json()["zero_db"] is True
    assert "no-store" in health.headers.get("Cache-Control", "")


@pytest.mark.parametrize("out_fmt", ["png", "jpg", "webp"])
def test_upload_process_export_and_immediate_clear(client, app, out_fmt):
    buf = make_image_bytes("PNG", size=(150, 100))
    up_res = client.post(
        "/api/upload",
        data={"image": (buf, "portrait.png")},
        content_type="multipart/form-data",
    )
    assert up_res.status_code == 200
    up_data = up_res.get_json()
    upload_filename = up_data["upload_filename"]
    assert up_data["preview_url"].startswith("/preview/upload/")

    proc_res = client.post(
        "/api/process",
        json={
            "upload_filename": upload_filename,
            "original_name": "portrait.png",
            "filter_name": "classic_cartoon",
            "output_format": out_fmt,
            "quality": 90,
        },
    )
    assert proc_res.status_code == 200
    proc_data = proc_res.get_json()
    assert proc_data["width"] == 150
    assert proc_data["height"] == 100
    assert proc_data["output_format"] == out_fmt

    with client.get(proc_data["download_url"]) as dl_res:
        assert dl_res.status_code == 200
        assert len(dl_res.data) > 0
        assert "no-store" in dl_res.headers.get("Cache-Control", "")

    # Immediate clear deletes both upload and output files from disk
    clr_res = client.post(
        "/api/clear",
        json={
            "upload_filename": upload_filename,
            "output_filename": proc_data["output_filename"],
        },
    )
    assert clr_res.status_code == 200
    assert clr_res.get_json()["removed"] == 2
    assert not os.path.exists(os.path.join(app.config["UPLOAD_FOLDER"], upload_filename))
    assert not os.path.exists(os.path.join(app.config["OUTPUT_FOLDER"], proc_data["output_filename"]))


def test_sqli_and_traversal_payloads_rejected(client):
    buf = make_image_bytes("PNG", size=(100, 100))
    up_res = client.post(
        "/api/upload",
        data={"image": (buf, "safe.png")},
        content_type="multipart/form-data",
    )
    upload_filename = up_res.get_json()["upload_filename"]

    sqli_filter = client.post(
        "/api/process",
        json={
            "upload_filename": upload_filename,
            "filter_name": "classic_cartoon'; DROP TABLE users; --",
        },
    )
    assert sqli_filter.status_code == 400

    sqli_file = client.post(
        "/api/process",
        json={
            "upload_filename": "../../etc/passwd' OR '1'='1",
            "filter_name": "classic_cartoon",
        },
    )
    assert sqli_file.status_code == 400

    assert client.get("/preview/upload/..%2Fapp.py").status_code in (400, 404)
    assert client.get("/preview/output/..%2Fapp.py").status_code in (400, 404)
