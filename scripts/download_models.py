"""Download optional free open-source ONNX models into the models/ directory."""

import os
import sys
import urllib.request

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, BASE_DIR)

from core.onnx_models import MODEL_SPECS


def main() -> None:
    models_dir = os.path.join(BASE_DIR, "models")
    os.makedirs(models_dir, exist_ok=True)

    for key, spec in MODEL_SPECS.items():
        dest = os.path.join(models_dir, spec["filename"])
        if os.path.isfile(dest) and os.path.getsize(dest) > 1024:
            print(f"[skip] {spec['filename']} already exists.")
            continue

        print(f"[download] {spec['label']} -> {spec['filename']} ...")
        try:
            urllib.request.urlretrieve(spec["url"], dest)
            size_mb = os.path.getsize(dest) / (1024 * 1024)
            print(f"[ok] Saved {spec['filename']} ({size_mb:.2f} MB)")
        except Exception as exc:
            if os.path.isfile(dest):
                os.remove(dest)
            print(f"[warn] Could not download {spec['filename']}: {exc}")


if __name__ == "__main__":
    main()
