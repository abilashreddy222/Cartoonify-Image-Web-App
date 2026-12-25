# Cartoonification

Turn everyday photos and live webcam snapshots into **Cartoonify** and **Anime Style** artwork in seconds — built with **Python**, **Flask**, and **OpenCV**.

---

## Features

- **Simple Style Selection:**
  - **Cartoonify** — Clean, high-detail cartoon artwork.
  - **Anime Style** — Vibrant anime-inspired illustration.
  - **Original** — View and adjust your photo without stylization.
- **Easy Fine-Tuning:**
  - **Style Intensity** slider to control how much cartoon effect is applied.
  - **HD Clarity & Detail Boost** for sharper edges and textures.
  - **Adjust** tab for Brightness, Contrast, Saturation, Sharpness, Blur, Grayscale, Rotate, and Flip.
- **Before & After Comparison:** Drag the split slider, view side-by-side, or zoom (`Fit`, `150%`, `200%`).
- **Live Webcam:** Start your camera, preview cartoon styles live, capture, and download.
- **Batch Processing:** Upload multiple photos at once and download all results together as a ZIP file.
- **Dark & Light Mode:** Switch themes anytime from the top bar.
- **Privacy-Friendly:** Photos are processed temporarily and removed automatically, with a **Remove Image** button to clear your photo immediately.

---

## Quick Start (Run Locally)

Make sure **Python 3.10+** is installed, then run:

```bash
# 1. Install required packages
pip install -r requirements.txt

# 2. Download the style models
python scripts/download_models.py

# 3. Start the app
python app.py
```

Open your browser and go to:

```text
http://127.0.0.1:5000
```

---

## How to Use

1. **Upload an Image:** Drag and drop a `PNG`, `JPG`, `JPEG`, or `WebP` photo onto the canvas (or click **Open Image**).
2. **Choose a Style:** Pick **Cartoonify**, **Anime Style**, or **Original** from the right panel.
3. **Compare & Adjust:** Drag the center slider to compare Before and After, or tweak Brightness, Contrast, and Style Intensity.
4. **Download:** Choose `PNG`, `JPEG`, or `WebP`, then click **Download Output** to save it to your device.
5. **Remove:** Click **Remove Image** at the top of the canvas whenever you want to clear your photo and start fresh.

---

## System Architecture

```mermaid
flowchart LR
    U["User Browser (HTML / CSS / JS)"] -->|HTTPS / HTTP| R["Flask Routes (routes/main.py & routes/api.py)"]
    R --> V["Validation & Storage (services/storage.py)"]
    R --> P["Processing Pipeline (core/pipeline.py)"]
    P --> E["OpenCV Engine (core/engine.py)"]
    P --> M["Style Models (core/onnx_models.py)"]
    P --> B["Batch Processor (services/batch.py)"]
    V --> T["Temporary Storage (Auto-Cleaned)"]
```

---

## System Workflow

```mermaid
flowchart TD
    A["1. Upload Image or Capture Webcam"] --> B["2. Validate Format, Size & Pixels"]
    B --> C["3. Resize Safely (Preserve Aspect Ratio)"]
    C --> D["4. Apply Selected Style (Cartoonify / Anime Style / Original)"]
    D --> E["5. Apply Optional Clarity & Adjustments"]
    E --> F["6. Compare Before & After on Canvas"]
    F --> G["7. Download Locally (PNG / JPEG / WebP / ZIP)"]
    G --> H["8. Remove Image or Auto-Expire"]
```

---

## Project Layout

```text
cartoonification/
├── app.py                  # Main web application
├── config.py               # App settings
├── requirements.txt        # Python dependencies
├── Dockerfile              # Container setup for hosting
├── Procfile                # Web server start command for hosting
├── core/                   # Image processing and style modules
├── routes/                 # Web pages and upload/download handlers
├── services/               # File handling and batch ZIP builder
├── scripts/                # Model download helper
├── static/                 # Stylesheets and frontend scripts
├── templates/              # HTML interface
└── tests/                  # Automated tests
```

---

## Running Tests

```bash
python -m pytest -v
```
