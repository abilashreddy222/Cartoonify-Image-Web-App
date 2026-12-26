# 🎨 Cartoonification

**Cartoonification** is a fast, privacy-first web application that transforms everyday photos and live webcam snapshots into **Cartoonify** and **Anime Style** artwork.

Built with **Python**, **Flask**, **OpenCV**, **Pillow**, and **ONNX Runtime**, it combines the original classical computer vision research pipeline with modern neural style models in a clean, responsive studio that works on desktop, laptop, and mobile devices.

🌐 **Live App:** https://cartoonify-image-web-app.onrender.com

---

## 💡 Why This Project & Purpose

Most online cartoonifier tools require paid subscriptions, add watermarks, compress output quality, or store personal photos permanently on third-party servers.

**Cartoonification** was built to solve these problems by providing:
- **Accessible Creativity:** Anyone—students, creators, educators, and everyday users—can turn photos into crisp cartoon and anime art for free with zero watermarks.
- **Privacy-Safe Visuals:** People can create stylized cartoon avatars for social media, profiles, and presentations without exposing raw personal photos or location metadata.
- **Research + Practical Engineering:** Preserves the original academic **Cartoonification** OpenCV pipeline while upgrading it into a real-world, production-ready web application.

---

## ✨ Advantages Over Standard Cartoonifiers

- **Multiple Styles in One Place:** Switch between **Cartoonify**, **Anime Style**, and **Original** with one click.
- **Likeness Control:** Use the **Style Intensity** slider (`25%–100%`) so your cartoon output still looks like you, instead of distorting facial features.
- **Crisp HD Clarity:** Built-in **HD Clarity & Detail Boost** and aspect-ratio-safe scaling prevent blurry or stretched photos.
- **No Permanent Storage:** Uploaded photos are processed temporarily, metadata (EXIF/GPS) is stripped on export, and you can delete your image immediately with **Remove Image**.
- **Works Everywhere:** Responsive layout for mobile phones, tablets, laptops, and desktops—plus Dark & Light mode.

---

## 🚀 Features

* **Style Selection:** **Cartoonify**, **Anime Style**, and **Original**
* **Fine-Tuning Controls:** Style Intensity slider, HD Clarity & Detail Boost, Brightness, Contrast, Saturation, Sharpness, Blur, Grayscale, Rotate, and Flip
* **Before / After Comparison:** Draggable split slider, Side-by-Side view, and Canvas Zoom (`Fit`, `150%`, `200%`)
* **Live Webcam Studio:** Start camera on demand, toggle **Live Auto-Convert**, capture, and download (with a corner **Remove** button)
* **Batch Processing:** Convert multiple images at once and download all results together as a `.zip` file
* **Multi-Format Export:** Download directly as `PNG`, `JPEG`, or `WebP`
* **Dark & Light Mode:** Switch themes anytime from the top bar
* **Built-In Legal Notices:** Privacy Policy, Terms & Copyright, and Cookie Notice

---

## 🛠️ Technologies Used

### Backend
* **Python 3.12** – Core programming language
* **Flask & Gunicorn** – Web framework and production WSGI server
* **OpenCV & NumPy** – Classical computer vision filtering and image array processing
* **Pillow** – Safe image format validation and EXIF orientation handling
* **ONNX Runtime** – Fast CPU inference for Cartoonify and Anime Style models

### Frontend
* **HTML5 & CSS3** – Responsive 3-pane studio layout with Dark/Light themes
* **JavaScript** – Drag-and-drop uploads, split comparison slider, live webcam, and batch processing
* **Lucide Icons** – Clean, consistent UI iconography

---

## 🏗️ System Architecture & Workflow

```mermaid
flowchart LR
    U["User Browser (Desktop / Mobile)"] -->|HTTPS| R["Flask Routes (routes/main.py & routes/api.py)"]
    R --> V["Validation & Temp Storage (services/storage.py)"]
    R --> P["Processing Pipeline (core/pipeline.py)"]
    P --> E["OpenCV Engine (core/engine.py)"]
    P --> M["Style Models (core/onnx_models.py)"]
    P --> B["Batch ZIP Builder (services/batch.py)"]
```

```mermaid
flowchart TD
    A["1. Upload Image or Capture Webcam"] --> B["2. Validate Format, Size & Dimensions"]
    B --> C["3. Resize Safely (Preserve Aspect Ratio)"]
    C --> D["4. Apply Cartoonify / Anime Style / Original"]
    D --> E["5. Apply Clarity & Adjustments"]
    E --> F["6. Compare Before & After on Canvas"]
    F --> G["7. Download Locally (PNG / JPEG / WebP / ZIP)"]
    G --> H["8. Remove Image or Auto-Expire"]
```

---

## 📂 Project Structure

```text
Cartoonify-Image-Web-App/
├── app.py                  # Flask application factory & security headers
├── config.py               # Environment settings & limits
├── requirements.txt        # Python dependencies
├── Dockerfile              # Container recipe for cloud hosting
├── Procfile                # Process command for cloud hosting
├── core/                   # Image processing, OpenCV engine & style models
├── routes/                 # Web page & API routes
├── services/               # Upload validation, temp cleanup & batch ZIP
├── scripts/                # Model download helper
├── static/                 # CSS & JavaScript modules
├── templates/              # HTML studio interface
└── tests/                  # Automated Pytest regression suite
```

---

## ⚙️ Installation Guide (Run Locally)

### 1️⃣ Clone the Repository

```bash
git clone https://github.com/abilashreddy222/Cartoonify-Image-Web-App.git
cd Cartoonify-Image-Web-App
```

### 2️⃣ Install Required Libraries

```bash
pip install -r requirements.txt
```

### 3️⃣ Download Style Models & Run

```bash
python scripts/download_models.py
python app.py
```

Open your browser and go to:

```text
http://127.0.0.1:5000
```

---

## 🧠 How the Application Works

1. **Upload or Capture:** Drop an image (`PNG`, `JPG`, `JPEG`, or `WebP`) onto the canvas or capture a frame from **Live Webcam**.
2. **Validation:** The server verifies the file extension, size limit, and actual image headers before processing.
3. **Processing:** Resizes large images proportionally without distortion and applies **Cartoonify**, **Anime Style**, or **Original** along with your clarity and color adjustments.
4. **Compare & Download:** Inspect the result using the draggable Before/After slider and download it directly to your device.
5. **Cleanup:** Click **Remove Image** anytime to clear the photo immediately, or let temporary files expire automatically.

---

## 🔒 Security & Privacy

* **No Database Storage:** User images, filenames, and personal data are never stored in a database.
* **Temporary Processing Only:** Files are stored in private temporary storage outside `static/` and deleted automatically (or immediately via **Remove Image**).
* **Metadata Stripping:** GPS location and camera EXIF data are stripped from every downloaded output.
* **Safe File Handling:** Enforces file-size limits, image pixel-dimension limits, sanitized random filenames, and path-traversal protection.

---

## 🧪 Running Tests

```bash
python -m pytest -v
```

---

## ⭐ Support

If you like this project, please consider **starring the repository on GitHub**:  
https://github.com/abilashreddy222/Cartoonify-Image-Web-App
