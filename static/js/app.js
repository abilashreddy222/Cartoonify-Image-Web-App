/**
 * Main Cartoonification Studio Controller
 */
(() => {
  const state = {
    uploadFilename: null,
    outputFilename: null,
    originalName: null,
    originalUrl: null,
    processedUrl: null,
    rotation: 0,
    flipH: false,
    flipV: false,
    isProcessing: false,
  };

  let previewDebounceTimer = null;

  function scheduleLivePreview() {
    if (!state.uploadFilename) return;
    clearTimeout(previewDebounceTimer);
    previewDebounceTimer = setTimeout(() => {
      runProcess(false, "preview");
    }, 250);
  }

  async function parseJsonSafe(res) {
    const text = await res.text();
    try {
      return JSON.parse(text);
    } catch {
      throw new Error(
        res.status >= 500
          ? "Server is temporarily busy or ran low on memory. Please try again."
          : "Unexpected server response. Please try again."
      );
    }
  }

  function showToast(message, type = "info") {
    const container = document.getElementById("toastContainer");
    if (!container) return;
    const toast = document.createElement("div");
    toast.className = `toast ${type}`;
    toast.textContent = message;
    container.appendChild(toast);
    setTimeout(() => {
      toast.remove();
    }, 3500);
  }

  function switchView(viewName) {
    document.querySelectorAll(".nav-item").forEach((btn) => {
      const isTarget = btn.dataset.view === viewName;
      btn.classList.toggle("active", isTarget);
    });

    // Editor and CV Tools share the main canvas stage, switching the inspector tab
    const isEditorFamily = viewName === "editor" || viewName === "cv-tools";
    document.querySelectorAll(".view-panel").forEach((panel) => {
      panel.classList.toggle(
        "active",
        isEditorFamily ? panel.id === "view-editor" : panel.id === `view-${viewName}`
      );
    });

    const inspector = document.getElementById("inspector");
    if (inspector) {
      inspector.style.display = isEditorFamily ? "flex" : "none";
    }

    if (viewName === "editor") {
      switchInspectorTab("filters");
    }

    // Close mobile drawers on navigation
    document.getElementById("sidebar")?.classList.remove("open");
  }

  function switchInspectorTab(tabName) {
    document.querySelectorAll("[data-inspector-tab]").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.inspectorTab === tabName);
    });
    document.querySelectorAll(".inspector-pane").forEach((pane) => {
      pane.classList.toggle("active", pane.id === `tab-${tabName}`);
    });
  }

  function bindSliders() {
    const pairs = [
      ["paramMedianKsize", "valMedianKsize"],
      ["paramEdgeBlock", "valEdgeBlock"],
      ["paramEdgeC", "valEdgeC"],
      ["paramSigmaColor", "valSigmaColor"],
      ["paramColorLevels", "valColorLevels"],
      ["filterStrength", "valFilterStrength"],
      ["adjBrightness", "valBrightness"],
      ["adjContrast", "valContrast"],
      ["adjSaturation", "valSaturation"],
      ["adjSharpness", "valSharpness"],
      ["adjBlur", "valBlur"],
      ["cvBlurStrength", "valCvBlur"],
      ["outputQuality", "valQuality"],
    ];
    pairs.forEach(([inputId, badgeId]) => {
      const input = document.getElementById(inputId);
      const badge = document.getElementById(badgeId);
      if (input && badge) {
        input.addEventListener("input", () => {
          badge.textContent = inputId === "filterStrength" ? `${input.value}%` : input.value;
          if (inputId === "outputQuality") {
            clearTimeout(previewDebounceTimer);
            previewDebounceTimer = setTimeout(() => {
              if (state.uploadFilename) runProcess(false, "export");
            }, 350);
          } else {
            scheduleLivePreview();
          }
        });
      }
    });
  }

  function updateDynamicPanels() {
    const filterName = document.getElementById("filterSelect").value;
    document.getElementById("classicParamsBox").hidden = filterName !== "classic_cartoon";
  }

  function collectPayload(recordHistory = true, mode = "export") {
    const filterName = document.getElementById("filterSelect").value;

    const filterParams = {
      median_ksize: Number(document.getElementById("paramMedianKsize").value),
      edge_block_size: Number(document.getElementById("paramEdgeBlock").value),
      edge_c: Number(document.getElementById("paramEdgeC").value),
      bilateral_sigma_color: Number(document.getElementById("paramSigmaColor").value),
      bilateral_sigma_space: Number(document.getElementById("paramSigmaColor").value),
    };

    const adjustments = {
      brightness: Number(document.getElementById("adjBrightness").value),
      contrast: Number(document.getElementById("adjContrast").value),
      saturation: Number(document.getElementById("adjSaturation").value),
      sharpness: Number(document.getElementById("adjSharpness").value),
      blur: Number(document.getElementById("adjBlur").value),
      grayscale: document.getElementById("adjGrayscale").checked,
      rotation: state.rotation,
      flip_h: state.flipH,
      flip_v: state.flipV,
    };

    return {
      upload_filename: state.uploadFilename,
      original_name: state.originalName,
      filter_name: filterName,
      filter_params: filterParams,
      adjustments,
      cv_tool: null,
      cv_params: {},
      output_format: document.getElementById("outputFormatSelect").value,
      quality: Number(document.getElementById("outputQuality").value),
      hd_clarity: document.getElementById("hdClarityToggle").checked,
      filter_strength: Number(document.getElementById("filterStrength").value) / 100.0,
      mode,
      record_history: recordHistory,
    };
  }

  async function uploadFile(file) {
    if (!file) return;
    const fd = new FormData();
    fd.append("image", file);

    setOverlay(true);
    try {
      const res = await fetch("/api/upload", { method: "POST", body: fd });
      const data = await parseJsonSafe(res);
      if (!res.ok) throw new Error(data.error || "Upload failed.");

      state.uploadFilename = data.upload_filename;
      state.originalName = data.original_name;
      state.originalUrl = data.preview_url;

      document.getElementById("editorDropzone").hidden = true;
      document.getElementById("stageWrapper").hidden = false;
      document.getElementById("canvasToolbar").hidden = false;
      document.getElementById("applyProcessBtn").disabled = false;
      document.getElementById("imageMetaPill").textContent = `${data.original_name} (${data.width}x${data.height})`;

      await runProcess(true);
    } catch (err) {
      setOverlay(false);
      showToast(err.message || "Could not upload image.", "error");
    }
  }

  async function runProcess(recordHistory = true, mode = "export") {
    if (!state.uploadFilename || state.isProcessing) return;
    state.isProcessing = true;
    setOverlay(true);

    try {
      const payload = collectPayload(recordHistory, mode);
      const res = await fetch("/api/process", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await parseJsonSafe(res);
      if (!res.ok) throw new Error(data.error || "Processing failed.");

      state.outputFilename = data.output_filename;
      state.processedUrl = `${data.output_url}?t=${Date.now()}`;
      window.ComparisonView.setImages(state.originalUrl, state.processedUrl);

      const dlBtn = document.getElementById("downloadResultBtn");
      dlBtn.href = data.download_url;
      dlBtn.classList.remove("disabled");
      dlBtn.setAttribute("aria-disabled", "false");

      const kb = (data.size_bytes / 1024).toFixed(1);
      const modeTag = mode === "preview" ? "Preview" : "Full HD";
      const faceInfo = data.faces_detected ? ` • ${data.faces_detected} face(s)` : "";
      document.getElementById("processStats").textContent =
        `${modeTag} • ${data.width}x${data.height} • ${data.output_format.toUpperCase()} (${kb} KB) • ${data.processing_ms} ms${faceInfo}`;

      if (mode === "export") {
        showToast("Full-resolution image processed.", "success");
      }
    } catch (err) {
      showToast(err.message || "Image processing failed.", "error");
    } finally {
      state.isProcessing = false;
      setOverlay(false);
    }
  }

  function setOverlay(visible) {
    const el = document.getElementById("processingOverlay");
    if (el) el.hidden = !visible;
  }

  async function removeCurrentImage() {
    clearTimeout(previewDebounceTimer);
    const prevUpload = state.uploadFilename;
    const prevOutput = state.outputFilename;
    state.uploadFilename = null;
    state.outputFilename = null;
    state.originalName = null;
    state.originalUrl = null;
    state.processedUrl = null;
    state.rotation = 0;
    state.flipH = false;
    state.flipV = false;

    if (prevUpload || prevOutput) {
      fetch("/api/clear", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          upload_filename: prevUpload,
          output_filename: prevOutput,
        }),
      }).catch(() => {});
    }

    const quickInput = document.getElementById("quickFileInput");
    if (quickInput) quickInput.value = "";

    document.getElementById("editorDropzone").hidden = false;
    document.getElementById("stageWrapper").hidden = true;
    document.getElementById("canvasToolbar").hidden = true;
    document.getElementById("applyProcessBtn").disabled = true;
    document.getElementById("imageMetaPill").textContent = "No image loaded";
    document.getElementById("processStats").textContent = "";

    const dlBtn = document.getElementById("downloadResultBtn");
    dlBtn.href = "#";
    dlBtn.classList.add("disabled");
    dlBtn.setAttribute("aria-disabled", "true");

    window.ComparisonView.setImages("", "");
    showToast("Image removed.", "info");
  }

  function resetAdjustments() {
    document.getElementById("adjBrightness").value = 0;
    document.getElementById("valBrightness").textContent = "0";
    document.getElementById("adjContrast").value = 1.0;
    document.getElementById("valContrast").textContent = "1.0";
    document.getElementById("adjSaturation").value = 1.0;
    document.getElementById("valSaturation").textContent = "1.0";
    document.getElementById("adjSharpness").value = 0.0;
    document.getElementById("valSharpness").textContent = "0.0";
    document.getElementById("adjBlur").value = 0;
    document.getElementById("valBlur").textContent = "0";
    document.getElementById("adjGrayscale").checked = false;
    state.rotation = 0;
    state.flipH = false;
    state.flipV = false;
    if (state.uploadFilename) runProcess(false);
  }

  function init() {
    if (window.lucide) {
      window.lucide.createIcons();
    }

    window.ComparisonView.init();
    window.BatchModule.init(showToast);
    window.WebcamModule.init(showToast, (upData, procData) => {
      state.uploadFilename = upData.upload_filename;
      state.originalName = upData.original_name;
      state.originalUrl = upData.preview_url;
      state.processedUrl = `${procData.output_url}?t=${Date.now()}`;

      switchView("editor");
      document.getElementById("editorDropzone").hidden = true;
      document.getElementById("stageWrapper").hidden = false;
      document.getElementById("canvasToolbar").hidden = false;
      document.getElementById("applyProcessBtn").disabled = false;
      document.getElementById("imageMetaPill").textContent = `${upData.original_name} (${upData.width}x${upData.height})`;
      window.ComparisonView.setImages(state.originalUrl, state.processedUrl);

      const dlBtn = document.getElementById("downloadResultBtn");
      dlBtn.href = procData.download_url;
      dlBtn.classList.remove("disabled");
    });

    bindSliders();
    updateDynamicPanels();

    // Legal / Policy modal
    const LEGAL_DOCS = {
      privacy: {
        title: "Privacy Policy",
        html: `
          <p><strong>1. Image Processing:</strong> All images uploaded to Cartoonification are processed locally in temporary storage and are automatically deleted after 120 seconds (or immediately when you click <em>Remove Image</em>).</p>
          <p><strong>2. No Training &amp; No Selling:</strong> Your photos are never stored in a database, never sold, and never used to train machine learning models.</p>
          <p><strong>3. Metadata Removal:</strong> Exported outputs are re-encoded from pixel arrays, stripping GPS location and camera EXIF metadata.</p>
        `,
      },
      terms: {
        title: "Terms of Use & Copyright Policy",
        html: `
          <p><strong>1. User Content Ownership:</strong> You retain 100% ownership and copyright of all original images you upload and all cartoonified outputs you download.</p>
          <p><strong>2. Acceptable Use:</strong> You agree not to upload unlawful, harmful, or third-party copyrighted material without permission.</p>
          <p><strong>3. Application Copyright:</strong> &copy; 2026 Cartoonification. All rights reserved for the Cartoonification interface and source code.</p>
        `,
      },
      cookies: {
        title: "Cookie & Local Storage Notice",
        html: `
          <p><strong>1. Zero Tracking Cookies:</strong> Cartoonification does not use advertising, analytics, or third-party tracking cookies.</p>
          <p><strong>2. Essential Browser Storage:</strong> We use browser <code>localStorage</code> solely to remember your Dark / Light theme preference (<code>cartoonification_theme</code>).</p>
        `,
      },
    };

    const legalModal = document.getElementById("legalModal");
    const legalTitle = document.getElementById("legalModalTitle");
    const legalBody = document.getElementById("legalModalBody");
    document.querySelectorAll("[data-legal]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const doc = LEGAL_DOCS[btn.dataset.legal];
        if (!doc || !legalModal) return;
        legalTitle.textContent = doc.title;
        legalBody.innerHTML = doc.html;
        legalModal.hidden = false;
      });
    });
    document.getElementById("closeLegalModalBtn")?.addEventListener("click", () => {
      if (legalModal) legalModal.hidden = true;
    });
    legalModal?.addEventListener("click", (e) => {
      if (e.target === legalModal) legalModal.hidden = true;
    });
    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape" && legalModal && !legalModal.hidden) {
        legalModal.hidden = true;
      }
    });

    // Theme toggle (Dark / Light mode)
    const themeBtn = document.getElementById("themeToggleBtn");
    const savedTheme = localStorage.getItem("cartoonification_theme") || "dark";
    applyTheme(savedTheme);
    themeBtn?.addEventListener("click", () => {
      const next = document.documentElement.getAttribute("data-theme") === "light" ? "dark" : "light";
      applyTheme(next);
    });

    // Navigation
    document.querySelectorAll(".nav-item").forEach((btn) => {
      btn.addEventListener("click", () => switchView(btn.dataset.view));
    });
    document.querySelectorAll("[data-inspector-tab]").forEach((btn) => {
      btn.addEventListener("click", () => switchInspectorTab(btn.dataset.inspectorTab));
    });

    // Mobile drawers (mutually exclusive + close on canvas tap)
    const sidebarEl = document.getElementById("sidebar");
    const inspectorEl = document.getElementById("inspector");
    document.getElementById("mobileNavBtn")?.addEventListener("click", () => {
      inspectorEl?.classList.remove("open");
      sidebarEl?.classList.toggle("open");
    });
    document.getElementById("mobileInspectorBtn")?.addEventListener("click", () => {
      sidebarEl?.classList.remove("open");
      inspectorEl?.classList.toggle("open");
    });
    document.querySelector(".canvas-area")?.addEventListener("click", () => {
      sidebarEl?.classList.remove("open");
      inspectorEl?.classList.remove("open");
    });

    // File upload triggers
    const quickInput = document.getElementById("quickFileInput");
    const dropzone = document.getElementById("editorDropzone");
    const browseBtn = document.getElementById("dropzoneBrowseBtn");

    quickInput.addEventListener("change", (e) => {
      if (e.target.files[0]) uploadFile(e.target.files[0]);
    });
    browseBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      quickInput.click();
    });
    dropzone.addEventListener("click", () => quickInput.click());
    dropzone.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        quickInput.click();
      }
    });

    dropzone.addEventListener("dragover", (e) => {
      e.preventDefault();
      dropzone.classList.add("drag-over");
    });
    dropzone.addEventListener("dragleave", () => {
      dropzone.classList.remove("drag-over");
    });
    dropzone.addEventListener("drop", (e) => {
      e.preventDefault();
      dropzone.classList.remove("drag-over");
      if (e.dataTransfer.files[0]) uploadFile(e.dataTransfer.files[0]);
    });

    // Controls
    document.getElementById("filterSelect").addEventListener("change", () => {
      updateDynamicPanels();
      if (state.uploadFilename) runProcess(true);
    });
    document.getElementById("hdClarityToggle").addEventListener("change", () => {
      if (state.uploadFilename) runProcess(false, "preview");
    });
    document.getElementById("adjGrayscale").addEventListener("change", () => {
      scheduleLivePreview();
    });
    document.getElementById("outputFormatSelect").addEventListener("change", () => {
      if (state.uploadFilename) runProcess(false, "export");
    });
    document.getElementById("applyProcessBtn").addEventListener("click", () => runProcess(true, "export"));
    document.getElementById("removeImageBtn")?.addEventListener("click", removeCurrentImage);
    document.getElementById("resetAdjustBtn").addEventListener("click", resetAdjustments);

    document.getElementById("rotateLeftBtn").addEventListener("click", () => {
      state.rotation = (state.rotation + 270) % 360;
      if (state.uploadFilename) runProcess(false);
    });
    document.getElementById("rotateRightBtn").addEventListener("click", () => {
      state.rotation = (state.rotation + 90) % 360;
      if (state.uploadFilename) runProcess(false);
    });
    document.getElementById("flipHBtn").addEventListener("click", () => {
      state.flipH = !state.flipH;
      if (state.uploadFilename) runProcess(false);
    });
    document.getElementById("flipVBtn").addEventListener("click", () => {
      state.flipV = !state.flipV;
      if (state.uploadFilename) runProcess(false);
    });
  }

  function applyTheme(theme) {
    if (theme === "light") {
      document.documentElement.setAttribute("data-theme", "light");
    } else {
      document.documentElement.removeAttribute("data-theme");
    }
    localStorage.setItem("cartoonification_theme", theme);
    const btn = document.getElementById("themeToggleBtn");
    if (btn) {
      btn.innerHTML = theme === "light" ? '<i data-lucide="moon"></i>' : '<i data-lucide="sun"></i>';
      if (window.lucide) window.lucide.createIcons();
    }
  }

  document.addEventListener("DOMContentLoaded", init);
})();
