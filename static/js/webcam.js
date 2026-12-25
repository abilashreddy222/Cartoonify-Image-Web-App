/**
 * Live Webcam Conversion & Capture Controller
 * Never enables camera automatically; requests permission only when user clicks Start Camera.
 * Uses backpressure-gated sequential frame processing so live frames never queue up.
 */
window.WebcamModule = (() => {
  let stream = null;
  let lastCaptureUpload = null;
  let liveTimer = null;
  let inFlight = false;

  function init(showToast, onSendToEditor) {
    const startBtn = document.getElementById("startWebcamBtn");
    const captureBtn = document.getElementById("captureWebcamBtn");
    const stopBtn = document.getElementById("stopWebcamBtn");
    const styleSelect = document.getElementById("webcamStyleSelect");
    const liveToggle = document.getElementById("liveAutoConvertToggle");
    const statusEl = document.getElementById("webcamStatus");
    const videoEl = document.getElementById("webcamVideo");
    const canvasEl = document.getElementById("webcamCanvas");
    const resultImg = document.getElementById("webcamResultImg");
    const placeholder = document.getElementById("webcamResultPlaceholder");
    const downloadRow = document.getElementById("webcamDownloadRow");
    const downloadBtn = document.getElementById("webcamDownloadBtn");
    const sendToEditorBtn = document.getElementById("webcamSendToEditorBtn");
    const clearResultBtn = document.getElementById("clearWebcamResultBtn");

    if (!startBtn) return;

    function clearResult() {
      lastCaptureUpload = null;
      resultImg.src = "";
      resultImg.hidden = true;
      placeholder.hidden = false;
      downloadRow.hidden = true;
      if (clearResultBtn) clearResultBtn.hidden = true;
      statusEl.textContent = stream
        ? "Camera active. Enable 'Live Auto-Convert' or click 'Capture & Save'."
        : "Camera is off. Click \"Start Camera\" to begin.";
    }

    clearResultBtn?.addEventListener("click", clearResult);

    async function processFrame(mode = "export", recordHistory = true) {
      if (!stream || !videoEl.videoWidth || inFlight) return;
      inFlight = true;

      // Scale live preview canvas to max 512px for fast CPU throughput
      const vw = videoEl.videoWidth;
      const vh = videoEl.videoHeight;
      const scale = mode === "preview" ? Math.min(1, 512 / Math.max(vw, vh)) : 1;
      canvasEl.width = Math.max(32, Math.round(vw * scale));
      canvasEl.height = Math.max(32, Math.round(vh * scale));
      const ctx = canvasEl.getContext("2d");
      ctx.drawImage(videoEl, 0, 0, canvasEl.width, canvasEl.height);

      const selectedStyle = styleSelect ? styleSelect.value : "whitebox_onnx";

      return new Promise((resolve) => {
        canvasEl.toBlob(async (blob) => {
          try {
            if (!blob) throw new Error("Could not capture frame.");
            const fd = new FormData();
            fd.append("image", blob, "webcam_capture.jpg");
            const upRes = await fetch("/api/upload", { method: "POST", body: fd });
            const upText = await upRes.text();
            let upData;
            try { upData = JSON.parse(upText); } catch { throw new Error("Upload failed."); }
            if (!upRes.ok) throw new Error(upData.error || "Upload failed.");

            const procRes = await fetch("/api/process", {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({
                upload_filename: upData.upload_filename,
                original_name: "webcam_capture.jpg",
                filter_name: selectedStyle,
                output_format: mode === "preview" ? "jpg" : "png",
                quality: mode === "preview" ? 85 : 92,
                mode,
                record_history: recordHistory,
              }),
            });
            const procText = await procRes.text();
            let procData;
            try { procData = JSON.parse(procText); } catch { throw new Error("Processing timed out or server is busy."); }
            if (!procRes.ok) throw new Error(procData.error || "Processing failed.");

            lastCaptureUpload = { upData, procData };
            resultImg.src = `${procData.output_url}?t=${Date.now()}`;
            resultImg.hidden = false;
            placeholder.hidden = true;
            downloadBtn.href = procData.download_url;
            downloadRow.hidden = false;
            if (clearResultBtn) clearResultBtn.hidden = false;
            statusEl.textContent =
              mode === "preview"
                ? `Live (${procData.processing_ms} ms/frame)`
                : `Captured in ${procData.processing_ms} ms.`;
            if (mode === "export") {
              showToast("Webcam snapshot converted.", "success");
            }
          } catch (err) {
            if (mode === "export") {
              statusEl.textContent = err.message || "Capture failed.";
              showToast(err.message || "Webcam processing failed.", "error");
            }
          } finally {
            inFlight = false;
            resolve();
          }
        }, "image/jpeg", 0.9);
      });
    }

    function scheduleLiveLoop() {
      clearTimeout(liveTimer);
      if (!stream || !liveToggle || !liveToggle.checked) return;
      liveTimer = setTimeout(async () => {
        await processFrame("preview", false);
        scheduleLiveLoop();
      }, 150);
    }

    startBtn.addEventListener("click", async () => {
      if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        statusEl.textContent = "Camera API is not supported in this browser or context.";
        showToast("Webcam is unavailable in this browser.", "error");
        return;
      }

      try {
        stream = await navigator.mediaDevices.getUserMedia({
          video: { width: { ideal: 1280 }, height: { ideal: 720 } },
          audio: false,
        });
        videoEl.srcObject = stream;
        startBtn.disabled = true;
        captureBtn.disabled = false;
        stopBtn.disabled = false;
        statusEl.textContent = "Camera active. Enable 'Live Auto-Convert' or click 'Capture & Save'.";
        if (liveToggle && liveToggle.checked) {
          scheduleLiveLoop();
        }
      } catch {
        statusEl.textContent = "Camera permission denied or no camera device found.";
        showToast("Could not access webcam. Please check browser permissions.", "error");
      }
    });

    liveToggle?.addEventListener("change", () => {
      if (liveToggle.checked && stream) {
        scheduleLiveLoop();
      } else {
        clearTimeout(liveTimer);
      }
    });

    stopBtn.addEventListener("click", () => {
      stopCamera();
      startBtn.disabled = false;
      captureBtn.disabled = true;
      stopBtn.disabled = true;
      statusEl.textContent = "Camera stopped.";
    });

    captureBtn.addEventListener("click", async () => {
      captureBtn.disabled = true;
      statusEl.textContent = "Converting snapshot...";
      await processFrame("export", true);
      captureBtn.disabled = false;
    });

    sendToEditorBtn?.addEventListener("click", () => {
      if (lastCaptureUpload && onSendToEditor) {
        onSendToEditor(lastCaptureUpload.upData, lastCaptureUpload.procData);
      }
    });
  }

  function stopCamera() {
    clearTimeout(liveTimer);
    liveTimer = null;
    if (stream) {
      stream.getTracks().forEach((t) => t.stop());
      stream = null;
    }
    const videoEl = document.getElementById("webcamVideo");
    if (videoEl) videoEl.srcObject = null;
  }

  return { init, stopCamera };
})();
