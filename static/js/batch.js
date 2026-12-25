/**
 * Batch Image Processing Controller
 */
window.BatchModule = (() => {
  function init(showToast) {
    const form = document.getElementById("batchForm");
    const filesInput = document.getElementById("batchFilesInput");
    const filterSelect = document.getElementById("batchFilterSelect");
    const formatSelect = document.getElementById("batchFormatSelect");
    const runBtn = document.getElementById("runBatchBtn");
    const progressEl = document.getElementById("batchProgress");
    const summaryEl = document.getElementById("batchSummary");
    const gridEl = document.getElementById("batchResultsGrid");
    const zipBtn = document.getElementById("batchZipDownload");

    if (!form) return;

    form.addEventListener("submit", async (e) => {
      e.preventDefault();
      if (!filesInput.files || filesInput.files.length === 0) {
        showToast("Please select one or more images for batch processing.", "error");
        return;
      }

      const formData = new FormData();
      for (const file of filesInput.files) {
        formData.append("images", file);
      }
      formData.append("filter_name", filterSelect.value);
      formData.append("output_format", formatSelect.value);

      runBtn.disabled = true;
      progressEl.hidden = false;
      zipBtn.hidden = true;
      summaryEl.hidden = true;
      gridEl.innerHTML = "";

      try {
        const res = await fetch("/api/batch", {
          method: "POST",
          body: formData,
        });
        const text = await res.text();
        let data;
        try {
          data = JSON.parse(text);
        } catch {
          throw new Error("Batch processing timed out or server is busy. Try fewer images.");
        }
        if (!res.ok) {
          throw new Error(data.error || "Batch processing failed.");
        }

        summaryEl.hidden = false;
        summaryEl.textContent = `Processed ${data.total} image(s): ${data.succeeded} succeeded, ${data.failed} failed.`;

        if (data.zip_download_url) {
          zipBtn.href = data.zip_download_url;
          zipBtn.hidden = false;
        }

        data.items.forEach((item) => {
          const card = document.createElement("div");
          card.className = "result-card";
          if (item.status === "success") {
            const kb = (item.size_bytes / 1024).toFixed(1);
            card.innerHTML = `
              <img src="${item.output_url}" alt="${escapeHtml(item.original_name)}" />
              <div class="result-card-body">
                <div class="result-card-title" title="${escapeHtml(item.original_name)}">${escapeHtml(item.original_name)}</div>
                <div class="result-card-meta">${item.width}x${item.height} &bull; ${kb} KB &bull; ${item.processing_ms} ms</div>
                <div class="result-card-actions">
                  <a href="${item.download_url}" class="btn btn-secondary btn-sm btn-block">Download</a>
                </div>
              </div>
            `;
          } else {
            card.innerHTML = `
              <div class="result-card-body">
                <div class="result-card-title">${escapeHtml(item.original_name)}</div>
                <div class="result-card-meta" style="color: var(--danger);">${escapeHtml(item.error)}</div>
              </div>
            `;
          }
          gridEl.appendChild(card);
        });

        showToast(`Batch complete (${data.succeeded}/${data.total} succeeded).`, "success");
      } catch (err) {
        showToast(err.message || "Batch processing failed.", "error");
      } finally {
        runBtn.disabled = false;
        progressEl.hidden = true;
      }
    });
  }

  function escapeHtml(str) {
    const div = document.createElement("div");
    div.textContent = str || "";
    return div.innerHTML;
  }

  return { init };
})();
