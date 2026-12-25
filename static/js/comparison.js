/**
 * Before/After Comparison Controller
 * Supports draggable split slider (mouse, touch, keyboard), side-by-side, processed, and original views.
 */
window.ComparisonView = (() => {
  let currentMode = "split";
  let splitPct = 50;
  let dragging = false;

  const els = {
    splitBox: null,
    originalClip: null,
    divider: null,
    sideBox: null,
    singleBox: null,
    splitOrigImg: null,
    splitProcImg: null,
    sideOrigImg: null,
    sideProcImg: null,
    singleImg: null,
  };

  let origUrl = "";
  let procUrl = "";

  function init() {
    els.splitBox = document.getElementById("compareSplit");
    els.originalClip = document.getElementById("compareOriginalClip");
    els.divider = document.getElementById("compareDivider");
    els.sideBox = document.getElementById("compareSide");
    els.singleBox = document.getElementById("compareSingle");

    els.splitOrigImg = document.getElementById("splitOriginalImg");
    els.splitProcImg = document.getElementById("splitProcessedImg");
    els.sideOrigImg = document.getElementById("sideOriginalImg");
    els.sideProcImg = document.getElementById("sideProcessedImg");
    els.singleImg = document.getElementById("singleViewImg");

    document.querySelectorAll("[data-compare-mode]").forEach((btn) => {
      btn.addEventListener("click", () => {
        setMode(btn.dataset.compareMode);
      });
    });

    document.querySelectorAll("[data-zoom]").forEach((btn) => {
      btn.addEventListener("click", () => {
        setZoom(Number(btn.dataset.zoom));
      });
    });

    if (els.splitBox && els.divider) {
      els.splitBox.addEventListener("pointerdown", (e) => {
        dragging = true;
        els.splitBox.setPointerCapture(e.pointerId);
        updateFromClientX(e.clientX);
      });

      els.splitBox.addEventListener("pointermove", (e) => {
        if (!dragging) return;
        updateFromClientX(e.clientX);
      });

      els.splitBox.addEventListener("pointerup", () => {
        dragging = false;
      });

      els.divider.addEventListener("keydown", (e) => {
        if (e.key === "ArrowLeft") {
          setSplit(splitPct - 4);
        } else if (e.key === "ArrowRight") {
          setSplit(splitPct + 4);
        }
      });
    }
  }

  function updateFromClientX(clientX) {
    const rect = els.splitBox.getBoundingClientRect();
    if (!rect.width) return;
    const pct = ((clientX - rect.left) / rect.width) * 100;
    setSplit(pct);
  }

  function setSplit(pct) {
    splitPct = Math.max(0, Math.min(100, pct));
    if (els.originalClip) {
      els.originalClip.style.clipPath = `inset(0 ${100 - splitPct}% 0 0)`;
    }
    if (els.divider) {
      els.divider.style.left = `${splitPct}%`;
      els.divider.setAttribute("aria-valuenow", String(Math.round(splitPct)));
    }
  }

  function setImages(original, processed) {
    origUrl = original || "";
    procUrl = processed || original || "";

    if (els.splitOrigImg) els.splitOrigImg.src = origUrl;
    if (els.splitProcImg) els.splitProcImg.src = procUrl;
    if (els.sideOrigImg) els.sideOrigImg.src = origUrl;
    if (els.sideProcImg) els.sideProcImg.src = procUrl;
    renderMode();
  }

  function setMode(mode) {
    currentMode = mode;
    document.querySelectorAll("[data-compare-mode]").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.compareMode === mode);
    });
    renderMode();
  }

  function setZoom(scale) {
    document.querySelectorAll("[data-zoom]").forEach((btn) => {
      btn.classList.toggle("active", Number(btn.dataset.zoom) === scale);
    });
    const targets = [els.splitBox, els.sideBox, els.singleBox];
    targets.forEach((el) => {
      if (!el) return;
      el.style.transform = scale === 1 ? "" : `scale(${scale})`;
      el.style.transformOrigin = "top left";
    });
  }

  function renderMode() {
    if (!els.splitBox) return;
    els.splitBox.hidden = currentMode !== "split";
    els.sideBox.hidden = currentMode !== "side";
    els.singleBox.hidden = currentMode !== "processed" && currentMode !== "original";

    if (currentMode === "processed") {
      els.singleImg.src = procUrl;
    } else if (currentMode === "original") {
      els.singleImg.src = origUrl;
    }
  }

  return { init, setImages, setMode, setSplit };
})();
