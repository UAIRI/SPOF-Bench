/* Per-model static report page helpers (CSP-safe: no inline scripts). */
(function () {
  function currentLang() {
    if (window.SPOF_I18N && typeof window.SPOF_I18N.getLang === "function") {
      return window.SPOF_I18N.getLang();
    }
    const docLang = String(document.documentElement.lang || "").toLowerCase();
    return docLang.startsWith("zh") ? "zh" : "en";
  }

  function applyBilingualModelText() {
    const lang = currentLang();
    const isZh = lang === "zh";

    const titleAttr = isZh ? "data-title-zh" : "data-title-en";
    const bodyTitle = document.body && document.body.getAttribute(titleAttr);
    if (bodyTitle) {
      document.title = bodyTitle;
    }

    document.querySelectorAll("[data-en][data-zh]").forEach((el) => {
      const next = el.getAttribute(isZh ? "data-zh" : "data-en");
      if (next !== null) {
        el.textContent = next;
      }
    });

    document.querySelectorAll("[data-copy-msg-en][data-copy-msg-zh]").forEach((el) => {
      const msg = el.getAttribute(isZh ? "data-copy-msg-zh" : "data-copy-msg-en");
      if (msg !== null) {
        el.setAttribute("data-copy-msg", msg);
      }
    });
  }

  function bindPngExport() {
    document.querySelectorAll("[data-export-png]").forEach((btn) => {
      if (btn.dataset.pngBound === "1") return;
      btn.dataset.pngBound = "1";
      btn.addEventListener("click", () => {
        const svgUrl = btn.getAttribute("data-export-png");
        const filename = btn.getAttribute("data-export-filename") || "spof-bench-chart.png";
        if (!svgUrl) return;
        const img = new Image();
        img.crossOrigin = "anonymous";
        img.onload = () => {
          try {
            const scale = 2;
            const w = (img.naturalWidth || 860) * scale;
            const h = (img.naturalHeight || 380) * scale;
            const canvas = document.createElement("canvas");
            canvas.width = w;
            canvas.height = h;
            const ctx = canvas.getContext("2d");
            if (!ctx) return;
            ctx.fillStyle = "#0b0b0f";
            ctx.fillRect(0, 0, w, h);
            ctx.drawImage(img, 0, 0, w, h);
            const a = document.createElement("a");
            a.href = canvas.toDataURL("image/png");
            a.download = filename;
            document.body.appendChild(a);
            a.click();
            document.body.removeChild(a);
            if (window.SPOF && typeof window.SPOF.showToast === "function") {
              window.SPOF.showToast(
                currentLang() === "zh" ? "PNG 图表已下载" : "PNG chart downloaded"
              );
            }
          } catch (_) {
            window.open(svgUrl, "_blank", "noopener,noreferrer");
          }
        };
        img.onerror = () => {
          window.open(svgUrl, "_blank", "noopener,noreferrer");
        };
        img.src = svgUrl;
      });
    });
  }

  function bindCiteAccordions() {
    document.querySelectorAll("details.cite-card summary [data-copy-target]").forEach((btn) => {
      if (btn.dataset.summaryGuardBound === "1") return;
      btn.dataset.summaryGuardBound = "1";
      btn.addEventListener("click", (e) => {
        e.preventDefault();
        e.stopPropagation();
      });
    });

    document.querySelectorAll(".cite-toggle-btn[aria-controls]").forEach((btn) => {
      if (btn.dataset.accordionBound === "1") return;
      btn.dataset.accordionBound = "1";
      btn.addEventListener("click", () => {
        const panelId = btn.getAttribute("aria-controls");
        const panel = panelId ? document.getElementById(panelId) : null;
        if (!panel) return;
        const expanded = btn.getAttribute("aria-expanded") === "true";
        const nextExpanded = !expanded;
        btn.setAttribute("aria-expanded", nextExpanded ? "true" : "false");
        panel.hidden = !nextExpanded;
        const card = btn.closest(".cite-card");
        if (card) {
          card.classList.toggle("is-open", nextExpanded);
        }
      });
    });
  }

  document.addEventListener("DOMContentLoaded", () => {
    applyBilingualModelText();
    bindPngExport();
    bindCiteAccordions();
  });

  window.addEventListener("spof:langchange", () => {
    applyBilingualModelText();
  });
})();
