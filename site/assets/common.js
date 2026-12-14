/* Shared utilities for SPOF-Bench v0.7.0 dark-only static site */
window.SPOF = (function () {
  function esc(s) {
    return String(s ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  const HEX_COLOR_RE = /^#(?:[0-9a-fA-F]{3}|[0-9a-fA-F]{4}|[0-9a-fA-F]{6}|[0-9a-fA-F]{8})$/;
  function safeColor(value, fallback = "#60a5fa") {
    if (typeof value !== "string") return fallback;
    const trimmed = value.trim();
    return HEX_COLOR_RE.test(trimmed) ? trimmed : fallback;
  }

  function fmtSigned(v, dec = 1, suffix = "") {
    if (v === null || v === undefined || Number.isNaN(Number(v))) return "—";
    const n = Number(v);
    const sign = n > 0 ? "+" : "";
    return `${sign}${n.toFixed(dec)}${suffix}`;
  }

  function fmtValClass(v) {
    if (v === null || v === undefined) return "";
    return Number(v) >= 0 ? "val-pos" : "val-neg";
  }

  function fmtP(p) {
    if (p === null || p === undefined) return "—";
    const n = Number(p);
    if (n < 0.0001) return "<0.0001";
    return n.toFixed(4);
  }

  let toastTimer = null;
  function showToast(msg) {
    let el = document.getElementById("spof-toast");
    if (!el) {
      el = document.createElement("div");
      el.id = "spof-toast";
      el.className = "toast";
      document.body.appendChild(el);
    }
    el.textContent = msg;
    el.classList.add("show");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => el.classList.remove("show"), 2200);
  }

  async function copyText(text, label = "Copied to clipboard") {
    try {
      await navigator.clipboard.writeText(text);
      showToast(label);
    } catch {
      const ta = document.createElement("textarea");
      ta.value = text;
      document.body.appendChild(ta);
      ta.select();
      document.execCommand("copy");
      document.body.removeChild(ta);
      showToast(label);
    }
  }

  function bindCopyButtons() {
    document.querySelectorAll("[data-copy], [data-copy-target]").forEach((btn) => {
      if (btn.dataset.copyBound === "1") return;
      btn.dataset.copyBound = "1";
      btn.addEventListener("click", () => {
        const targetId = btn.getAttribute("data-copy-target");
        const copySpec = btn.getAttribute("data-copy");
        let txt = "";
        if (targetId) {
          const cleanId = targetId.trim().replace(/^#/, "");
          const el = cleanId ? document.getElementById(cleanId) : null;
          txt = el ? el.textContent.trim() : "";
        } else if (copySpec) {
          const el = copySpec.startsWith("#") ? document.querySelector(copySpec) : null;
          txt = el ? el.textContent.trim() : copySpec;
        }
        if (txt) {
          copyText(txt, btn.getAttribute("data-copy-msg") || "Copied to clipboard");
        }
      });
    });
  }

  async function loadJSON(path) {
    const res = await fetch(path);
    if (!res.ok) throw new Error(`Failed to fetch ${path}: HTTP ${res.status}`);
    return res.json();
  }

  function isZhLang() {
    return Boolean(window.SPOF_I18N && window.SPOF_I18N.getLang() === "zh");
  }

  function resolveContainer(container) {
    if (!container) return document.querySelector("main") || document.body;
    if (typeof container === "string") {
      return document.querySelector(container) || document.querySelector("main") || document.body;
    }
    return container;
  }

  function clearLoadBanners(host) {
    if (!host || !host.querySelectorAll) return;
    host.querySelectorAll("[data-spof-load-status]").forEach((el) => {
      if (typeof el.remove === "function") el.remove();
      else if (el.parentNode) el.parentNode.removeChild(el);
    });
  }

  function runWithLoadState(options = {}) {
    const {
      container,
      load,
      loadingText = "Loading data…",
      loadingTextZh = "正在加载数据…",
      errorTitle = "Unable to load data",
      errorTitleZh = "数据加载失败",
      errorBody = "Could not load required benchmark data. Please try again.",
      errorBodyZh = "无法加载所需评测数据，请检查网络后重试。",
      retryText = "Retry",
      retryTextZh = "重试",
    } = options;

    if (typeof load !== "function") {
      return Promise.resolve(null);
    }

    const host = resolveContainer(container);
    let currentBanner = null;
    let currentMode = null;
    let lastError = null;
    let langListenerBound = false;

    function mountBanner(el) {
      if (!host) return;
      clearLoadBanners(host);
      if (typeof host.prepend === "function") {
        host.prepend(el);
      } else if (host.firstChild) {
        host.insertBefore(el, host.firstChild);
      } else {
        host.appendChild(el);
      }
      currentBanner = el;
    }

    function detachLangListener() {
      if (langListenerBound && typeof window.removeEventListener === "function") {
        window.removeEventListener("spof:langchange", onLangChange);
        langListenerBound = false;
      }
    }

    function attachLangListener() {
      if (!langListenerBound && typeof window.addEventListener === "function") {
        window.addEventListener("spof:langchange", onLangChange);
        langListenerBound = true;
      }
    }

    function renderLoading() {
      currentMode = "loading";
      if (!host) return;
      const zh = isZhLang();
      const banner = document.createElement("div");
      banner.className = "spof-load-status spof-load-loading";
      banner.setAttribute("role", "status");
      banner.setAttribute("aria-live", "polite");
      banner.setAttribute("data-spof-load-status", "loading");
      banner.textContent = zh ? loadingTextZh : loadingText;
      mountBanner(banner);
    }

    function renderError(err) {
      currentMode = "error";
      lastError = err;
      if (!host) return;
      const zh = isZhLang();
      const banner = document.createElement("div");
      banner.className = "spof-load-status spof-load-error kumo-banner";
      banner.setAttribute("role", "alert");
      banner.setAttribute("data-spof-load-status", "error");

      const detail = err && err.message ? String(err.message) : "";
      banner.innerHTML = `
        <div class="spof-load-error-text">
          <strong>${esc(zh ? errorTitleZh : errorTitle)}</strong>
          <span>${esc(zh ? errorBodyZh : errorBody)}${detail ? ` (${esc(detail)})` : ""}</span>
        </div>
        <button type="button" class="btn btn-sm spof-retry-btn">${esc(zh ? retryTextZh : retryText)}</button>
      `;

      const retryBtn = banner.querySelector(".spof-retry-btn");
      if (retryBtn) {
        retryBtn.addEventListener("click", () => {
          attempt();
        });
      }

      mountBanner(banner);
      attachLangListener();
    }

    function onLangChange() {
      if (currentMode === "loading") {
        renderLoading();
      } else if (currentMode === "error") {
        renderError(lastError);
      }
    }

    async function attempt() {
      clearLoadBanners(host);
      renderLoading();
      try {
        const result = await load();
        currentMode = null;
        lastError = null;
        clearLoadBanners(host);
        currentBanner = null;
        detachLangListener();
        return result;
      } catch (err) {
        console.error(err);
        renderError(err);
        return null;
      }
    }

    return attempt();
  }

  function initSegmentedControl(container, options = {}) {
    const root = typeof container === "string" ? document.querySelector(container) : container;
    if (!root) return null;
    const {
      buttonSelector = ".tab-btn",
      valueAttr = "data-value",
      initialValue = null,
      onChange = null,
    } = options;
    const buttons = Array.from(root.querySelectorAll(buttonSelector));
    if (!buttons.length) return null;

    function setActive(value, { silent = false } = {}) {
      let matched = null;
      buttons.forEach((btn) => {
        const isMatch = btn.getAttribute(valueAttr) === value;
        if (isMatch) matched = btn;
        btn.classList.toggle("active", isMatch);
        btn.setAttribute("aria-pressed", isMatch ? "true" : "false");
      });
      if (!silent && typeof onChange === "function" && matched) {
        onChange(value, matched);
      }
      return matched;
    }

    buttons.forEach((btn) => {
      btn.addEventListener("click", () => {
        setActive(btn.getAttribute(valueAttr));
      });
    });

    const defaultBtn = buttons.find((b) => b.classList.contains("active")) || buttons[0];
    const startVal =
      initialValue !== null && initialValue !== undefined
        ? initialValue
        : defaultBtn.getAttribute(valueAttr);
    setActive(startVal, { silent: true });

    return { setActive, buttons };
  }

  document.addEventListener("DOMContentLoaded", () => {
    bindCopyButtons();
  });

  return { esc, safeColor, fmtSigned, fmtValClass, fmtP, showToast, copyText, loadJSON, runWithLoadState, initSegmentedControl };
})();
