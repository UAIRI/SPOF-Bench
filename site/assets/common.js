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

  async function loadJSON(path, options = {}) {
    const timeoutMs =
      typeof options === "number"
        ? options
        : options.timeoutMs ?? options.timeout ?? 12000;
    const hasAbort = typeof AbortController === "function" && timeoutMs > 0;
    const controller = hasAbort ? new AbortController() : null;
    let timer = null;
    if (controller) {
      timer = setTimeout(() => controller.abort(), timeoutMs);
    }
    try {
      const fetchOpts = controller ? { signal: controller.signal } : undefined;
      const res = await fetch(path, fetchOpts);
      if (!res.ok) throw new Error(`Failed to fetch ${path}: HTTP ${res.status}`);
      return await res.json();
    } catch (err) {
      if (err && err.name === "AbortError") {
        const timeoutErr = new Error(`Request timed out after ${timeoutMs}ms`);
        timeoutErr.isTimeout = true;
        throw timeoutErr;
      }
      throw err;
    } finally {
      if (timer !== null) clearTimeout(timer);
    }
  }

  function tText(key, fallback) {
    if (window.SPOF_I18N && typeof window.SPOF_I18N.t === "function") {
      const val = window.SPOF_I18N.t(key, fallback);
      if (val && val !== key) return val;
    }
    return fallback;
  }

  function resolveEl(target) {
    if (!target) return null;
    if (typeof target === "string") {
      return target.startsWith("#") ? document.getElementById(target.slice(1)) : document.querySelector(target);
    }
    return target;
  }

  function renderLoadState(target, state, options = {}) {
    const el = resolveEl(target);
    if (!el) return null;
    const {
      variant = "inline", // "card" | "inline" | "compact"
      colspan = null,
      loadingKey = "load.loading",
      loadingFallback = "Loading data...",
      badgeKey = "load.badge",
      badgeFallback = "Data unavailable",
      titleKey = "load.errorTitle",
      titleFallback = "Could not load data",
      descKey = "load.errorDesc",
      descFallback = "The dataset failed to load due to a network or server error. Check your connection and try again.",
      retryKey = "load.retry",
      retryFallback = "Retry loading",
      showBackLink = false,
      backHref = "index.html",
      backKey = "load.backLeaderboard",
      backFallback = "Back to Leaderboard",
      error = null,
      onRetry = null,
    } = options;

    let inner = "";
    if (state === "loading") {
      const label = esc(tText(loadingKey, loadingFallback));
      const compactCls = variant === "compact" ? " spof-load-compact" : "";
      inner = `<div class="spof-load-state${compactCls}" role="status" aria-live="polite">
        <span class="spof-spinner" aria-hidden="true"></span>
        <span>${label}</span>
      </div>`;
    } else if (state === "error") {
      const badge = esc(tText(badgeKey, badgeFallback));
      const title = esc(tText(titleKey, titleFallback));
      const desc = esc(tText(descKey, descFallback));
      const retryLabel = esc(tText(retryKey, retryFallback));
      const causePrefix = esc(tText("load.errorCause", "Details:"));
      const rawCause = error && error.message ? String(error.message) : (typeof error === "string" ? error : "");
      const causeHtml = rawCause
        ? `<p class="spof-error-cause"><span class="spof-error-cause-label">${causePrefix}</span> ${esc(rawCause)}</p>`
        : "";
      const backHtml = showBackLink
        ? `<a class="btn${variant === "compact" ? " btn-sm" : ""}" href="${esc(backHref)}">${esc(tText(backKey, backFallback))}</a>`
        : "";
      const btnCls = variant === "compact" ? "btn btn-sm btn-primary" : "btn btn-primary";

      if (variant === "compact") {
        inner = `<div class="spof-error-card spof-error-compact" role="alert">
          <div class="spof-error-compact-body">
            <span class="pill pill-red">${badge}</span>
            <span class="spof-error-compact-text">${desc}${rawCause ? ` <span class="mono spof-error-compact-cause">(${esc(rawCause)})</span>` : ""}</span>
          </div>
          <div class="spof-error-actions spof-error-actions-compact">
            <button type="button" class="${btnCls}" data-spof-retry="1">${retryLabel}</button>
            ${backHtml}
          </div>
        </div>`;
      } else {
        const cardCls = variant === "card" ? "spof-error-card" : "spof-error-card spof-error-inline";
        inner = `<div class="${cardCls}" role="alert">
          <span class="pill pill-red">${badge}</span>
          <h2 class="spof-error-title">${title}</h2>
          <p class="spof-error-desc">${desc}</p>
          ${causeHtml}
          <div class="spof-error-actions">
            <button type="button" class="${btnCls}" data-spof-retry="1">${retryLabel}</button>
            ${backHtml}
          </div>
        </div>`;
      }
    }

    const isTbody = el.tagName === "TBODY" || colspan !== null;
    if (isTbody && inner) {
      const spanAttr = colspan ? ` colspan="${Number(colspan)}"` : "";
      el.innerHTML = `<tr class="spof-load-row"><td${spanAttr}>${inner}</td></tr>`;
    } else {
      el.innerHTML = inner;
    }

    if (state === "error" && typeof onRetry === "function") {
      const retryBtn = el.querySelector("[data-spof-retry]");
      if (retryBtn) {
        retryBtn.addEventListener("click", () => {
          retryBtn.disabled = true;
          retryBtn.textContent = tText("load.retrying", "Retrying...");
          onRetry();
        });
      }
    }
    return el;
  }

  function withDataLoader(config) {
    const {
      fetcher,
      targets = [],
      hideWhileUnavailable = [],
      stripCardClassesOn = [],
      openDetailsOnError = [],
      onSuccess,
      onError = null,
    } = config;

    let status = "idle"; // "idle" | "loading" | "error" | "ready"
    let lastError = null;
    let inFlight = false;
    const savedClasses = new Map();

    function setHidden(hidden) {
      hideWhileUnavailable.forEach((sel) => {
        const node = resolveEl(sel);
        if (node) node.classList.toggle("spof-load-hidden", hidden);
      });
    }

    function setCardClassesStripped(strip) {
      stripCardClassesOn.forEach((sel) => {
        const node = resolveEl(sel);
        if (!node) return;
        if (strip) {
          if (!savedClasses.has(node)) {
            const had = ["card", "card-pad"].filter((c) => node.classList.contains(c));
            savedClasses.set(node, had);
          }
          node.classList.remove("card", "card-pad");
        } else {
          const had = savedClasses.get(node);
          if (had) {
            had.forEach((c) => node.classList.add(c));
          }
        }
      });
    }

    function renderCurrentState() {
      if (status !== "loading" && status !== "error") return;
      targets.forEach((tCfg) => {
        renderLoadState(tCfg.target, status, {
          ...tCfg,
          error: lastError,
          onRetry: run,
        });
      });
    }

    async function run() {
      if (inFlight) return;
      inFlight = true;
      status = "loading";
      lastError = null;
      setHidden(true);
      setCardClassesStripped(true);
      renderCurrentState();
      try {
        const data = await fetcher();
        status = "ready";
        setHidden(false);
        setCardClassesStripped(false);
        if (typeof onSuccess === "function") {
          await onSuccess(data);
        }
      } catch (err) {
        status = "error";
        lastError = err;
        console.error(err);
        openDetailsOnError.forEach((sel) => {
          const detailsEl = resolveEl(sel);
          if (detailsEl && detailsEl.tagName === "DETAILS") {
            detailsEl.open = true;
          }
        });
        renderCurrentState();
        if (typeof onError === "function") {
          onError(err);
        }
      } finally {
        inFlight = false;
      }
    }

    window.addEventListener("spof:langchange", () => {
      if (status === "loading" || status === "error") {
        renderCurrentState();
      }
    });

    return { run, getStatus: () => status };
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

  return {
    esc,
    safeColor,
    fmtSigned,
    fmtValClass,
    fmtP,
    showToast,
    copyText,
    loadJSON,
    renderLoadState,
    withDataLoader,
    runWithLoadState,
    initSegmentedControl,
  };
})();
