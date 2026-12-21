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
      if (typeof el.setAttribute === "function") {
        el.setAttribute("role", "status");
        el.setAttribute("aria-live", "polite");
        el.setAttribute("aria-atomic", "true");
      }
      document.body.appendChild(el);
    } else if (typeof el.getAttribute === "function" && typeof el.setAttribute === "function") {
      if (!el.getAttribute("role")) el.setAttribute("role", "status");
      if (!el.getAttribute("aria-live")) el.setAttribute("aria-live", "polite");
      if (!el.getAttribute("aria-atomic")) el.setAttribute("aria-atomic", "true");
    }
    el.textContent = msg;
    el.classList.add("show");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => el.classList.remove("show"), 2200);
  }

  const fallbackLiveRegions = new Map();
  function announceLive(id, message) {
    if (typeof document === "undefined" || !id) return;
    let el = typeof document.getElementById === "function" ? document.getElementById(id) : null;
    if (!el) {
      el = fallbackLiveRegions.get(id) || null;
      if (
        !el &&
        document.body &&
        typeof document.createElement === "function" &&
        typeof document.body.appendChild === "function"
      ) {
        el = document.createElement("div");
        el.id = id;
        el.className = "sr-only";
        if (typeof el.setAttribute === "function") {
          el.setAttribute("role", "status");
          el.setAttribute("aria-live", "polite");
          el.setAttribute("aria-atomic", "true");
        }
        document.body.appendChild(el);
        fallbackLiveRegions.set(id, el);
      }
    }
    if (el) {
      el.textContent = message || "";
    }
  }

  async function copyText(text, label) {
    const toastLabel = label || tText("toast.copied", "Copied to clipboard");
    try {
      await navigator.clipboard.writeText(text);
      showToast(toastLabel);
    } catch {
      const ta = document.createElement("textarea");
      ta.value = text;
      document.body.appendChild(ta);
      ta.select();
      document.execCommand("copy");
      document.body.removeChild(ta);
      showToast(toastLabel);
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
          copyText(txt, btn.getAttribute("data-copy-msg") || tText("toast.copied", "Copied to clipboard"));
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
    if (typeof window !== "undefined" && window.SPOF_I18N && typeof window.SPOF_I18N.t === "function") {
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
      backHref = "/",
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

  function hasPrerenderedContent(target) {
    const el = resolveEl(target);
    if (!el) return false;
    if (el.children && el.children.length > 0) {
      return Array.from(el.children).some((ch) => {
        const cls = ch && ch.classList;
        if (
          cls &&
          typeof cls.contains === "function" &&
          (cls.contains("spof-load-state") ||
            cls.contains("spof-error-card") ||
            cls.contains("spof-load-row"))
        ) {
          return false;
        }
        return true;
      });
    }
    const html = typeof el.innerHTML === "string" ? el.innerHTML.trim() : "";
    if (!html) return false;
    const stripped = html.replace(/<!--[\s\S]*?-->/g, "").trim();
    if (!stripped) return false;
    if (
      stripped.includes("spof-load-state") ||
      stripped.includes("spof-error-card") ||
      stripped.includes("spof-load-row")
    ) {
      return false;
    }
    return true;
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
    let hydratingPrerendered = false;
    const savedClasses = new Map();

    function setHidden(hidden) {
      hideWhileUnavailable.forEach((sel) => {
        const node = resolveEl(sel);
        if (node) node.classList.toggle("spof-load-hidden", hidden);
      });
      syncStickyScrollOffset();
      scheduleStickyOffsetSync();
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
        if (status === "loading" && hydratingPrerendered && hasPrerenderedContent(tCfg.target)) {
          return;
        }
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
      const prevStatus = status;
      const preserveSsr =
        prevStatus === "idle" &&
        targets.length > 0 &&
        targets.some((tCfg) => hasPrerenderedContent(tCfg.target));
      hydratingPrerendered = preserveSsr;
      status = "loading";
      lastError = null;
      if (!preserveSsr) {
        setHidden(true);
        setCardClassesStripped(true);
        renderCurrentState();
      } else {
        // Render spinner only on any target that lacks SSR content while keeping prerendered DOM intact
        renderCurrentState();
      }
      try {
        const data = await fetcher();
        status = "ready";
        hydratingPrerendered = false;
        setHidden(false);
        setCardClassesStripped(false);
        if (typeof onSuccess === "function") {
          await onSuccess(data);
        }
      } catch (err) {
        status = "error";
        hydratingPrerendered = false;
        lastError = err;
        console.error(err);
        setHidden(true);
        setCardClassesStripped(true);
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
      if (status === "error" || (status === "loading" && !hydratingPrerendered)) {
        renderCurrentState();
      }
    });

    return { run, getStatus: () => status };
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

    const rootRole =
      typeof root.getAttribute === "function" ? String(root.getAttribute("role") || "").toLowerCase() : "";
    const isTablist =
      rootRole === "tablist" ||
      buttons.some(
        (b) => typeof b.getAttribute === "function" && String(b.getAttribute("role") || "").toLowerCase() === "tab"
      );

    function setActive(value, { silent = false } = {}) {
      let matched = null;
      buttons.forEach((btn) => {
        const isMatch = btn.getAttribute(valueAttr) === value;
        if (isMatch) matched = btn;
        btn.classList.toggle("active", isMatch);
        if (isTablist) {
          btn.setAttribute("aria-selected", isMatch ? "true" : "false");
          btn.setAttribute("tabindex", isMatch ? "0" : "-1");
        } else {
          btn.setAttribute("aria-pressed", isMatch ? "true" : "false");
        }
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
      btn.addEventListener("keydown", (e) => {
        if (!e || e.altKey || e.ctrlKey || e.metaKey) return;
        const enabled = buttons.filter((b) => !b.disabled);
        if (enabled.length < 2) return;
        const curIdx = enabled.indexOf(btn);
        if (curIdx < 0) return;
        let nextIdx = -1;
        if (e.key === "ArrowRight") {
          nextIdx = (curIdx + 1) % enabled.length;
        } else if (e.key === "ArrowLeft") {
          nextIdx = (curIdx - 1 + enabled.length) % enabled.length;
        } else if (e.key === "Home") {
          nextIdx = 0;
        } else if (e.key === "End") {
          nextIdx = enabled.length - 1;
        }
        if (nextIdx < 0) return;
        if (typeof e.preventDefault === "function") e.preventDefault();
        if (typeof e.stopPropagation === "function") e.stopPropagation();
        const target = enabled[nextIdx];
        setActive(target.getAttribute(valueAttr));
        if (typeof target.focus === "function") {
          target.focus();
        }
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

  const SCROLLABLE_SELECTOR = ".table-scroll, .cot-box, pre.code-block, .pareto-scroll-wrap";
  const STICKY_OVERLAY_SELECTOR = ".site-nav, .timeline-bar";
  const STICKY_OFFSET_BUFFER_PX = 16;
  const STICKY_OFFSET_MAX_VIEWPORT_RATIO = 0.45;
  const observedScrollables = typeof WeakSet === "function" ? new WeakSet() : null;
  const observedStickyOverlays = typeof WeakSet === "function" ? new WeakSet() : null;
  let scrollResizeObserver = null;
  let scrollSyncQueued = false;
  let stickySyncQueued = false;
  let scrollEventsBound = false;

  function isZhLang() {
    if (window.SPOF_I18N && typeof window.SPOF_I18N.getLang === "function") {
      return window.SPOF_I18N.getLang() === "zh";
    }
    const htmlLang = document && document.documentElement && document.documentElement.lang;
    return typeof htmlLang === "string" && htmlLang.toLowerCase().startsWith("zh");
  }

  function cleanLabelText(raw) {
    return String(raw || "").replace(/\s+/g, " ").trim();
  }

  function isControlOnlyHeaderChild(child) {
    if (!child) return true;
    const tag = child.tagName ? String(child.tagName).toUpperCase() : "";
    if (tag === "BUTTON" || tag === "A") return true;
    const role = typeof child.getAttribute === "function" ? String(child.getAttribute("role") || "").toLowerCase() : "";
    if (role === "group" || role === "tablist" || role === "toolbar") return true;
    const cls = child.classList;
    if (
      cls &&
      typeof cls.contains === "function" &&
      (cls.contains("tabs") || cls.contains("tab-group") || cls.contains("submit-card-controls"))
    ) {
      return true;
    }
    if (typeof child.matches === "function") {
      try {
        if (child.matches('.tabs, .tab-group, .submit-card-controls, [role="group"], [role="tablist"], [role="toolbar"]')) {
          return true;
        }
      } catch (_) {}
    }
    return false;
  }

  function extractHeaderText(headEl) {
    if (!headEl) return "";
    if (headEl.children && headEl.children.length) {
      for (const child of Array.from(headEl.children)) {
        if (isControlOnlyHeaderChild(child)) continue;
        const txt = cleanLabelText(child.textContent);
        if (txt) return txt;
      }
      return "";
    }
    return cleanLabelText(headEl.textContent);
  }

  function findPrecedingHeadingText(el) {
    let cur = el;
    while (cur && cur !== document.body && cur !== document.documentElement) {
      let sib = cur.previousElementSibling;
      while (sib) {
        const tag = sib.tagName ? String(sib.tagName).toUpperCase() : "";
        if (/^H[1-6]$/.test(tag)) {
          const txt = cleanLabelText(sib.textContent);
          if (txt) return txt;
        }
        if (typeof sib.querySelector === "function") {
          const heading = sib.querySelector(".section-title, h2, h3, h4, .pane-sec-head span, .pane-sec-head");
          if (heading) {
            const txt = cleanLabelText(heading.textContent);
            if (txt) return txt;
          }
        }
        sib = sib.previousElementSibling;
      }
      const parent = cur.parentElement;
      if (!parent) break;
      const pTag = parent.tagName ? String(parent.tagName).toUpperCase() : "";
      if (pTag === "DETAILS" || pTag === "SECTION" || pTag === "MAIN" || pTag === "ARTICLE") {
        break;
      }
      cur = parent;
    }
    return "";
  }

  function deriveScrollableLabel(el) {
    const zh = isZhLang();
    const i18nKey = typeof el.getAttribute === "function" ? el.getAttribute("data-scroll-label-i18n") : null;
    if (i18nKey) {
      const translated = cleanLabelText(tText(i18nKey, ""));
      if (translated) return translated;
    }
    if (typeof el.getAttribute === "function") {
      if (zh) {
        const zhAttr = cleanLabelText(el.getAttribute("data-scroll-label-zh"));
        if (zhAttr) return zhAttr;
      }
      const explicit = cleanLabelText(el.getAttribute("data-scroll-label"));
      if (explicit) return explicit;
    }

    if (typeof el.closest === "function") {
      const layerCard = el.closest(".kumo-layer-card");
      if (layerCard && typeof layerCard.querySelector === "function") {
        const head = layerCard.querySelector(".kumo-layer-head");
        const headText = extractHeaderText(head);
        if (headText) return headText;
      }

      const modelPane = el.closest(".model-pane");
      if (modelPane) {
        const modelName =
          typeof modelPane.querySelector === "function"
            ? cleanLabelText(modelPane.querySelector(".pane-head strong")?.textContent)
            : "";
        const details = el.closest("details");
        let subLabel = "";
        if (details && modelPane.contains(details) && typeof details.querySelector === "function") {
          subLabel = cleanLabelText(details.querySelector("summary")?.textContent);
        }
        if (!subLabel) {
          subLabel = findPrecedingHeadingText(el);
        }
        if (modelName && subLabel) return `${modelName} — ${subLabel}`;
        if (subLabel) return subLabel;
        if (modelName) return modelName;
      }
    }

    const nearbyHeading = findPrecedingHeadingText(el);
    if (nearbyHeading) return nearbyHeading;

    if (typeof el.closest === "function") {
      const details = el.closest("details");
      if (details && typeof details.querySelector === "function") {
        const summaryText = cleanLabelText(details.querySelector("summary")?.textContent);
        if (summaryText) return summaryText;
      }
      const section = el.closest("section");
      if (section && typeof section.querySelector === "function") {
        const titleEl = section.querySelector(".section-title, h2, h3");
        const titleText = cleanLabelText(titleEl?.textContent);
        if (titleText) return titleText;
      }
    }

    const isPareto =
      el.classList && typeof el.classList.contains === "function" && el.classList.contains("pareto-scroll-wrap");
    if (isPareto) {
      return tText("aria.paretoScroll", zh ? "二维帕累托图（可左右滚动）" : "2D Pareto chart (horizontally scrollable)");
    }
    const isCot = el.classList && typeof el.classList.contains === "function" && el.classList.contains("cot-box");
    if (isCot) return zh ? "可滚动推理摘录" : "Scrollable reasoning excerpt";
    const isTable = el.classList && typeof el.classList.contains === "function" && el.classList.contains("table-scroll");
    if (isTable) return zh ? "可滚动数据表" : "Scrollable data table";
    return zh ? "可滚动代码块" : "Scrollable code block";
  }

  function scheduleScrollableSync(root = document) {
    if (scrollSyncQueued) return;
    scrollSyncQueued = true;
    const runSync = () => {
      scrollSyncQueued = false;
      syncScrollableRegions(root);
    };
    if (typeof requestAnimationFrame === "function") {
      requestAnimationFrame(runSync);
    } else if (typeof setTimeout === "function") {
      setTimeout(runSync, 16);
    } else {
      runSync();
    }
  }

  function scheduleStickyOffsetSync() {
    if (stickySyncQueued) return;
    stickySyncQueued = true;
    const runSync = () => {
      stickySyncQueued = false;
      syncStickyScrollOffset();
    };
    if (typeof requestAnimationFrame === "function") {
      requestAnimationFrame(runSync);
    } else if (typeof setTimeout === "function") {
      setTimeout(runSync, 16);
    } else {
      runSync();
    }
  }

  function syncStickyScrollOffset() {
    const docEl = document && document.documentElement;
    if (!docEl || !docEl.style || typeof docEl.style.setProperty !== "function") return 0;
    if (typeof document.querySelectorAll !== "function") return 0;

    const overlays = document.querySelectorAll(STICKY_OVERLAY_SELECTOR);
    const obs = ensureScrollObserver();
    let maxBottom = 0;

    if (overlays && typeof overlays.forEach === "function") {
      overlays.forEach((el) => {
        if (!el) return;
        if (obs && observedStickyOverlays && !observedStickyOverlays.has(el)) {
          observedStickyOverlays.add(el);
          try {
            obs.observe(el);
          } catch (_) {}
        }

        if (el.classList && typeof el.classList.contains === "function" && el.classList.contains("spof-load-hidden")) {
          return;
        }

        const cs =
          typeof window !== "undefined" && typeof window.getComputedStyle === "function"
            ? window.getComputedStyle(el)
            : null;
        if (!cs) return;
        if (cs.display === "none" || cs.visibility === "hidden") return;
        if (cs.position !== "sticky" && cs.position !== "fixed") return;

        const stickyTop = Number.parseFloat(cs.top);
        if (!Number.isFinite(stickyTop)) return;

        const rect = typeof el.getBoundingClientRect === "function" ? el.getBoundingClientRect() : null;
        const height = rect ? Number(rect.height) : Number(el.offsetHeight) || 0;
        const width = rect ? Number(rect.width) : Number(el.offsetWidth) || 0;
        if (!(height > 0 && width > 0)) return;

        const bottomEdge = Math.max(0, stickyTop) + height;
        if (bottomEdge > maxBottom) {
          maxBottom = bottomEdge;
        }
      });
    }

    if (maxBottom <= 0) {
      if (typeof docEl.style.removeProperty === "function") {
        docEl.style.removeProperty("--sticky-scroll-offset");
      }
      return 0;
    }

    let offset = Math.ceil(maxBottom) + STICKY_OFFSET_BUFFER_PX;
    const viewportH = typeof window !== "undefined" ? Number(window.innerHeight) || 0 : 0;
    if (viewportH > 0) {
      const maxAllowed = Math.floor(viewportH * STICKY_OFFSET_MAX_VIEWPORT_RATIO);
      if (maxAllowed > 0 && offset > maxAllowed) {
        offset = maxAllowed;
      }
    }

    docEl.style.setProperty("--sticky-scroll-offset", `${offset}px`);
    return offset;
  }

  function ensureScrollObserver() {
    if (scrollResizeObserver || typeof ResizeObserver !== "function") return scrollResizeObserver;
    scrollResizeObserver = new ResizeObserver(() => {
      scheduleScrollableSync(document);
      scheduleStickyOffsetSync();
    });
    if (document && document.documentElement) {
      try {
        scrollResizeObserver.observe(document.documentElement);
      } catch (_) {}
    }
    return scrollResizeObserver;
  }

  function syncScrollableElement(el) {
    if (!el || typeof el.setAttribute !== "function" || typeof el.removeAttribute !== "function") return;
    const obs = ensureScrollObserver();
    if (obs && observedScrollables && !observedScrollables.has(el)) {
      observedScrollables.add(el);
      try {
        obs.observe(el);
      } catch (_) {}
    }

    const scrollW = Number(el.scrollWidth) || 0;
    const clientW = Number(el.clientWidth) || 0;
    const scrollH = Number(el.scrollHeight) || 0;
    const clientH = Number(el.clientHeight) || 0;
    const overflows = scrollW > clientW + 1 || scrollH > clientH + 1;
    const ds = el.dataset || null;

    if (overflows) {
      el.setAttribute("tabindex", "0");
      if (!el.getAttribute("role")) {
        el.setAttribute("role", "region");
        if (ds) ds.scrollManagedRole = "1";
      }
      const hasAuthorLabel =
        (el.getAttribute("aria-label") && (!ds || ds.scrollManagedLabel !== "1")) ||
        Boolean(el.getAttribute("aria-labelledby"));
      if (!hasAuthorLabel) {
        const label = deriveScrollableLabel(el);
        if (label) {
          el.setAttribute("aria-label", label);
          if (ds) ds.scrollManagedLabel = "1";
        }
      }
    } else {
      el.removeAttribute("tabindex");
      if (ds && ds.scrollManagedRole === "1") {
        el.removeAttribute("role");
        delete ds.scrollManagedRole;
      }
      if (ds && ds.scrollManagedLabel === "1") {
        el.removeAttribute("aria-label");
        delete ds.scrollManagedLabel;
      }
    }
  }

  function syncScrollableRegions(root = document) {
    const scope = root || document;
    if (!scope) return 0;
    const targets = [];
    if (typeof scope.matches === "function" && scope.matches(SCROLLABLE_SELECTOR)) {
      targets.push(scope);
    }
    if (typeof scope.querySelectorAll === "function") {
      const found = scope.querySelectorAll(SCROLLABLE_SELECTOR);
      if (found && typeof found.forEach === "function") {
        found.forEach((el) => targets.push(el));
      }
    }
    targets.forEach(syncScrollableElement);
    return targets.length;
  }

  function centerActiveNavLink() {
    if (typeof document === "undefined" || typeof document.querySelector !== "function") return;
    const navLinks = document.querySelector(".nav-links");
    if (!navLinks || typeof navLinks.querySelector !== "function") return;
    const active = navLinks.querySelector("a.active, a[aria-current='page'], .nav-dropdown-trigger.active");
    if (!active) return;
    const scrollW = Number(navLinks.scrollWidth) || 0;
    const clientW = Number(navLinks.clientWidth) || 0;
    if (scrollW <= clientW + 1) return;
    const targetLeft = Math.max(
      0,
      Math.min(
        scrollW - clientW,
        Math.round((Number(active.offsetLeft) || 0) - (clientW - (Number(active.offsetWidth) || 0)) / 2)
      )
    );
    navLinks.scrollLeft = targetLeft;
  }

  let navDropdownsBound = false;
  const navDropdownEntries = [];

  function positionNavDropdownMenu(entry) {
    const { dd, trigger, menu } = entry;
    if (!dd || !trigger || !menu || !menu.style) return;
    const navLinks = typeof dd.closest === "function" ? dd.closest(".nav-links") : null;
    const cs =
      navLinks && typeof window !== "undefined" && typeof window.getComputedStyle === "function"
        ? window.getComputedStyle(navLinks)
        : null;
    const hasMask = Boolean(
      cs && ((cs.maskImage && cs.maskImage !== "none") || (cs.webkitMaskImage && cs.webkitMaskImage !== "none"))
    );
    const clipsMenu = Boolean(cs && (cs.overflowX !== "visible" || cs.overflowY !== "visible" || hasMask));
    if (!clipsMenu) {
      if (menu.parentElement !== dd) {
        dd.appendChild(menu);
      }
      menu.style.position = "";
      menu.style.top = "";
      menu.style.left = "";
      menu.style.right = "";
      return;
    }
    if (document.body && menu.parentElement !== document.body) {
      document.body.appendChild(menu);
    }
    const trigRect = typeof trigger.getBoundingClientRect === "function" ? trigger.getBoundingClientRect() : null;
    if (!trigRect) return;
    const viewportW = typeof window !== "undefined" ? Number(window.innerWidth) || 0 : 0;
    const menuW = Math.max(Number(menu.offsetWidth) || 0, 164);
    let left = trigRect.right - menuW;
    if (viewportW > 0) {
      left = Math.max(8, Math.min(viewportW - menuW - 8, left));
    } else {
      left = Math.max(8, left);
    }
    menu.style.position = "fixed";
    menu.style.top = `${Math.round(trigRect.bottom + 6)}px`;
    menu.style.left = `${Math.round(left)}px`;
    menu.style.right = "auto";
  }

  function closeNavDropdownEntry(entry) {
    const { dd, trigger, menu } = entry;
    dd.classList.remove("is-open");
    trigger.setAttribute("aria-expanded", "false");
    menu.hidden = true;
    if (menu.parentElement !== dd) {
      dd.appendChild(menu);
    }
    if (menu.style) {
      menu.style.position = "";
      menu.style.top = "";
      menu.style.left = "";
      menu.style.right = "";
    }
  }

  function closeAllNavDropdowns(exceptEntry = null) {
    navDropdownEntries.forEach((entry) => {
      if (entry === exceptEntry) return;
      if (entry.dd.classList.contains("is-open")) {
        closeNavDropdownEntry(entry);
      }
    });
  }

  function bindNavDropdowns() {
    if (navDropdownsBound) return;
    if (typeof document === "undefined" || typeof document.querySelectorAll !== "function") return;
    const dropdowns = document.querySelectorAll(".nav-dropdown");
    if (!dropdowns || !dropdowns.length) return;
    navDropdownsBound = true;

    dropdowns.forEach((dd) => {
      const trigger = dd.querySelector(".nav-dropdown-trigger");
      const menu = dd.querySelector(".nav-dropdown-menu");
      if (!trigger || !menu) return;
      const entry = { dd, trigger, menu };
      navDropdownEntries.push(entry);

      const setOpen = (open, { focusFirst = false } = {}) => {
        if (open) {
          closeAllNavDropdowns(entry);
          dd.classList.add("is-open");
          trigger.setAttribute("aria-expanded", "true");
          menu.hidden = false;
          positionNavDropdownMenu(entry);
          if (focusFirst) {
            const firstLink = menu.querySelector("a");
            if (firstLink && typeof firstLink.focus === "function") firstLink.focus();
          }
        } else {
          closeNavDropdownEntry(entry);
        }
      };

      trigger.addEventListener("click", (e) => {
        e.stopPropagation();
        setOpen(!dd.classList.contains("is-open"));
      });

      trigger.addEventListener("keydown", (e) => {
        if (e.key === "ArrowDown") {
          e.preventDefault();
          setOpen(true, { focusFirst: true });
        } else if (e.key === "Escape" && dd.classList.contains("is-open")) {
          e.preventDefault();
          setOpen(false);
        }
      });

      menu.addEventListener("keydown", (e) => {
        const items = Array.from(menu.querySelectorAll("a"));
        if (!items.length) return;
        const curIdx = items.indexOf(document.activeElement);
        if (e.key === "ArrowDown") {
          e.preventDefault();
          items[(curIdx + 1) % items.length].focus();
        } else if (e.key === "ArrowUp") {
          e.preventDefault();
          items[(curIdx - 1 + items.length) % items.length].focus();
        } else if (e.key === "Home") {
          e.preventDefault();
          items[0].focus();
        } else if (e.key === "End") {
          e.preventDefault();
          items[items.length - 1].focus();
        } else if (e.key === "Escape") {
          e.preventDefault();
          setOpen(false);
          trigger.focus();
        }
      });

      const handleFocusOut = (e) => {
        const next = e.relatedTarget;
        if (dd.classList.contains("is-open") && next && !dd.contains(next) && !menu.contains(next)) {
          setOpen(false);
        }
      };
      dd.addEventListener("focusout", handleFocusOut);
      menu.addEventListener("focusout", handleFocusOut);
    });

    document.addEventListener("click", (e) => {
      const target = e.target;
      if (
        !target ||
        typeof target.closest !== "function" ||
        (!target.closest(".nav-dropdown") && !target.closest(".nav-dropdown-menu"))
      ) {
        closeAllNavDropdowns();
      }
    });

    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape") {
        closeAllNavDropdowns();
      }
    });

    if (typeof window !== "undefined" && typeof window.addEventListener === "function") {
      window.addEventListener("resize", () => {
        navDropdownEntries.forEach((entry) => {
          if (entry.dd.classList.contains("is-open")) {
            positionNavDropdownMenu(entry);
          }
        });
      });
      const navLinksEl = document.querySelector(".nav-links");
      if (navLinksEl && typeof navLinksEl.addEventListener === "function") {
        navLinksEl.addEventListener(
          "scroll",
          () => {
            navDropdownEntries.forEach((entry) => {
              if (entry.dd.classList.contains("is-open")) {
                positionNavDropdownMenu(entry);
              }
            });
          },
          { passive: true }
        );
      }
    }
  }

  function bindScrollableRegionEvents() {
    if (scrollEventsBound) return;
    scrollEventsBound = true;

    if (document && typeof document.addEventListener === "function") {
      document.addEventListener(
        "toggle",
        (e) => {
          const target = e && e.target;
          if (target && String(target.tagName || "").toUpperCase() === "DETAILS") {
            syncScrollableRegions(target);
          }
        },
        true
      );
    }

    if (typeof window !== "undefined" && typeof window.addEventListener === "function") {
      if (typeof ResizeObserver !== "function") {
        window.addEventListener("resize", () => scheduleScrollableSync(document));
      }
      window.addEventListener("resize", () => {
        scheduleStickyOffsetSync();
        centerActiveNavLink();
      });
      window.addEventListener("load", () => {
        syncScrollableRegions(document);
        syncStickyScrollOffset();
        centerActiveNavLink();
      });
      window.addEventListener("spof:langchange", () => {
        syncScrollableRegions(document);
        syncStickyScrollOffset();
        centerActiveNavLink();
      });
    }

    if (document && document.fonts && document.fonts.ready && typeof document.fonts.ready.then === "function") {
      document.fonts.ready.then(() => scheduleStickyOffsetSync()).catch(() => {});
    }
  }

  document.addEventListener("DOMContentLoaded", () => {
    bindCopyButtons();
    bindNavDropdowns();
    bindScrollableRegionEvents();
    syncScrollableRegions(document);
    scheduleScrollableSync(document);
    syncStickyScrollOffset();
    scheduleStickyOffsetSync();
    centerActiveNavLink();
  });

  function safeStorageGet(key) {
    try {
      const storage =
        (typeof window !== "undefined" && window.localStorage) ||
        (typeof localStorage !== "undefined" ? localStorage : null);
      return storage ? storage.getItem(key) : null;
    } catch (_) {
      return null;
    }
  }

  function safeStorageSet(key, value) {
    try {
      const storage =
        (typeof window !== "undefined" && window.localStorage) ||
        (typeof localStorage !== "undefined" ? localStorage : null);
      if (storage) storage.setItem(key, value);
    } catch (_) {
      // Restricted browser storage context: fall back to in-memory state
    }
  }

  return {
    esc,
    safeColor,
    safeStorageGet,
    safeStorageSet,
    fmtSigned,
    fmtValClass,
    fmtP,
    showToast,
    announceLive,
    copyText,
    loadJSON,
    renderLoadState,
    withDataLoader,
    initSegmentedControl,
    syncScrollableRegions,
    syncStickyScrollOffset,
    centerActiveNavLink,
  };
})();
