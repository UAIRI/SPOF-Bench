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

  const liveRaf = { polite: null, assertive: null };

  function ensureLiveRegions() {
    if (!document.body) return null;
    let polite = document.getElementById("spof-live-polite");
    if (!polite) {
      polite = document.createElement("div");
      polite.id = "spof-live-polite";
      polite.className = "sr-only";
      polite.setAttribute("role", "status");
      polite.setAttribute("aria-live", "polite");
      polite.setAttribute("aria-atomic", "true");
      document.body.appendChild(polite);
    }
    let assertive = document.getElementById("spof-live-assertive");
    if (!assertive) {
      assertive = document.createElement("div");
      assertive.id = "spof-live-assertive";
      assertive.className = "sr-only";
      assertive.setAttribute("role", "alert");
      assertive.setAttribute("aria-live", "assertive");
      assertive.setAttribute("aria-atomic", "true");
      document.body.appendChild(assertive);
    }
    return { polite, assertive };
  }

  function announce(message, options = {}) {
    const text = String(message ?? "").trim();
    if (!text) return;
    const regions = ensureLiveRegions();
    if (!regions) return;
    const politeness =
      options && (options.politeness === "assertive" || options.assertive === true)
        ? "assertive"
        : "polite";
    const target = regions[politeness];
    const schedule = typeof requestAnimationFrame === "function" ? requestAnimationFrame : (fn) => setTimeout(fn, 0);
    const cancel = typeof cancelAnimationFrame === "function" ? cancelAnimationFrame : clearTimeout;
    if (liveRaf[politeness] !== null) {
      cancel(liveRaf[politeness]);
      liveRaf[politeness] = null;
    }
    target.textContent = "";
    liveRaf[politeness] = schedule(() => {
      liveRaf[politeness] = null;
      target.textContent = text;
    });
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
    el.setAttribute("aria-hidden", "true");
    el.textContent = msg;
    el.classList.add("show");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => el.classList.remove("show"), 2200);
    announce(msg);
  }

  function defaultCopyLabel() {
    return window.SPOF_I18N && window.SPOF_I18N.getLang() === "zh"
      ? "已复制到剪贴板"
      : "Copied to clipboard";
  }

  async function copyText(text, label) {
    const msg = label || defaultCopyLabel();
    try {
      await navigator.clipboard.writeText(text);
      showToast(msg);
    } catch {
      const ta = document.createElement("textarea");
      ta.value = text;
      document.body.appendChild(ta);
      ta.select();
      document.execCommand("copy");
      document.body.removeChild(ta);
      showToast(msg);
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
          const el = targetId.startsWith("#")
            ? document.querySelector(targetId)
            : document.getElementById(targetId);
          txt = el ? el.textContent.trim() : "";
        } else if (copySpec) {
          const el = copySpec.startsWith("#") ? document.querySelector(copySpec) : null;
          txt = el ? el.textContent.trim() : copySpec;
        }
        if (txt) {
          copyText(txt, btn.getAttribute("data-copy-msg") || undefined);
        }
      });
    });
  }

  async function loadJSON(path) {
    const res = await fetch(path);
    if (!res.ok) throw new Error(`Failed to fetch ${path}: HTTP ${res.status}`);
    return res.json();
  }

  document.addEventListener("DOMContentLoaded", () => {
    ensureLiveRegions();
    bindCopyButtons();
  });

  return { esc, safeColor, fmtSigned, fmtValClass, fmtP, announce, showToast, copyText, loadJSON };
})();
