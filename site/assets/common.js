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

  function defaultCopyMsg() {
    return window.SPOF_I18N && typeof window.SPOF_I18N.t === "function"
      ? window.SPOF_I18N.t("copy.copied", "Copied to clipboard")
      : "Copied to clipboard";
  }

  async function copyText(text, label) {
    const msg = label || defaultCopyMsg();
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
          const cleanId = targetId.trim().replace(/^#/, "");
          const el = cleanId ? document.getElementById(cleanId) : null;
          txt = el ? el.textContent.trim() : "";
        } else if (copySpec) {
          const el = copySpec.startsWith("#") ? document.querySelector(copySpec) : null;
          txt = el ? el.textContent.trim() : copySpec;
        }
        if (txt) {
          copyText(txt, btn.getAttribute("data-copy-msg") || defaultCopyMsg());
        }
      });
    });
  }

  async function loadJSON(path) {
    const res = await fetch(path);
    if (!res.ok) throw new Error(`Failed to fetch ${path}: HTTP ${res.status}`);
    return res.json();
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

  return { esc, safeColor, fmtSigned, fmtValClass, fmtP, showToast, copyText, loadJSON, initSegmentedControl };
})();
