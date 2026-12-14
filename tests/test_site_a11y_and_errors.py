"""Regression tests for shared error recovery, keyboard a11y, play.html persistence, and methodology deep links."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SITE_DIR = REPO_ROOT / "site"
ASSETS_DIR = SITE_DIR / "assets"
DATA_DIR = SITE_DIR / "data"

PAGE_SCRIPTS = [
    "leaderboard.js",
    "replays.js",
    "play.js",
    "methodology.js",
    "submit.js",
]


def test_all_five_page_scripts_use_shared_load_state_helper() -> None:
    """All five page scripts must use window.SPOF.withDataLoader instead of bare init().catch."""
    common_js = (ASSETS_DIR / "common.js").read_text(encoding="utf-8")
    assert "function withDataLoader(" in common_js
    assert "function runWithLoadState(" in common_js
    assert "withDataLoader," in common_js
    assert "runWithLoadState," in common_js

    for script_name in PAGE_SCRIPTS:
        src = (ASSETS_DIR / script_name).read_text(encoding="utf-8")
        assert "init().catch(" not in src, f"{script_name} still has bare init().catch()"
        assert "withDataLoader(" in src, f"{script_name} must wire init through withDataLoader()"


def test_styles_css_defines_focus_visible_and_load_banner_rules() -> None:
    """styles.css must define :focus-visible rings using --color-kumo-focus for rows, chart nodes, and play controls."""
    css = (ASSETS_DIR / "styles.css").read_text(encoding="utf-8")
    assert ".lb-row:focus-visible" in css
    assert ".pareto-node:focus-visible" in css
    assert ".doc-btn:focus-visible" in css
    assert ".dec-btn:focus-visible" in css
    assert "var(--color-kumo-focus)" in css
    assert ".spof-load-error" in css
    assert ".spof-load-loading" in css


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js runtime not available")
def test_common_run_with_load_state_retry_and_cleanup() -> None:
    """runWithLoadState shows loading, renders role=alert + Retry on error, clears prior banners, and recovers."""
    driver = r"""
const fs = require("fs");
const vm = require("vm");

const commonSource = fs.readFileSync(process.argv[1], "utf8");

function makeElement(tag) {
  const attrs = {};
  const listeners = {};
  const children = [];
  let _innerHTML = "";
  let _textContent = "";
  let retryBtn = null;

  const el = {
    tagName: tag.toUpperCase(),
    className: "",
    parentNode: null,
    children,
    get firstChild() { return children[0] || null; },
    get innerHTML() { return _innerHTML; },
    set innerHTML(val) {
      _innerHTML = String(val);
      retryBtn = null;
      if (_innerHTML.includes("spof-retry-btn")) {
        retryBtn = makeElement("button");
        retryBtn.className = "btn btn-sm spof-retry-btn";
      }
    },
    get textContent() { return _textContent; },
    set textContent(val) { _textContent = String(val); },
    setAttribute(k, v) { attrs[k] = String(v); },
    getAttribute(k) { return Object.prototype.hasOwnProperty.call(attrs, k) ? attrs[k] : null; },
    addEventListener(evt, fn) {
      listeners[evt] = listeners[evt] || [];
      listeners[evt].push(fn);
    },
    dispatch(evt, eventObj = {}) {
      for (const fn of listeners[evt] || []) fn(eventObj);
    },
    prepend(child) {
      child.parentNode = el;
      children.unshift(child);
    },
    appendChild(child) {
      child.parentNode = el;
      children.push(child);
    },
    removeChild(child) {
      const idx = children.indexOf(child);
      if (idx >= 0) children.splice(idx, 1);
      child.parentNode = null;
    },
    remove() {
      if (el.parentNode) el.parentNode.removeChild(el);
    },
    querySelector(sel) {
      if (sel === ".spof-retry-btn") return retryBtn;
      return null;
    },
    querySelectorAll(sel) {
      if (sel === "[data-spof-load-status]") {
        return children.filter((c) => c.getAttribute("data-spof-load-status") !== null);
      }
      return [];
    },
  };
  return el;
}

const host = makeElement("div");
const windowListeners = {};
let lang = "en";

const sandbox = {
  window: {
    SPOF_I18N: { getLang: () => lang },
    addEventListener(evt, fn) {
      windowListeners[evt] = windowListeners[evt] || [];
      windowListeners[evt].push(fn);
    },
    removeEventListener(evt, fn) {
      windowListeners[evt] = (windowListeners[evt] || []).filter((f) => f !== fn);
    },
  },
  document: {
    body: makeElement("body"),
    createElement: makeElement,
    querySelector(sel) {
      if (sel === "#host") return host;
      return null;
    },
    querySelectorAll: () => [],
    addEventListener: () => {},
  },
  console: { error: () => {} },
  setTimeout,
  clearTimeout,
};
sandbox.globalThis = sandbox;
vm.runInNewContext(commonSource, sandbox);

(async () => {
  let attempts = 0;
  const statesObserved = [];

  await sandbox.window.SPOF.runWithLoadState({
    container: "#host",
    load: async () => {
      attempts++;
      const loadingBanner = host.children.find((c) => c.getAttribute("data-spof-load-status") === "loading");
      statesObserved.push({
        attempt: attempts,
        hasLoadingRole: loadingBanner ? loadingBanner.getAttribute("role") : null,
        bannerCountDuringLoad: host.children.length,
      });
      if (attempts === 1) {
        throw new Error("HTTP 503");
      }
      return "ok";
    },
    errorTitle: "Load failed",
    errorTitleZh: "加载失败",
    errorBody: "Try again",
    errorBodyZh: "请重试",
  });

  const errorBanner = host.children.find((c) => c.getAttribute("data-spof-load-status") === "error");
  const errorInfoEn = {
    role: errorBanner ? errorBanner.getAttribute("role") : null,
    hasRetry: Boolean(errorBanner && errorBanner.querySelector(".spof-retry-btn")),
    hasDetail: Boolean(errorBanner && errorBanner.innerHTML.includes("HTTP 503")),
    hasTitle: Boolean(errorBanner && errorBanner.innerHTML.includes("Load failed")),
    bannerCount: host.children.length,
  };

  // Switch language to Chinese while error banner is mounted
  lang = "zh";
  for (const fn of windowListeners["spof:langchange"] || []) fn();
  const errorBannerZh = host.children.find((c) => c.getAttribute("data-spof-load-status") === "error");
  const zhUpdated = Boolean(errorBannerZh && errorBannerZh.innerHTML.includes("加载失败"));

  // Click Retry — should clear error banner, show loading, succeed, and clear all banners
  const retryBtn = errorBannerZh.querySelector(".spof-retry-btn");
  retryBtn.dispatch("click");
  await new Promise((r) => setTimeout(r, 10));

  process.stdout.write(JSON.stringify({
    attempts,
    statesObserved,
    errorInfoEn,
    zhUpdated,
    bannersAfterRecovery: host.children.length,
    langListenersAfterRecovery: (windowListeners["spof:langchange"] || []).length,
  }));
})();
"""
    proc = subprocess.run(
        ["node", "-e", driver, str(ASSETS_DIR / "common.js")],
        check=True,
        capture_output=True,
        text=True,
    )
    out = json.loads(proc.stdout)
    assert out["attempts"] == 2
    assert out["statesObserved"][0]["hasLoadingRole"] == "status"
    assert out["statesObserved"][0]["bannerCountDuringLoad"] == 1
    assert out["statesObserved"][1]["bannerCountDuringLoad"] == 1
    assert out["errorInfoEn"] == {
        "role": "alert",
        "hasRetry": True,
        "hasDetail": True,
        "hasTitle": True,
        "bannerCount": 1,
    }
    assert out["zhUpdated"] is True
    assert out["bannersAfterRecovery"] == 0
    assert out["langListenersAfterRecovery"] == 0


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js runtime not available")
def test_leaderboard_keyboard_rows_and_pareto_nodes() -> None:
    """Leaderboard rows and scatter nodes must support tabindex, ARIA state, Enter/Space without scroll, and focus restore."""
    driver = r"""
const fs = require("fs");
const vm = require("vm");

const commonSource = fs.readFileSync(process.argv[1], "utf8");
const lbSource = fs.readFileSync(process.argv[2], "utf8");
const benchData = JSON.parse(fs.readFileSync(process.argv[3], "utf8"));

function parseNodes(html, regex) {
  const items = [];
  let m;
  while ((m = regex.exec(html)) !== null) {
    const rawAttrs = m[1];
    const attrs = {};
    const attrRe = /([a-zA-Z0-9_-]+)="([^"]*)"/g;
    let a;
    while ((a = attrRe.exec(rawAttrs)) !== null) attrs[a[1]] = a[2];
    const listeners = {};
    const node = {
      attrs,
      focused: false,
      focusOpts: null,
      getAttribute(k) { return Object.prototype.hasOwnProperty.call(attrs, k) ? attrs[k] : null; },
      addEventListener(evt, fn) { (listeners[evt] = listeners[evt] || []).push(fn); },
      dispatch(evt, e = {}) { for (const fn of listeners[evt] || []) fn(e); },
      focus(opts) { node.focused = true; node.focusOpts = opts || null; },
      scrollIntoView() {},
      getBoundingClientRect() { return { left: 100, top: 80, width: 16, height: 16 }; },
    };
    items.push(node);
  }
  return items;
}

const ttClasses = new Set();
const tooltipEl = {
  innerHTML: "",
  style: {},
  classList: {
    add(c) { ttClasses.add(c); },
    remove(c) { ttClasses.delete(c); },
    contains(c) { return ttClasses.has(c); },
  },
};

let paretoNodes = [];
const paretoHost = {
  _html: "",
  get innerHTML() { return this._html; },
  set innerHTML(v) {
    this._html = String(v);
    paretoNodes = parseNodes(this._html, /<(?:circle|polygon)\s+([^>]*class="pareto-node"[^>]*)\/>/g);
  },
  querySelectorAll(sel) {
    if (sel === ".pareto-node") return paretoNodes;
    if (sel === "[data-spof-load-status]") return [];
    return [];
  },
  querySelector(sel) {
    const m = sel.match(/\.pareto-node\[data-key="([^"]+)"\]/);
    if (m) return paretoNodes.find((n) => n.getAttribute("data-key") === m[1]) || null;
    return null;
  },
  getBoundingClientRect() { return { left: 0, top: 0, width: 920, height: 420 }; },
};

let tableRows = [];
const tbodyEl = {
  _html: "",
  get innerHTML() { return this._html; },
  set innerHTML(v) {
    this._html = String(v);
    tableRows = parseNodes(this._html, /<tr\s+([^>]*data-model-row="[^"]+"[^>]*)>/g);
  },
  querySelectorAll(sel) {
    if (sel === "tr[data-model-row]") return tableRows;
    return [];
  },
  querySelector(sel) {
    const m = sel.match(/tr\[data-model-row="([^"]+)"\]/);
    if (m) return tableRows.find((r) => r.getAttribute("data-model-row") === m[1]) || null;
    return null;
  },
};

const theadEl = {
  innerHTML: "",
  querySelectorAll: () => [],
  querySelector: () => null,
};

const containerEl = {
  children: [],
  prepend(el) { this.children.unshift(el); },
  appendChild(el) { this.children.push(el); },
  removeChild(el) { this.children = this.children.filter((c) => c !== el); },
  querySelectorAll: () => [],
};

let domReadyCbs = [];
const docMock = {
  activeElement: null,
  body: containerEl,
  createElement() {
    return {
      className: "",
      textContent: "",
      innerHTML: "",
      setAttribute() {},
      getAttribute() { return null; },
      querySelector: () => null,
      remove() {},
    };
  },
  getElementById(id) {
    if (id === "pareto-chart-container") return paretoHost;
    if (id === "pareto-tooltip") return tooltipEl;
    if (id === "lb-thead") return theadEl;
    if (id === "lb-tbody") return tbodyEl;
    return null;
  },
  querySelector(sel) {
    if (sel === "#leaderboard .container") return containerEl;
    const m = sel.match(/tr\[data-model-row="([^"]+)"\]/);
    if (m) return tableRows.find((r) => r.getAttribute("data-model-row") === m[1]) || null;
    return null;
  },
  querySelectorAll: () => [],
  addEventListener(evt, fn) {
    if (evt === "DOMContentLoaded") domReadyCbs.push(fn);
  },
};

const sandbox = {
  window: {
    SPOF_I18N: { getLang: () => "en" },
    addEventListener: () => {},
    removeEventListener: () => {},
  },
  document: docMock,
  fetch: async () => ({ ok: true, json: async () => benchData }),
  console: { error: () => {} },
  setTimeout,
  clearTimeout,
};
sandbox.globalThis = sandbox;

vm.runInNewContext(commonSource, sandbox);
vm.runInNewContext(lbSource, sandbox);

(async () => {
  for (const cb of domReadyCbs) cb();
  await new Promise((r) => setTimeout(r, 20));

  const firstRow = tableRows[0];
  const rowKey = firstRow.getAttribute("data-model-row");
  const initialRowAttrs = {
    tabindex: firstRow.getAttribute("tabindex"),
    ariaExpanded: firstRow.getAttribute("aria-expanded"),
  };

  let rowSpacePrevented = false;
  firstRow.dispatch("keydown", { key: " ", preventDefault() { rowSpacePrevented = true; } });
  const rowAfterExpand = tableRows.find((r) => r.getAttribute("data-model-row") === rowKey);
  const expandedState = {
    ariaExpanded: rowAfterExpand.getAttribute("aria-expanded"),
    focused: rowAfterExpand.focused,
    preventScroll: Boolean(rowAfterExpand.focusOpts && rowAfterExpand.focusOpts.preventScroll),
    hasDnaRow: tbodyEl.innerHTML.includes('class="dna-row"'),
  };

  // Collapse via Enter
  let rowEnterPrevented = false;
  rowAfterExpand.dispatch("keydown", { key: "Enter", preventDefault() { rowEnterPrevented = true; } });
  const rowAfterCollapse = tableRows.find((r) => r.getAttribute("data-model-row") === rowKey);
  const collapsedState = {
    ariaExpanded: rowAfterCollapse.getAttribute("aria-expanded"),
    focused: rowAfterCollapse.focused,
    hasDnaRow: tbodyEl.innerHTML.includes('class="dna-row"'),
  };

  // Test Pareto node keyboard focus, blur, and Space toggle
  const firstNode = paretoNodes[0];
  const nodeKey = firstNode.getAttribute("data-key");
  const nodeAttrs = {
    tabindex: firstNode.getAttribute("tabindex"),
    role: firstNode.getAttribute("role"),
    hasAriaLabel: Boolean(firstNode.getAttribute("aria-label")),
    ariaExpanded: firstNode.getAttribute("aria-expanded"),
  };
  firstNode.dispatch("focus");
  const tooltipVisibleOnFocus = tooltipEl.classList.contains("visible");
  firstNode.dispatch("blur");
  const tooltipVisibleOnBlur = tooltipEl.classList.contains("visible");

  let nodeSpacePrevented = false;
  firstNode.dispatch("keydown", { key: " ", preventDefault() { nodeSpacePrevented = true; } });
  const nodeAfterToggle = paretoNodes.find((n) => n.getAttribute("data-key") === nodeKey);

  process.stdout.write(JSON.stringify({
    initialRowAttrs,
    rowSpacePrevented,
    expandedState,
    rowEnterPrevented,
    collapsedState,
    nodeAttrs,
    tooltipVisibleOnFocus,
    tooltipVisibleOnBlur,
    nodeSpacePrevented,
    nodeExpandedAfterToggle: nodeAfterToggle.getAttribute("aria-expanded"),
    nodeFocusedAfterToggle: nodeAfterToggle.focused,
    tableHasDnaAfterNodeToggle: tbodyEl.innerHTML.includes('class="dna-row"'),
  }));
})();
"""
    proc = subprocess.run(
        [
            "node",
            "-e",
            driver,
            str(ASSETS_DIR / "common.js"),
            str(ASSETS_DIR / "leaderboard.js"),
            str(DATA_DIR / "benchmark_data.json"),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    out = json.loads(proc.stdout)
    assert out["initialRowAttrs"] == {"tabindex": "0", "ariaExpanded": "false"}
    assert out["rowSpacePrevented"] is True
    assert out["expandedState"] == {
        "ariaExpanded": "true",
        "focused": True,
        "preventScroll": True,
        "hasDnaRow": True,
    }
    assert out["rowEnterPrevented"] is True
    assert out["collapsedState"] == {
        "ariaExpanded": "false",
        "focused": True,
        "hasDnaRow": False,
    }
    assert out["nodeAttrs"] == {
        "tabindex": "0",
        "role": "button",
        "hasAriaLabel": True,
        "ariaExpanded": "false",
    }
    assert out["tooltipVisibleOnFocus"] is True
    assert out["tooltipVisibleOnBlur"] is False
    assert out["nodeSpacePrevented"] is True
    assert out["nodeExpandedAfterToggle"] == "true"
    assert out["nodeFocusedAfterToggle"] is True
    assert out["tableHasDnaAfterNodeToggle"] is True


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js runtime not available")
def test_play_js_persistence_undo_reset_and_focus_retention() -> None:
    """play.js must persist/validate sessionStorage, survive storage errors, support Step 2 Undo/Reset, and preserve focus."""
    driver = r"""
const fs = require("fs");
const vm = require("vm");

const commonSource = fs.readFileSync(process.argv[1], "utf8");
const playSource = fs.readFileSync(process.argv[2], "utf8");
const playData = JSON.parse(fs.readFileSync(process.argv[3], "utf8"));

function runPlayHarness({ initialStorage = {}, throwStorage = false } = {}) {
  const store = { ...initialStorage };
  const sessionStorageMock = {
    getItem(k) {
      if (throwStorage) throw new Error("SecurityError");
      return Object.prototype.hasOwnProperty.call(store, k) ? store[k] : null;
    },
    setItem(k, v) {
      if (throwStorage) throw new Error("QuotaExceededError");
      store[k] = String(v);
    },
    removeItem(k) {
      if (throwStorage) throw new Error("SecurityError");
      delete store[k];
    },
  };

  let stageButtons = [];
  let docActive = null;

  function parseButtons(html) {
    const out = [];
    const re = /<button\s+([^>]*)>([\s\S]*?)<\/button>/g;
    let m;
    while ((m = re.exec(html)) !== null) {
      const rawAttrs = m[1];
      const attrs = {};
      const attrRe = /([a-zA-Z0-9_-]+)="([^"]*)"/g;
      let a;
      while ((a = attrRe.exec(rawAttrs)) !== null) attrs[a[1]] = a[2];
      const disabled = /\bdisabled\b/.test(rawAttrs);
      const listeners = {};
      const btn = {
        id: attrs.id || "",
        attrs,
        disabled,
        text: m[2],
        focused: false,
        focusOpts: null,
        getAttribute(k) { return Object.prototype.hasOwnProperty.call(attrs, k) ? attrs[k] : null; },
        addEventListener(evt, fn) { (listeners[evt] = listeners[evt] || []).push(fn); },
        click() {
          if (btn.disabled) return;
          docActive = btn;
          for (const fn of listeners.click || []) fn();
        },
        focus(opts) {
          btn.focused = true;
          btn.focusOpts = opts || null;
          docActive = btn;
        },
      };
      out.push(btn);
    }
    return out;
  }

  const stageEl = {
    _html: "",
    get innerHTML() { return this._html; },
    set innerHTML(v) {
      this._html = String(v);
      stageButtons = parseButtons(this._html);
    },
    contains(el) { return stageButtons.includes(el); },
    prepend() {},
    appendChild() {},
    removeChild() {},
    querySelectorAll(sel) {
      if (sel === ".doc-btn") return stageButtons.filter((b) => (b.attrs.class || "").includes("doc-btn"));
      if (sel === ".dec-btn") return stageButtons.filter((b) => (b.attrs.class || "").includes("dec-btn"));
      if (sel === "[data-spof-load-status]") return [];
      return [];
    },
    querySelector(sel) {
      if (sel.startsWith("#")) return stageButtons.find((b) => b.id === sel.slice(1)) || null;
      const docMatch = sel.match(/\.doc-btn\[data-doc="([^"]+)"\]/);
      if (docMatch) return stageButtons.find((b) => b.getAttribute("data-doc") === docMatch[1]) || null;
      const decMatch = sel.match(/\.dec-btn\[data-cid="([^"]+)"\]\[data-dec="([^"]+)"\]/);
      if (decMatch) {
        return stageButtons.find(
          (b) => b.getAttribute("data-cid") === decMatch[1] && b.getAttribute("data-dec") === decMatch[2]
        ) || null;
      }
      if (sel === ".doc-btn:not(:disabled)") {
        return stageButtons.find((b) => (b.attrs.class || "").includes("doc-btn") && !b.disabled) || null;
      }
      return null;
    },
  };

  const stepperEl = { innerHTML: "", classList: { toggle() {} }, querySelectorAll: () => [], scrollIntoView() {} };
  const resultEl = { innerHTML: "", classList: { toggle() {} } };
  const domReadyCbs = [];

  const docMock = {
    get activeElement() { return docActive; },
    body: { prepend() {}, appendChild() {}, removeChild() {}, querySelectorAll: () => [] },
    createElement() {
      return {
        className: "",
        textContent: "",
        innerHTML: "",
        setAttribute() {},
        getAttribute: () => null,
        querySelector: () => null,
        remove() {},
      };
    },
    getElementById(id) {
      if (id === "play-stage") return stageEl;
      if (id === "play-stepper") return stepperEl;
      if (id === "play-result") return resultEl;
      return stageButtons.find((b) => b.id === id) || null;
    },
    querySelector(sel) {
      if (sel === "#play-stage") return stageEl;
      return null;
    },
    querySelectorAll: () => [],
    addEventListener(evt, fn) {
      if (evt === "DOMContentLoaded") domReadyCbs.push(fn);
    },
  };

  const sandbox = {
    window: {
      SPOF_I18N: { getLang: () => "en" },
      sessionStorage: sessionStorageMock,
      addEventListener: () => {},
      removeEventListener: () => {},
      scrollTo: () => {},
    },
    document: docMock,
    fetch: async () => ({ ok: true, json: async () => playData }),
    console: { error: () => {} },
    setTimeout,
    clearTimeout,
  };
  sandbox.globalThis = sandbox;
  vm.runInNewContext(commonSource, sandbox);
  vm.runInNewContext(playSource, sandbox);

  return {
    async boot() {
      for (const cb of domReadyCbs) cb();
      await new Promise((r) => setTimeout(r, 20));
    },
    stageEl,
    store,
    getActive: () => docActive,
    getButton: (id) => stageButtons.find((b) => b.id === id) || null,
    getDocButton: (docId) => stageButtons.find((b) => b.getAttribute("data-doc") === docId) || null,
  };
}

(async () => {
  // 1. Normal flow: Step 1 -> Step 2 -> check Company A -> verify focus, saved pill, Undo, Reset
  const h1 = runPlayHarness();
  await h1.boot();
  h1.getButton("btn-to-step2").click();
  const undoDisabledInitially = h1.getButton("btn-undo-check").disabled;

  const firstDocId = playData.docs[0].doc_id;
  h1.getDocButton(firstDocId).click();
  const focusedAfterProbe = h1.getActive() ? h1.getActive().getAttribute("data-doc") : null;
  const focusPreventScroll = Boolean(h1.getActive() && h1.getActive().focusOpts && h1.getActive().focusOpts.preventScroll);
  const hasSavedPill = h1.stageEl.innerHTML.includes("Progress saved");
  const undoEnabledAfterProbe = !h1.getButton("btn-undo-check").disabled;
  const savedRaw = h1.store["spof_play_state_v1"];

  // Reload with saved storage + invalid entries mixed in to test validation
  const polluted = JSON.parse(savedRaw);
  polluted.probedIds.push("INVALID_DOC_ID");
  polluted.decisions = { INVALID_CID: "accept", [playData.candidates[0].contract_id]: "not_a_valid_action" };
  const h2 = runPlayHarness({ initialStorage: { spof_play_state_v1: JSON.stringify(polluted) } });
  await h2.boot();
  const restoredHasDoc = h2.getDocButton(firstDocId).getAttribute("aria-pressed") === "true";
  const restoredHasSavedPill = h2.stageEl.innerHTML.includes("Progress saved");

  // Undo last check
  h2.getButton("btn-undo-check").click();
  const undoDisabledAfterUndo = h2.getButton("btn-undo-check").disabled;
  const docUncheckedAfterUndo = h2.getDocButton(firstDocId).getAttribute("aria-pressed") === "false";

  // Reset from Step 2 clears storage and returns to Step 1
  h2.getButton("btn-reset-step2").click();
  const storageClearedAfterReset = !Object.prototype.hasOwnProperty.call(h2.store, "spof_play_state_v1");
  const backOnStep1 = Boolean(h2.getButton("btn-to-step2"));

  // Private mode where sessionStorage throws must still work without crashing
  const h3 = runPlayHarness({ throwStorage: true });
  await h3.boot();
  h3.getButton("btn-to-step2").click();
  h3.getDocButton(firstDocId).click();
  const privateModeWorked = h3.getDocButton(firstDocId).getAttribute("aria-pressed") === "true";

  process.stdout.write(JSON.stringify({
    undoDisabledInitially,
    focusedAfterProbe,
    firstDocId,
    focusPreventScroll,
    hasSavedPill,
    undoEnabledAfterProbe,
    restoredHasDoc,
    restoredHasSavedPill,
    undoDisabledAfterUndo,
    docUncheckedAfterUndo,
    storageClearedAfterReset,
    backOnStep1,
    privateModeWorked,
  }));
})();
"""
    proc = subprocess.run(
        [
            "node",
            "-e",
            driver,
            str(ASSETS_DIR / "common.js"),
            str(ASSETS_DIR / "play.js"),
            str(DATA_DIR / "play_challenge.json"),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    out = json.loads(proc.stdout)
    assert out["undoDisabledInitially"] is True
    assert out["focusedAfterProbe"] == out["firstDocId"]
    assert out["focusPreventScroll"] is True
    assert out["hasSavedPill"] is True
    assert out["undoEnabledAfterProbe"] is True
    assert out["restoredHasDoc"] is True
    assert out["restoredHasSavedPill"] is True
    assert out["undoDisabledAfterUndo"] is True
    assert out["docUncheckedAfterUndo"] is True
    assert out["storageClearedAfterReset"] is True
    assert out["backOnStep1"] is True
    assert out["privateModeWorked"] is True


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js runtime not available")
def test_methodology_opens_tech_details_for_pairwise_stats_hash() -> None:
    """Deep-linking to methodology.html#pairwise-stats must open details#tech-details."""
    driver = r"""
const fs = require("fs");
const vm = require("vm");

const commonSource = fs.readFileSync(process.argv[1], "utf8");
const methSource = fs.readFileSync(process.argv[2], "utf8");
const benchData = JSON.parse(fs.readFileSync(process.argv[3], "utf8"));

const detailsEl = { open: false };
let scrolled = false;
const pairwiseEl = { scrollIntoView() { scrolled = true; } };
const domReadyCbs = [];

const sandbox = {
  window: {
    SPOF_I18N: { getLang: () => "en" },
    addEventListener: () => {},
    removeEventListener: () => {},
  },
  location: { hash: "#pairwise-stats" },
  document: {
    body: { prepend() {}, appendChild() {}, removeChild() {}, querySelectorAll: () => [] },
    createElement() {
      return { className: "", textContent: "", innerHTML: "", setAttribute() {}, getAttribute: () => null, querySelector: () => null, remove() {} };
    },
    getElementById(id) {
      if (id === "gates-tbody") return { innerHTML: "" };
      if (id === "pairwise-tbody") return { innerHTML: "" };
      if (id === "tech-details") return detailsEl;
      if (id === "pairwise-stats") return pairwiseEl;
      return null;
    },
    querySelector: () => ({ prepend() {}, appendChild() {}, removeChild() {}, querySelectorAll: () => [] }),
    querySelectorAll: () => [],
    addEventListener(evt, fn) {
      if (evt === "DOMContentLoaded") domReadyCbs.push(fn);
    },
  },
  fetch: async () => ({ ok: true, json: async () => benchData }),
  console: { error: () => {} },
  setTimeout(fn) { fn(); return 1; },
  clearTimeout: () => {},
};
sandbox.globalThis = sandbox;
vm.runInNewContext(commonSource, sandbox);
vm.runInNewContext(methSource, sandbox);

(async () => {
  for (const cb of domReadyCbs) cb();
  await new Promise((r) => setImmediate(r));
  process.stdout.write(JSON.stringify({ open: detailsEl.open, scrolled }));
})();
"""
    proc = subprocess.run(
        [
            "node",
            "-e",
            driver,
            str(ASSETS_DIR / "common.js"),
            str(ASSETS_DIR / "methodology.js"),
            str(DATA_DIR / "benchmark_data.json"),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    out = json.loads(proc.stdout)
    assert out["open"] is True
    assert out["scrolled"] is True
