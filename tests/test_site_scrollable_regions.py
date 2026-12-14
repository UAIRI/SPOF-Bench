"""Regression tests for shared overflow focus controller and focus-visible styles."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SITE_DIR = REPO_ROOT / "site"
COMMON_JS = SITE_DIR / "assets" / "common.js"
STYLES_CSS = SITE_DIR / "assets" / "styles.css"
REPLAYS_JS = SITE_DIR / "assets" / "replays.js"
PLAY_JS = SITE_DIR / "assets" / "play.js"
LEADERBOARD_JS = SITE_DIR / "assets" / "leaderboard.js"
METHODOLOGY_JS = SITE_DIR / "assets" / "methodology.js"
SUBMIT_JS = SITE_DIR / "assets" / "submit.js"


def test_styles_define_inset_focus_visible_for_scrollable_regions() -> None:
    """Shared focus-visible rules must cover .table-scroll, .cot-box, and pre.code-block with inset outline."""
    css = STYLES_CSS.read_text(encoding="utf-8")
    match = re.search(
        r"\.table-scroll:focus-visible,\s*\.cot-box:focus-visible,\s*pre\.code-block:focus-visible\s*\{([^}]*)\}",
        css,
        re.MULTILINE,
    )
    assert match, (
        "Missing shared :focus-visible rule for scrollable regions in styles.css"
    )
    body = match.group(1)
    assert "outline: 2px solid var(--color-kumo-focus)" in body
    assert "outline-offset: -2px" in body
    assert "outline: none" not in body


def test_dynamic_renderers_invoke_sync_scrollable_regions_and_cot_baseline() -> None:
    """Dynamic renderers must call syncScrollableRegions and replays.js must keep baseline tabindex on .cot-box."""
    replays_js = REPLAYS_JS.read_text(encoding="utf-8")
    assert replays_js.count('<div class="cot-box" tabindex="0"') == 2
    assert "syncScrollableRegions(host)" in replays_js

    play_js = PLAY_JS.read_text(encoding="utf-8")
    assert "syncScrollableRegions(res)" in play_js

    for js_path in (LEADERBOARD_JS, METHODOLOGY_JS, SUBMIT_JS):
        text = js_path.read_text(encoding="utf-8")
        assert "syncScrollableRegions(" in text, (
            f"{js_path.name} should call syncScrollableRegions"
        )


@pytest.mark.skipif(
    shutil.which("node") is None, reason="Node.js runtime not available"
)
def test_common_js_sync_scrollable_regions_runtime_behavior() -> None:
    """Verify overflow detection, dynamic tabindex/role/aria-label, details toggle, langchange, and ResizeObserver."""
    driver = r"""
const fs = require("fs");
const vm = require("vm");

const commonSource = fs.readFileSync(process.argv[1], "utf8");

function makeEl(tag, opts = {}) {
  const attrs = { ...(opts.attrs || {}) };
  const classes = new Set(opts.classes || []);
  const el = {
    tagName: tag.toUpperCase(),
    dataset: {},
    scrollWidth: opts.scrollWidth ?? 100,
    clientWidth: opts.clientWidth ?? 100,
    scrollHeight: opts.scrollHeight ?? 100,
    clientHeight: opts.clientHeight ?? 100,
    textContent: opts.textContent || "",
    parentElement: opts.parentElement || null,
    previousElementSibling: opts.previousElementSibling || null,
    children: opts.children || [],
    classList: {
      contains(c) { return classes.has(c); },
      add(c) { classes.add(c); },
      remove(c) { classes.delete(c); },
    },
    getAttribute(name) {
      return Object.prototype.hasOwnProperty.call(attrs, name) ? attrs[name] : null;
    },
    setAttribute(name, val) {
      attrs[name] = String(val);
    },
    removeAttribute(name) {
      delete attrs[name];
    },
    matches(sel) {
      return (
        (sel.includes(".table-scroll") && classes.has("table-scroll")) ||
        (sel.includes(".cot-box") && classes.has("cot-box")) ||
        (sel.includes("pre.code-block") && this.tagName === "PRE" && classes.has("code-block"))
      );
    },
    closest(sel) {
      if (opts.closestMap && opts.closestMap[sel]) return opts.closestMap[sel];
      return null;
    },
    querySelector(sel) {
      if (opts.queryMap && opts.queryMap[sel]) return opts.queryMap[sel];
      return null;
    },
    querySelectorAll(sel) {
      if (opts.queryAllMap && opts.queryAllMap[sel]) return opts.queryAllMap[sel];
      return [];
    },
    _attrs: attrs,
  };
  return el;
}

const headingEl = makeEl("h2", { classes: ["section-title"], textContent: "Comparison Table" });
const sectionHead = makeEl("div", {
  classes: ["section-head"],
  queryMap: {
    ".section-title, h2, h3, h4, .pane-sec-head span, .pane-sec-head": headingEl,
  },
});
const tableWrap = makeEl("div", { classes: ["table-wrap"], previousElementSibling: sectionHead });

const overflowTable = makeEl("div", {
  classes: ["table-scroll"],
  scrollWidth: 640,
  clientWidth: 360,
  parentElement: tableWrap,
});
const nonOverflowCode = makeEl("pre", {
  classes: ["code-block"],
  scrollWidth: 320,
  clientWidth: 320,
  attrs: { tabindex: "0" },
});
const cotOverflow = makeEl("div", {
  classes: ["cot-box"],
  scrollHeight: 420,
  clientHeight: 230,
  attrs: {
    tabindex: "0",
    "data-scroll-label": "Model A — Verbatim Reasoning Excerpt",
    "data-scroll-label-zh": "Model A — 原始推理摘录",
  },
});
const drawerCode = makeEl("pre", {
  classes: ["code-block"],
  scrollWidth: 0,
  clientWidth: 0,
  attrs: { "data-scroll-label": "BibTeX" },
});
const detailsEl = makeEl("details", {
  queryAllMap: {
    ".table-scroll, .cot-box, pre.code-block": [drawerCode],
  },
});

const allScrollables = [overflowTable, nonOverflowCode, cotOverflow];
const docListeners = {};
const winListeners = {};
const observed = [];
let resizeCb = null;
let currentLang = "en";

class MockResizeObserver {
  constructor(cb) {
    resizeCb = cb;
  }
  observe(target) {
    observed.push(target);
  }
}

const documentMock = {
  documentElement: { lang: "en" },
  body: {},
  querySelectorAll(sel) {
    if (sel.includes(".table-scroll")) return allScrollables;
    return [];
  },
  addEventListener(evt, fn) {
    docListeners[evt] = docListeners[evt] || [];
    docListeners[evt].push(fn);
  },
};

const windowMock = {
  SPOF_I18N: {
    getLang: () => currentLang,
    t: (k, fb) => fb,
  },
  addEventListener(evt, fn) {
    winListeners[evt] = winListeners[evt] || [];
    winListeners[evt].push(fn);
  },
};

const sandbox = {
  window: windowMock,
  document: documentMock,
  ResizeObserver: MockResizeObserver,
  requestAnimationFrame: (fn) => fn(),
  setTimeout: (fn) => { fn(); return 1; },
  clearTimeout: () => {},
  WeakSet,
};
sandbox.globalThis = sandbox;

vm.runInNewContext(commonSource, sandbox);
for (const fn of docListeners.DOMContentLoaded || []) fn();

const initial = {
  table: { ...overflowTable._attrs },
  code: { ...nonOverflowCode._attrs },
  cot: { ...cotOverflow._attrs },
  observedCount: observed.length,
};

// Simulate desktop resize where table no longer overflows, and code block starts overflowing
overflowTable.scrollWidth = 360;
nonOverflowCode.scrollWidth = 520;
resizeCb([]);

const afterResize = {
  table: { ...overflowTable._attrs },
  code: { ...nonOverflowCode._attrs },
};

// Simulate opening <details> drawer
drawerCode.scrollWidth = 500;
drawerCode.clientWidth = 320;
for (const fn of docListeners.toggle || []) fn({ target: detailsEl });
const afterToggle = { ...drawerCode._attrs };

// Simulate language switch to Chinese
currentLang = "zh";
headingEl.textContent = "基准对比表";
overflowTable.scrollWidth = 640;
for (const fn of winListeners["spof:langchange"] || []) fn();
const afterLangZh = {
  table: { ...overflowTable._attrs },
  cot: { ...cotOverflow._attrs },
};

process.stdout.write(JSON.stringify({
  initial,
  afterResize,
  afterToggle,
  afterLangZh,
}));
"""
    proc = subprocess.run(
        ["node", "-e", driver, str(COMMON_JS)],
        check=True,
        capture_output=True,
        text=True,
    )
    out = json.loads(proc.stdout)

    assert out["initial"]["table"]["tabindex"] == "0"
    assert out["initial"]["table"]["role"] == "region"
    assert out["initial"]["table"]["aria-label"] == "Comparison Table"

    assert "tabindex" not in out["initial"]["code"]
    assert "role" not in out["initial"]["code"]

    assert out["initial"]["cot"]["tabindex"] == "0"
    assert out["initial"]["cot"]["role"] == "region"
    assert out["initial"]["cot"]["aria-label"] == "Model A — Verbatim Reasoning Excerpt"
    assert out["initial"]["observedCount"] >= 4  # documentElement + 3 scrollables

    # After resize: table stopped overflowing, code started overflowing
    assert "tabindex" not in out["afterResize"]["table"]
    assert "role" not in out["afterResize"]["table"]
    assert "aria-label" not in out["afterResize"]["table"]

    assert out["afterResize"]["code"]["tabindex"] == "0"
    assert out["afterResize"]["code"]["role"] == "region"
    assert out["afterResize"]["code"]["aria-label"] == "Scrollable code block"

    # After <details> toggle: drawer code block becomes focusable
    assert out["afterToggle"]["tabindex"] == "0"
    assert out["afterToggle"]["role"] == "region"
    assert out["afterToggle"]["aria-label"] == "BibTeX"

    # After language switch to ZH: labels update cleanly
    assert out["afterLangZh"]["table"]["aria-label"] == "基准对比表"
    assert out["afterLangZh"]["cot"]["aria-label"] == "Model A — 原始推理摘录"
