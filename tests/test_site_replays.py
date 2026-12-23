"""Regression tests for the SPOF-Bench case replay viewer (diff, search, portfolio, keyboard, history)."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SITE_DIR = REPO_ROOT / "site"
REPLAYS_HTML = SITE_DIR / "replays.html"
REPLAYS_JS = SITE_DIR / "assets" / "replays.js"
COMMON_JS = SITE_DIR / "assets" / "common.js"
I18N_JS = SITE_DIR / "assets" / "i18n.js"
STYLES_CSS = SITE_DIR / "assets" / "styles.css"
DATA_DIR = SITE_DIR / "data"


def test_replays_html_contains_required_controls() -> None:
    html = REPLAYS_HTML.read_text(encoding="utf-8")
    for elem_id in (
        "sel-left",
        "sel-right",
        "btn-swap-models",
        "period-pills",
        "replay-search",
        "search-status",
        "btn-search-prev",
        "btn-search-next",
        "btn-diffs-only",
        "btn-prev",
        "btn-play",
        "btn-next",
        "btn-share-moment",
        "btn-shortcuts-toggle",
        "dual-pane",
        "replay-kline-legend",
        "replay-kline-scroll",
        "replay-kline-fade",
        "replay-kline-readout",
    ):
        assert f'id="{elem_id}"' in html, (
            f"Missing expected control #{elem_id} in site/replays.html"
        )

    # Bug B guard: #replay-kline-readout must NOT have aria-live (avoids Auto-Step screen-reader spam)
    readout_tag = re.search(r'<div[^>]*id="replay-kline-readout"[^>]*>', html)
    assert readout_tag is not None
    assert "aria-live" not in readout_tag.group(0), (
        "#replay-kline-readout must not declare aria-live"
    )

    # Bug C guard: #replay-kline-scroll must be a keyboard-focusable labeled region
    scroll_tag = re.search(r'<div[^>]*id="replay-kline-scroll"[^>]*>', html)
    assert scroll_tag is not None
    assert 'tabindex="0"' in scroll_tag.group(0)
    assert 'role="region"' in scroll_tag.group(0)
    assert "aria-label=" in scroll_tag.group(0)

    # Polish guard: #btn-shortcuts-toggle uses neutral .btn-shortcuts-toggle, not amber .btn-diffs-toggle
    shortcuts_tag = re.search(r'<button[^>]*id="btn-shortcuts-toggle"[^>]*>', html)
    assert shortcuts_tag is not None
    assert "btn-shortcuts-toggle" in shortcuts_tag.group(0)
    assert "btn-diffs-toggle" not in shortcuts_tag.group(0)


def test_replays_styles_scope_touch_tooltip_hide_and_neutral_shortcuts_toggle() -> None:
    """Touch-device tooltip hiding must be scoped to #replay-kline-tooltip (not global .chart-tooltip)."""
    css = STYLES_CSS.read_text(encoding="utf-8")

    # Bug A guard: do NOT hide global .chart-tooltip on touch devices (breaks #pareto-tooltip on index.html)
    touch_blocks = re.findall(
        r"@media\s*\(hover:\s*none\)\s*,\s*\(pointer:\s*coarse\)\s*\{([^}]*(?:\{[^}]*\}[^}]*)*)\}",
        css,
        re.DOTALL,
    )
    assert touch_blocks, "Missing @media (hover: none), (pointer: coarse) block"
    touch_css = "\n".join(touch_blocks)
    assert "#replay-kline-tooltip" in touch_css
    assert ".chart-tooltip" not in touch_css, (
        "Touch media query must scope display:none to #replay-kline-tooltip, not global .chart-tooltip"
    )

    # Neutral shortcuts toggle styling
    sc_active = re.search(
        r'\.btn-shortcuts-toggle\[aria-pressed="true"\]\s*\{([^}]+)\}', css
    )
    assert sc_active is not None
    assert "#fcd34d" not in sc_active.group(1)
    assert "245, 158, 11" not in sc_active.group(1)

    # Scroll fade hidden class
    assert ".kline-scroll-fade.is-hidden" in css


def test_replays_i18n_keys_exist_in_en_and_zh() -> None:
    html = REPLAYS_HTML.read_text(encoding="utf-8")
    i18n_src = I18N_JS.read_text(encoding="utf-8")
    keys = set(
        re.findall(
            r'data-i18n(?:-(?:html|aria-label|placeholder|title))?="([^"]+)"', html
        )
    )
    assert keys, "Expected data-i18n attributes in site/replays.html"

    en_start = i18n_src.index("en: {")
    zh_start = i18n_src.index("zh: {")
    en_block = i18n_src[en_start:zh_start]
    zh_block = i18n_src[zh_start:]

    for key in sorted(keys):
        if key == "page.title.replays":
            continue
        assert f'"{key}":' in en_block, f"Missing EN i18n key: {key}"
        assert f'"{key}":' in zh_block, f"Missing ZH i18n key: {key}"


def test_replays_js_static_invariants_for_split_data_and_a11y() -> None:
    """Verify PR #35/#52 loader symbols, equity_curve portfolio reads, and Space a11y guard."""
    src = REPLAYS_JS.read_text(encoding="utf-8")

    # Preserve PR #35 and PR #52 loader/cache/safety architecture
    for symbol in (
        "withDataLoader",
        "bindControlsOnce",
        "CASE_INDEX",
        "CASE_CACHE",
        "IN_FLIGHT_CASES",
        "latestRequestedItemId",
        "ITEM_ID_RE",
        "data/replays_index.json",
    ):
        assert symbol in src, (
            f"Missing preserved PR #35/#52 symbol {symbol} in replays.js"
        )
    assert not re.search(r"\bREPLAYS\b", src), (
        "Stale legacy REPLAYS variable reference found in replays.js"
    )

    # Verify portfolio strip reads from equity_curve (with fallback), not bare per.cash/active_count/reputation
    assert "getEquityPoint" in src and "getPeriodMetric" in src
    for bad in (
        "Number(per.cash)",
        "Number(per.active_count)",
        "Number(per.reputation)",
        "Number(oppPer.cash)",
    ):
        assert bad not in src, f"Direct stripped-field read {bad} found in replays.js"

    # Verify Space shortcut skips interactive controls
    assert "isInteractiveControl" in src
    for token in ('"BUTTON"', '"A"', '"SUMMARY"', '"button"', '"tab"', '"switch"'):
        assert token in src, (
            f"Missing interactive control guard token {token} in replays.js"
        )

    # Verify deduplicated single i18n helper (no duplicate tI18n)
    assert "function t(" in src
    assert "tI18n" not in src


@pytest.mark.skipif(
    shutil.which("node") is None, reason="Node.js runtime not available"
)
def test_replays_js_diff_search_swap_keyboard_history_and_focus() -> None:
    """Exercise replays.js end-to-end in a lightweight DOM harness against split replay JSON files."""
    driver = r"""
const fs = require("fs");
const path = require("path");
const vm = require("vm");

const [commonPath, i18nPath, replaysPath, dataDir] = process.argv.slice(1);
const commonSrc = fs.readFileSync(commonPath, "utf8");
const i18nSrc = fs.readFileSync(i18nPath, "utf8");
const replaysSrc = fs.readFileSync(replaysPath, "utf8");

function createClassList(initial = "") {
  const set = new Set(String(initial).split(/\s+/).filter(Boolean));
  return {
    add(...cls) { cls.forEach((c) => c && set.add(c)); },
    remove(...cls) { cls.forEach((c) => set.delete(c)); },
    toggle(c, force) {
      if (force === undefined) {
        if (set.has(c)) { set.delete(c); return false; }
        set.add(c); return true;
      }
      if (force) set.add(c); else set.delete(c);
      return Boolean(force);
    },
    contains(c) { return set.has(c); },
    toString() { return Array.from(set).join(" "); },
  };
}

function makeEl(tag, id = "") {
  const attrs = {};
  const listeners = {};
  const children = [];
  let innerHtml = "";
  let textContent = "";
  const el = {
    tagName: tag.toUpperCase(),
    id,
    type: "",
    value: "",
    title: "",
    hidden: false,
    disabled: false,
    isContentEditable: false,
    dataset: {},
    style: {},
    children,
    options: [],
    classList: createClassList(),
    get className() { return this.classList.toString(); },
    set className(v) { this.classList = createClassList(v); },
    get innerHTML() { return innerHtml; },
    set innerHTML(v) {
      innerHtml = String(v);
      children.length = 0;
      if (this.tagName === "SELECT") {
        const matches = Array.from(innerHtml.matchAll(/<option value="([^"]*)">/g));
        this.options = matches.map((m) => ({ value: m[1] }));
      }
    },
    get textContent() { return textContent; },
    set textContent(v) { textContent = String(v); },
    setAttribute(k, v) { attrs[k] = String(v); },
    getAttribute(k) { return Object.prototype.hasOwnProperty.call(attrs, k) ? attrs[k] : null; },
    removeAttribute(k) { delete attrs[k]; },
    appendChild(child) { children.push(child); return child; },
    append(...nodes) { nodes.forEach((n) => children.push(n)); },
    addEventListener(evt, fn) {
      listeners[evt] = listeners[evt] || [];
      listeners[evt].push(fn);
    },
    dispatchEvent(evt) {
      for (const fn of listeners[evt.type] || []) fn(evt);
    },
    click() {
      for (const fn of listeners.click || []) fn({ target: this, preventDefault() {} });
    },
    focus() { documentMock.activeElement = this; },
    blur() { if (documentMock.activeElement === this) documentMock.activeElement = documentMock.body; },
    select() {},
    querySelector(sel) {
      return this.querySelectorAll(sel)[0] || null;
    },
    querySelectorAll(sel) {
      const cls = sel.startsWith(".") ? sel.slice(1) : null;
      const out = [];
      function walk(node) {
        for (const ch of node.children || []) {
          if (cls && ch.classList && ch.classList.contains(cls)) out.push(ch);
          walk(ch);
        }
      }
      walk(this);
      return out;
    },
  };
  return el;
}

const byId = {};
for (const [id, tag] of [
  ["case-selector", "div"],
  ["case-briefing", "div"],
  ["replay-kline-chart", "div"],
  ["replay-kline-tooltip", "div"],
  ["sel-left", "select"],
  ["sel-right", "select"],
  ["btn-swap-models", "button"],
  ["period-pills", "div"],
  ["replay-search", "input"],
  ["search-status", "span"],
  ["btn-search-prev", "button"],
  ["btn-search-next", "button"],
  ["btn-diffs-only", "button"],
  ["btn-prev", "button"],
  ["btn-play", "button"],
  ["btn-next", "button"],
  ["btn-share-moment", "button"],
  ["btn-shortcuts-toggle", "button"],
  ["dual-pane", "div"],
  ["kline-mode-tabs", "div"],
]) {
  byId[id] = makeEl(tag, id);
}

const docListeners = {};
const winListeners = {};
const documentMock = {
  documentElement: { lang: "en" },
  body: makeEl("body"),
  activeElement: null,
  createElement(tag) { return makeEl(tag); },
  getElementById(id) { return byId[id] || null; },
  querySelector(sel) {
    if (sel.startsWith("#")) return byId[sel.slice(1)] || null;
    return null;
  },
  querySelectorAll() { return []; },
  addEventListener(evt, fn) {
    docListeners[evt] = docListeners[evt] || [];
    docListeners[evt].push(fn);
  },
};
documentMock.activeElement = documentMock.body;

const historyStack = [{ state: null, url: "/replays.html" }];
let historyIdx = 0;
let pushCount = 0;
let replaceCount = 0;

const locationMock = {
  href: "https://spof-bench.uairi.org/replays.html",
  pathname: "/replays.html",
  search: "",
  hash: "",
};

function setLoc(urlStr) {
  const u = new URL(urlStr, "https://spof-bench.uairi.org");
  locationMock.href = u.href;
  locationMock.pathname = u.pathname;
  locationMock.search = u.search;
  locationMock.hash = u.hash;
}

const historyMock = {
  pushState(st, _title, urlStr) {
    pushCount++;
    historyStack.splice(historyIdx + 1);
    historyStack.push({ state: st, url: urlStr });
    historyIdx = historyStack.length - 1;
    setLoc(urlStr);
  },
  replaceState(st, _title, urlStr) {
    replaceCount++;
    historyStack[historyIdx] = { state: st, url: urlStr };
    setLoc(urlStr);
  },
  back() {
    if (historyIdx > 0) {
      historyIdx--;
      const entry = historyStack[historyIdx];
      setLoc(entry.url);
      for (const fn of winListeners.popstate || []) fn({ state: entry.state });
    }
  },
};

let activeTimer = null;
const sandbox = {
  window: null,
  document: documentMock,
  location: locationMock,
  history: historyMock,
  localStorage: {
    _m: {},
    getItem(k) { return this._m[k] || null; },
    setItem(k, v) { this._m[k] = String(v); },
  },
  URL,
  URLSearchParams,
  AbortController,
  CustomEvent: class CustomEvent { constructor(type, init) { this.type = type; this.detail = init?.detail; } },
  fetch: async (url) => {
    const rel = String(url).replace(/^data\//, "");
    const diskPath = path.join(dataDir, rel);
    if (!fs.existsSync(diskPath)) {
      return { ok: false, status: 404, json: async () => ({}) };
    }
    const payload = JSON.parse(fs.readFileSync(diskPath, "utf8"));
    return { ok: true, status: 200, json: async () => payload };
  },
  navigator: { clipboard: { writeText: async () => {} } },
  setTimeout,
  clearTimeout,
  setInterval(fn) { activeTimer = fn; return 42; },
  clearInterval() { activeTimer = null; },
  console,
};
sandbox.window = {
  location: locationMock,
  history: historyMock,
  localStorage: sandbox.localStorage,
  addEventListener(evt, fn) {
    winListeners[evt] = winListeners[evt] || [];
    winListeners[evt].push(fn);
  },
  dispatchEvent(evt) {
    for (const fn of winListeners[evt.type] || []) fn(evt);
  },
};
sandbox.globalThis = sandbox;

vm.runInNewContext(commonSrc, sandbox);
vm.runInNewContext(i18nSrc, sandbox);
vm.runInNewContext(replaysSrc, sandbox);

function fireKey(key, extra = {}) {
  let prevented = false;
  const evt = {
    key,
    code: key === " " ? "Space" : key,
    metaKey: false,
    ctrlKey: false,
    altKey: false,
    shiftKey: false,
    preventDefault() { prevented = true; },
    ...extra,
  };
  for (const fn of docListeners.keydown || []) fn(evt);
  return prevented;
}

(async () => {
  for (const fn of docListeners.DOMContentLoaded || []) fn();
  await new Promise((r) => setTimeout(r, 20));

  const results = {};

  // 1. Initial render: diff badges, chip-diff, profile_tag, portfolio strip from equity_curve
  const initialHtml = byId["dual-pane"].innerHTML;
  results.hasDiffBadge = initialHtml.includes("diff-badge");
  results.hasChipDiff = initialHtml.includes("chip-diff");
  results.hasProfileTag = initialHtml.includes("pane-profile-tag");
  results.hasPortfolioStrip = initialHtml.includes("portfolio-strip") && initialHtml.includes("Cash:") && initialHtml.includes("Reputation:");
  results.portfolioHasNumericCash = initialHtml.includes("$1,579k") && initialHtml.includes("$1,500k");
  results.portfolioHasNumericActive = initialHtml.includes("19 deals") && initialHtml.includes("24 deals");
  results.portfolioHasNumericRep = initialHtml.includes("0.78") && initialHtml.includes("0.45");
  results.portfolioHasDeltaTag = initialHtml.includes("pm-delta");
  results.portfolioNoNaNOrUndefined = !initialHtml.includes("NaN") && !initialHtml.includes("undefined");
  results.initialLeft = byId["sel-left"].value;
  results.initialRight = byId["sel-right"].value;

  // 2. Focus preservation: store button references before interaction
  const pillRefsBefore = byId["period-pills"].querySelectorAll(".period-pill");
  const caseRefsBefore = byId["case-selector"].querySelectorAll(".case-tab");
  pillRefsBefore[0].focus();
  pillRefsBefore[0].click();
  const pillRefsAfter = byId["period-pills"].querySelectorAll(".period-pill");
  results.pillFocusPreserved = documentMock.activeElement === pillRefsBefore[0] && pillRefsBefore[0] === pillRefsAfter[0];
  results.pushCountAfterPillClick = pushCount;
  results.urlAfterPillClick = locationMock.search;

  // 3. Browser Back restores previous round
  historyMock.back();
  results.urlAfterBack = locationMock.search;

  // 4. Case tab in-place update preserves button identity (including across async lazy fetch)
  caseRefsBefore[1].focus();
  caseRefsBefore[1].click();
  await new Promise((r) => setTimeout(r, 20));
  const caseRefsAfter = byId["case-selector"].querySelectorAll(".case-tab");
  results.caseTabFocusPreserved = documentMock.activeElement === caseRefsBefore[1] && caseRefsBefore[1] === caseRefsAfter[1];

  // Return to case 0 for search & diff tests (served from cache)
  caseRefsBefore[0].click();

  // 5. Diffs-only toggle via click & keyboard 'd'
  byId["btn-diffs-only"].click();
  results.diffsOnlyAfterClick = byId["dual-pane"].classList.contains("diffs-only") && byId["btn-diffs-only"].getAttribute("aria-pressed") === "true";
  fireKey("d");
  results.diffsOnlyAfterKeyD = byId["dual-pane"].classList.contains("diffs-only");

  // 6. Swap button & opposing model auto-swap
  const beforeSwapL = byId["sel-left"].value;
  const beforeSwapR = byId["sel-right"].value;
  byId["btn-swap-models"].click();
  results.swappedByButton = byId["sel-left"].value === beforeSwapR && byId["sel-right"].value === beforeSwapL;
  // Selecting opposing model in #sel-left should auto-swap
  byId["sel-left"].value = byId["sel-right"].value;
  byId["sel-left"].dispatchEvent({ type: "change", target: byId["sel-left"] });
  results.autoSwapped = byId["sel-left"].value !== byId["sel-right"].value && byId["sel-left"].value === beforeSwapL;

  // 7. Cross-round search + XSS escaping + prev/next jump
  byId["replay-search"].value = "Halcyon";
  byId["replay-search"].dispatchEvent({ type: "input", target: byId["replay-search"] });
  const hitPills = byId["period-pills"].querySelectorAll(".period-pill").filter((b) => b.classList.contains("has-search-hit"));
  results.halcyonHitRounds = hitPills.length;
  results.halcyonStatus = byId["search-status"].textContent;
  results.hasSearchMark = byId["dual-pane"].innerHTML.includes('<mark class="search-hit">');
  const roundBeforeNext = locationMock.search;
  byId["btn-search-next"].click();
  results.jumpedOnSearchNext = locationMock.search !== roundBeforeNext;

  // Rendered decision label search ("PASS") matches and highlights decision chips
  byId["replay-search"].value = "PASS";
  byId["replay-search"].dispatchEvent({ type: "input", target: byId["replay-search"] });
  results.passDecisionHitRounds = byId["period-pills"].querySelectorAll(".period-pill").filter((b) => b.classList.contains("has-search-hit")).length;
  results.passDecisionHighlighted = byId["dual-pane"].innerHTML.includes('<mark class="search-hit">PASS</mark>');

  // XSS safety check
  byId["replay-search"].value = "<script>alert(1)</script>";
  byId["replay-search"].dispatchEvent({ type: "input", target: byId["replay-search"] });
  results.xssSafe = !byId["dual-pane"].innerHTML.includes("<script>");

  // Clear search
  byId["replay-search"].value = "";
  byId["replay-search"].dispatchEvent({ type: "input", target: byId["replay-search"] });

  // 8. Keyboard shortcuts, input guard & interactive control Space a11y guard
  documentMock.activeElement = byId["replay-search"];
  const urlWhileTyping = locationMock.search;
  fireKey("ArrowLeft");
  fireKey(" ");
  results.inputGuardWorked = locationMock.search === urlWhileTyping && activeTimer === null;

  // Pressing Space on focused interactive controls must NOT toggle playback or preventDefault
  const summaryEl = makeEl("summary");
  const anchorEl = makeEl("a");
  const roleBtnEl = makeEl("div");
  roleBtnEl.setAttribute("role", "button");
  const roleTabEl = makeEl("div");
  roleTabEl.setAttribute("role", "tab");
  const roleSwitchEl = makeEl("div");
  roleSwitchEl.setAttribute("role", "switch");

  let spaceBlockedOnInteractive = true;
  for (const ctrl of [byId["btn-prev"], byId["btn-play"], summaryEl, anchorEl, roleBtnEl, roleTabEl, roleSwitchEl]) {
    documentMock.activeElement = ctrl;
    const prevented = fireKey(" ", { target: ctrl });
    if (prevented || activeTimer !== null) {
      spaceBlockedOnInteractive = false;
      break;
    }
  }
  results.spaceSkippedInteractiveControls = spaceBlockedOnInteractive;

  documentMock.activeElement = documentMock.body;
  fireKey("ArrowLeft");
  results.arrowLeftMoved = locationMock.search !== urlWhileTyping;
  const spacePreventedOnBody = fireKey(" ");
  results.spaceStartedPlay = spacePreventedOnBody && activeTimer !== null;
  fireKey(" ");
  results.spaceStoppedPlay = activeTimer === null;
  fireKey("/");
  results.slashFocusedSearch = documentMock.activeElement === byId["replay-search"];

  // 9. Character shortcut toggle: defaults on, disables single-key shortcuts, persists, syncs hints, keeps nav keys active
  documentMock.activeElement = documentMock.body;
  results.shortcutsDefaultPressed = byId["btn-shortcuts-toggle"].getAttribute("aria-pressed") === "true";
  results.swapHintWhenOn = byId["btn-swap-models"].getAttribute("title") === "Swap left and right models (s)";
  results.searchHintWhenOn = byId["replay-search"].getAttribute("placeholder") === "Search vendors, contracts, reasoning (/)";
  results.prevHintWhenOn = byId["btn-search-prev"].getAttribute("title") === "Previous match (p)";
  results.nextHintWhenOn = byId["btn-search-next"].getAttribute("title") === "Next match (n)";
  results.diffsHintWhenOn = byId["btn-diffs-only"].getAttribute("title") === "Dim matching chips to focus on differences (d)";

  // Seed search matches so n/p would normally jump rounds
  byId["replay-search"].value = "Halcyon";
  byId["replay-search"].dispatchEvent({ type: "input", target: byId["replay-search"] });

  // Disable character shortcuts via toolbar toggle
  byId["btn-shortcuts-toggle"].click();
  results.shortcutsPressedAfterDisable = byId["btn-shortcuts-toggle"].getAttribute("aria-pressed") === "false";
  results.shortcutsPersistedOff = sandbox.localStorage.getItem("spof-replay-shortcuts") === "off";
  results.swapHintWhenOff = byId["btn-swap-models"].getAttribute("title") === "Swap left and right models"
    && byId["btn-swap-models"].getAttribute("aria-label") === "Swap left and right models";
  results.searchHintWhenOff = byId["replay-search"].getAttribute("placeholder") === "Search vendors, contracts, reasoning";
  results.prevHintWhenOff = byId["btn-search-prev"].getAttribute("title") === "Previous match"
    && byId["btn-search-prev"].getAttribute("aria-label") === "Previous match";
  results.nextHintWhenOff = byId["btn-search-next"].getAttribute("title") === "Next match"
    && byId["btn-search-next"].getAttribute("aria-label") === "Next match";
  results.diffsHintWhenOff = byId["btn-diffs-only"].getAttribute("title") === "Dim matching chips to focus on differences";

  // All 5 single-character shortcuts (lower & upper) must be no-ops while disabled
  const leftBeforeDisabledKeys = byId["sel-left"].value;
  const rightBeforeDisabledKeys = byId["sel-right"].value;
  const diffsBeforeDisabledKeys = byId["dual-pane"].classList.contains("diffs-only");
  const urlBeforeDisabledKeys = locationMock.search;
  const slashPreventedWhenOff = fireKey("/");
  const dPreventedWhenOff = fireKey("d") || fireKey("D");
  const sPreventedWhenOff = fireKey("s") || fireKey("S");
  const nPreventedWhenOff = fireKey("n") || fireKey("N");
  const pPreventedWhenOff = fireKey("p") || fireKey("P");
  results.charKeysIgnoredWhenOff =
    documentMock.activeElement === documentMock.body
    && !slashPreventedWhenOff
    && !dPreventedWhenOff
    && !sPreventedWhenOff
    && !nPreventedWhenOff
    && !pPreventedWhenOff
    && byId["sel-left"].value === leftBeforeDisabledKeys
    && byId["sel-right"].value === rightBeforeDisabledKeys
    && byId["dual-pane"].classList.contains("diffs-only") === diffsBeforeDisabledKeys
    && locationMock.search === urlBeforeDisabledKeys;

  // Non-printable navigation keys (ArrowLeft, ArrowRight, Space, Escape, Enter) still work while disabled
  const urlBeforeNavWhenOff = locationMock.search;
  fireKey("ArrowRight");
  const urlAfterArrowRightWhenOff = locationMock.search;
  fireKey("ArrowLeft");
  const urlAfterArrowLeftWhenOff = locationMock.search;
  const spaceStartedWhenOff = fireKey(" ") && activeTimer !== null;
  fireKey(" ");
  const spaceStoppedWhenOff = activeTimer === null;
  documentMock.activeElement = byId["replay-search"];
  const urlBeforeEnterWhenOff = locationMock.search;
  fireKey("Enter");
  const enterJumpedWhenOff = locationMock.search !== urlBeforeEnterWhenOff;
  fireKey("Escape");
  const escapeBlurredWhenOff = documentMock.activeElement === documentMock.body;
  results.navKeysPreservedWhenOff =
    urlAfterArrowRightWhenOff !== urlBeforeNavWhenOff
    && urlAfterArrowLeftWhenOff === urlBeforeNavWhenOff
    && spaceStartedWhenOff
    && spaceStoppedWhenOff
    && enterJumpedWhenOff
    && escapeBlurredWhenOff;

  // Language switch via spof:langchange keeps hints stripped while shortcuts remain off
  sandbox.window.SPOF_I18N.setLang("zh");
  results.zhHintsStrippedWhenOff =
    byId["btn-swap-models"].getAttribute("title") === "交换左右模型"
    && byId["replay-search"].getAttribute("placeholder") === "搜索供应商、合同号、推理"
    && byId["btn-search-prev"].getAttribute("title") === "上一个命中"
    && byId["btn-search-next"].getAttribute("title") === "下一个命中"
    && byId["btn-diffs-only"].getAttribute("title") === "淡化相同项以聚焦差异";

  // Re-enabling restores localized hints and re-activates character shortcuts
  byId["btn-shortcuts-toggle"].click();
  results.shortcutsPersistedOn = sandbox.localStorage.getItem("spof-replay-shortcuts") === "on";
  results.zhHintsRestoredWhenOn =
    byId["btn-swap-models"].getAttribute("title") === "交换左右模型 (s)"
    && byId["replay-search"].getAttribute("placeholder") === "搜索供应商、合同号、推理 (/)"
    && byId["btn-diffs-only"].getAttribute("title") === "淡化相同项以聚焦差异 (d)";
  sandbox.window.SPOF_I18N.setLang("en");
  fireKey("d");
  results.keyDWorksAfterReenable = byId["dual-pane"].classList.contains("diffs-only") !== diffsBeforeDisabledKeys;

  process.stdout.write(JSON.stringify(results));
})();
"""
    proc = subprocess.run(
        [
            "node",
            "-e",
            driver,
            str(COMMON_JS),
            str(I18N_JS),
            str(REPLAYS_JS),
            str(DATA_DIR),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    out = json.loads(proc.stdout)

    assert out["hasDiffBadge"] is True
    assert out["hasChipDiff"] is True
    assert out["hasProfileTag"] is True
    assert out["hasPortfolioStrip"] is True
    assert out["portfolioHasNumericCash"] is True
    assert out["portfolioHasNumericActive"] is True
    assert out["portfolioHasNumericRep"] is True
    assert out["portfolioHasDeltaTag"] is True
    assert out["portfolioNoNaNOrUndefined"] is True
    assert out["pillFocusPreserved"] is True
    assert out["pushCountAfterPillClick"] >= 1
    assert "round=11" in out["urlAfterPillClick"]
    assert "round=15" in out["urlAfterBack"]
    assert out["caseTabFocusPreserved"] is True
    assert out["diffsOnlyAfterClick"] is True
    assert out["diffsOnlyAfterKeyD"] is False
    assert out["swappedByButton"] is True
    assert out["autoSwapped"] is True
    assert out["halcyonHitRounds"] >= 2
    assert "round" in out["halcyonStatus"]
    assert out["hasSearchMark"] is True
    assert out["jumpedOnSearchNext"] is True
    assert out["passDecisionHitRounds"] >= 5
    assert out["passDecisionHighlighted"] is True
    assert out["xssSafe"] is True
    assert out["inputGuardWorked"] is True
    assert out["spaceSkippedInteractiveControls"] is True
    assert out["arrowLeftMoved"] is True
    assert out["spaceStartedPlay"] is True
    assert out["spaceStoppedPlay"] is True
    assert out["slashFocusedSearch"] is True
    assert out["shortcutsDefaultPressed"] is True
    assert out["swapHintWhenOn"] is True
    assert out["searchHintWhenOn"] is True
    assert out["prevHintWhenOn"] is True
    assert out["nextHintWhenOn"] is True
    assert out["diffsHintWhenOn"] is True
    assert out["shortcutsPressedAfterDisable"] is True
    assert out["shortcutsPersistedOff"] is True
    assert out["swapHintWhenOff"] is True
    assert out["searchHintWhenOff"] is True
    assert out["prevHintWhenOff"] is True
    assert out["nextHintWhenOff"] is True
    assert out["diffsHintWhenOff"] is True
    assert out["charKeysIgnoredWhenOff"] is True
    assert out["navKeysPreservedWhenOff"] is True
    assert out["zhHintsStrippedWhenOff"] is True
    assert out["shortcutsPersistedOn"] is True
    assert out["zhHintsRestoredWhenOn"] is True
    assert out["keyDWorksAfterReenable"] is True


@pytest.mark.skipif(
    shutil.which("node") is None, reason="Node.js runtime not available"
)
def test_replays_hardened_controls_readout_legend_fade_deeplinks_and_storage() -> None:
    """Verify dynamic legend, boundary buttons, i18n labels, docked readout, scroll fade hiding, invalid deep-link toast, and pre-fetch shortcuts sync."""
    driver = r"""
const fs = require("fs");
const path = require("path");
const vm = require("vm");

const [commonPath, i18nPath, replaysPath, dataDir] = process.argv.slice(1);
const commonSrc = fs.readFileSync(commonPath, "utf8");
const i18nSrc = fs.readFileSync(i18nPath, "utf8");
const replaysSrc = fs.readFileSync(replaysPath, "utf8");

function runScenario(initialSearch, storageImpl = null) {
  function createClassList(initial = "") {
    const set = new Set(String(initial).split(/\s+/).filter(Boolean));
    return {
      add(...cls) { cls.forEach((c) => c && set.add(c)); },
      remove(...cls) { cls.forEach((c) => c && set.delete(c)); },
      toggle(c, force) {
        if (force === undefined) {
          if (set.has(c)) { set.delete(c); return false; }
          set.add(c); return true;
        }
        if (force) set.add(c); else set.delete(c);
        return Boolean(force);
      },
      contains(c) { return set.has(c); },
      toString() { return Array.from(set).join(" "); },
    };
  }

  function makeEl(tag, id = "") {
    const attrs = {};
    const listeners = {};
    const children = [];
    let innerHtml = "";
    let textContent = "";
    const el = {
      tagName: tag.toUpperCase(),
      id,
      type: "",
      value: "",
      title: "",
      hidden: false,
      disabled: false,
      isContentEditable: false,
      scrollWidth: 0,
      clientWidth: 0,
      scrollLeft: 0,
      dataset: {},
      style: {},
      children,
      options: [],
      classList: createClassList(),
      get className() { return this.classList.toString(); },
      set className(v) { this.classList = createClassList(v); },
      get innerHTML() { return innerHtml; },
      set innerHTML(v) {
        innerHtml = String(v);
        children.length = 0;
        if (this.tagName === "SELECT") {
          const matches = Array.from(innerHtml.matchAll(/<option value="([^"]*)">/g));
          this.options = matches.map((m) => ({ value: m[1] }));
        }
      },
      get textContent() { return textContent; },
      set textContent(v) { textContent = String(v); },
      setAttribute(k, v) { attrs[k] = String(v); },
      getAttribute(k) { return Object.prototype.hasOwnProperty.call(attrs, k) ? attrs[k] : null; },
      removeAttribute(k) { delete attrs[k]; },
      appendChild(child) {
        children.push(child);
        if (child && child.id) byId[child.id] = child;
        return child;
      },
      append(...nodes) { nodes.forEach((n) => this.appendChild(n)); },
      addEventListener(evt, fn) {
        listeners[evt] = listeners[evt] || [];
        listeners[evt].push(fn);
      },
      dispatchEvent(evt) {
        for (const fn of listeners[evt.type] || []) fn(evt);
      },
      click() {
        if (this.disabled) return;
        for (const fn of listeners.click || []) fn({ target: this, preventDefault() {} });
      },
      focus() { documentMock.activeElement = this; },
      blur() { if (documentMock.activeElement === this) documentMock.activeElement = documentMock.body; },
      select() {},
      querySelector(sel) { return this.querySelectorAll(sel)[0] || null; },
      querySelectorAll(sel) {
        const cls = sel.startsWith(".") ? sel.slice(1) : null;
        const out = [];
        function walk(node) {
          for (const ch of node.children || []) {
            if (cls && ch.classList && ch.classList.contains(cls)) out.push(ch);
            walk(ch);
          }
        }
        walk(this);
        return out;
      },
    };
    return el;
  }

  const byId = {};
  for (const [id, tag] of [
    ["case-selector", "div"],
    ["case-briefing", "div"],
    ["replay-kline-legend", "div"],
    ["replay-kline-scroll", "div"],
    ["replay-kline-fade", "div"],
    ["replay-kline-chart", "div"],
    ["replay-kline-readout", "div"],
    ["replay-kline-tooltip", "div"],
    ["sel-left", "select"],
    ["sel-right", "select"],
    ["btn-swap-models", "button"],
    ["period-pills", "div"],
    ["replay-search", "input"],
    ["search-status", "span"],
    ["btn-search-prev", "button"],
    ["btn-search-next", "button"],
    ["btn-diffs-only", "button"],
    ["btn-prev", "button"],
    ["btn-play", "button"],
    ["btn-next", "button"],
    ["btn-share-moment", "button"],
    ["btn-shortcuts-toggle", "button"],
    ["dual-pane", "div"],
    ["kline-mode-tabs", "div"],
  ]) {
    byId[id] = makeEl(tag, id);
  }
  byId["btn-shortcuts-toggle"].setAttribute("aria-pressed", "true");
  byId["replay-search"].setAttribute("placeholder", "Search vendors, contracts, reasoning (/)");
  byId["replay-kline-scroll"].scrollWidth = 1120;
  byId["replay-kline-scroll"].clientWidth = 340;

  const docListeners = {};
  const winListeners = {};
  const documentMock = {
    documentElement: { lang: "en" },
    body: makeEl("body"),
    activeElement: null,
    createElement(tag) { return makeEl(tag); },
    getElementById(id) { return byId[id] || null; },
    querySelector(sel) { return sel.startsWith("#") ? byId[sel.slice(1)] || null : null; },
    querySelectorAll() { return []; },
    addEventListener(evt, fn) {
      docListeners[evt] = docListeners[evt] || [];
      docListeners[evt].push(fn);
    },
  };
  documentMock.activeElement = documentMock.body;

  const u0 = new URL("https://spof-bench.uairi.org/replays.html" + initialSearch);
  const locationMock = {
    href: u0.href,
    pathname: u0.pathname,
    search: u0.search,
    hash: u0.hash,
  };
  function setLoc(urlStr) {
    const u = new URL(urlStr, "https://spof-bench.uairi.org");
    locationMock.href = u.href;
    locationMock.pathname = u.pathname;
    locationMock.search = u.search;
    locationMock.hash = u.hash;
  }
  const historyMock = {
    pushState(_st, _t, urlStr) { setLoc(urlStr); },
    replaceState(_st, _t, urlStr) { setLoc(urlStr); },
  };

  const storage = storageImpl || {
    _m: {},
    getItem(k) { return Object.prototype.hasOwnProperty.call(this._m, k) ? this._m[k] : null; },
    setItem(k, v) { this._m[k] = String(v); },
  };

  const sandbox = {
    window: null,
    document: documentMock,
    location: locationMock,
    history: historyMock,
    localStorage: storage,
    URL,
    URLSearchParams,
    AbortController,
    CustomEvent: class CustomEvent { constructor(type, init) { this.type = type; this.detail = init?.detail; } },
    fetch: async (url) => {
      const rel = String(url).replace(/^data\//, "");
      const diskPath = path.join(dataDir, rel);
      if (!fs.existsSync(diskPath)) return { ok: false, status: 404, json: async () => ({}) };
      return { ok: true, status: 200, json: async () => JSON.parse(fs.readFileSync(diskPath, "utf8")) };
    },
    navigator: { clipboard: { writeText: async () => {} } },
    setTimeout,
    clearTimeout,
    setInterval() { return 1; },
    clearInterval() {},
    console,
  };
  sandbox.window = {
    location: locationMock,
    history: historyMock,
    localStorage: storage,
    addEventListener(evt, fn) {
      winListeners[evt] = winListeners[evt] || [];
      winListeners[evt].push(fn);
    },
    dispatchEvent(evt) {
      for (const fn of winListeners[evt.type] || []) fn(evt);
    },
  };
  sandbox.globalThis = sandbox;

  vm.runInNewContext(commonSrc, sandbox);
  vm.runInNewContext(i18nSrc, sandbox);
  vm.runInNewContext(replaysSrc, sandbox);

  return (async () => {
    for (const fn of docListeners.DOMContentLoaded || []) fn();
    // Capture synchronous pre-fetch state (before async fetch resolves)
    const preFetchShortcutsPressed = byId["btn-shortcuts-toggle"].getAttribute("aria-pressed");
    const preFetchSearchPlaceholder = byId["replay-search"].getAttribute("placeholder");
    await new Promise((r) => setTimeout(r, 25));
    function fireSlash() {
      let prevented = false;
      const evt = { key: "/", code: "/", metaKey: false, ctrlKey: false, altKey: false, shiftKey: false, preventDefault() { prevented = true; } };
      for (const fn of docListeners.keydown || []) fn(evt);
      return prevented;
    }
    return {
      byId,
      locationMock,
      window: sandbox.window,
      documentMock,
      preFetchShortcutsPressed,
      preFetchSearchPlaceholder,
      fireSlash,
    };
  })();
}

(async () => {
  // Scenario A: Default load
  const def = await runScenario("");
  const pills = def.byId["period-pills"].querySelectorAll(".period-pill");
  const midPrevDisabled = def.byId["btn-prev"].disabled;
  const midNextDisabled = def.byId["btn-next"].disabled;
  const initialReadout = def.byId["replay-kline-readout"].innerHTML;
  const initialScrollLeft = def.byId["replay-kline-scroll"].scrollLeft;

  // Scroll fade hides when scrolled to right edge and shows when away from right edge
  def.byId["replay-kline-scroll"].scrollLeft = 0;
  def.byId["replay-kline-scroll"].dispatchEvent({ type: "scroll" });
  const fadeHiddenAtStart = def.byId["replay-kline-fade"].classList.contains("is-hidden");
  def.byId["replay-kline-scroll"].scrollLeft = 780;
  def.byId["replay-kline-scroll"].dispatchEvent({ type: "scroll" });
  const fadeHiddenAtRightEdge = def.byId["replay-kline-fade"].classList.contains("is-hidden");

  // Step to first round
  pills[0].click();
  const firstPrevDisabled = def.byId["btn-prev"].disabled;
  const firstNextDisabled = def.byId["btn-next"].disabled;
  const firstReadout = def.byId["replay-kline-readout"].innerHTML;

  // Step to last round
  pills[pills.length - 1].click();
  const lastPrevDisabled = def.byId["btn-prev"].disabled;
  const lastNextDisabled = def.byId["btn-next"].disabled;
  const lastReadout = def.byId["replay-kline-readout"].innerHTML;

  // Play/pause sentence-case labels in EN and ZH
  const playLabelEn = def.byId["btn-play"].textContent;
  const shareLabelEn = def.byId["btn-share-moment"].textContent;
  def.byId["btn-play"].click();
  const pauseLabelEn = def.byId["btn-play"].textContent;
  def.byId["btn-play"].click();

  def.window.SPOF_I18N.setLang("zh");
  const playLabelZh = def.byId["btn-play"].textContent;
  const shareLabelZh = def.byId["btn-share-moment"].textContent;
  const readoutZh = def.byId["replay-kline-readout"].innerHTML;

  // Scenario B: Invalid deep-link parameters (?case=INVALID&round=999)
  const bad = await runScenario("?case=INVALID&round=999");
  const badToastEl = bad.byId["spof-toast"];

  // Scenario C: Invalid model keys (?left=NOPE&right=BAD&lang=zh)
  const badModels = await runScenario("?left=NOPE&right=BAD&lang=zh");
  const badModelsToastEl = badModels.byId["spof-toast"];

  // Scenario D: Persisted "off" shortcuts syncs synchronously before async JSON resolves (no flash)
  const persistedOff = await runScenario("", {
    _m: { "spof-replay-shortcuts": "off" },
    getItem(k) { return Object.prototype.hasOwnProperty.call(this._m, k) ? this._m[k] : null; },
    setItem(k, v) { this._m[k] = String(v); },
  });
  const persistedSlashBeforeToggle = persistedOff.fireSlash();
  persistedOff.byId["btn-shortcuts-toggle"].click();
  const persistedPressedAfterToggle = persistedOff.byId["btn-shortcuts-toggle"].getAttribute("aria-pressed");

  // Scenario E: Restricted storage throwing SecurityError falls back gracefully to ON
  const restricted = await runScenario("", {
    getItem() { throw new Error("SecurityError"); },
    setItem() { throw new Error("SecurityError"); },
  });
  const restrictedSlashBeforeToggle = restricted.fireSlash();
  restricted.byId["btn-shortcuts-toggle"].click();
  const restrictedPressedAfterToggle = restricted.byId["btn-shortcuts-toggle"].getAttribute("aria-pressed");

  process.stdout.write(JSON.stringify({
    legendHtml: def.byId["replay-kline-legend"].innerHTML,
    briefingHtml: def.byId["case-briefing"].innerHTML,
    midPrevDisabled,
    midNextDisabled,
    firstPrevDisabled,
    firstNextDisabled,
    lastPrevDisabled,
    lastNextDisabled,
    initialScrollLeft,
    fadeHiddenAtStart,
    fadeHiddenAtRightEdge,
    initialReadout,
    firstReadout,
    lastReadout,
    playLabelEn,
    pauseLabelEn,
    shareLabelEn,
    playLabelZh,
    shareLabelZh,
    readoutZh,
    defaultHasToast: Boolean(def.byId["spof-toast"]),
    badSearchAfterReset: bad.locationMock.search,
    badToastShown: Boolean(badToastEl && badToastEl.classList.contains("show")),
    badToastText: badToastEl ? badToastEl.textContent : "",
    badModelsToastShown: Boolean(badModelsToastEl && badModelsToastEl.classList.contains("show")),
    badModelsToastText: badModelsToastEl ? badModelsToastEl.textContent : "",
    persistedPreFetchPressed: persistedOff.preFetchShortcutsPressed,
    persistedPreFetchPlaceholder: persistedOff.preFetchSearchPlaceholder,
    persistedSlashBeforeToggle,
    persistedPressedAfterToggle,
    restrictedInitialPressed: restricted.preFetchShortcutsPressed,
    restrictedSlashBeforeToggle,
    restrictedPressedAfterToggle,
  }));
})();
"""
    proc = subprocess.run(
        [
            "node",
            "-e",
            driver,
            str(COMMON_JS),
            str(I18N_JS),
            str(REPLAYS_JS),
            str(DATA_DIR),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    out = json.loads(proc.stdout)

    # Dynamic legend matches model labels
    assert "GLM-5.4 (high)" in out["legendHtml"]
    assert "Qwen-Max (non-R)" in out["legendHtml"]
    assert "DeepSeek-V4.1-Flash-1017 (isoquant)" in out["legendHtml"]

    # Briefing score pills wrap cleanly
    assert "pill pill-wrap" in out["briefingHtml"]

    # Boundary button disabled states
    assert out["midPrevDisabled"] is False
    assert out["midNextDisabled"] is False
    assert out["firstPrevDisabled"] is True
    assert out["firstNextDisabled"] is False
    assert out["lastPrevDisabled"] is False
    assert out["lastNextDisabled"] is True

    # Auto-center scroll & scroll fade right-edge hiding
    assert out["initialScrollLeft"] > 0
    assert out["fadeHiddenAtStart"] is False
    assert out["fadeHiddenAtRightEdge"] is True

    # Docked readout lists active round and all verified models with deltas, and updates on round change
    replays_index = json.loads(
        (DATA_DIR / "replays_index.json").read_text(encoding="utf-8")
    )
    n_models = len(replays_index.get("models", []))
    assert n_models >= 23
    assert f"Round 15 · All {n_models} models" in out["initialReadout"]
    assert out["initialReadout"].count("kline-readout-row") == n_models
    assert "kline-readout-delta" in out["initialReadout"]
    assert f"Round 11 · All {n_models} models" in out["firstReadout"]
    assert f"Round 18 · All {n_models} models" in out["lastReadout"]
    assert f"第 18 期 · 全部 {n_models} 模型" in out["readoutZh"]

    # Sentence-case EN and matching ZH button labels
    assert out["playLabelEn"] == "▶ Auto-step"
    assert out["pauseLabelEn"] == "❚❚ Pause"
    assert out["shareLabelEn"] == "Copy moment link"
    assert out["playLabelZh"] == "▶ 自动播放"
    assert out["shareLabelZh"] == "复制回合链接"

    # Deep-link validation toast
    assert out["defaultHasToast"] is False
    assert "case=CORE_V07_004_D2_BASE" in out["badSearchAfterReset"]
    assert "round=15" in out["badSearchAfterReset"]
    assert out["badToastShown"] is True
    assert "invalid" in out["badToastText"].lower()
    assert out["badModelsToastShown"] is True
    assert "无效参数" in out["badModelsToastText"]

    # Synchronous pre-fetch shortcuts toggle sync (zero flash) & restricted storage fallback
    assert out["persistedPreFetchPressed"] == "false"
    assert out["persistedPreFetchPlaceholder"] == "Search vendors, contracts, reasoning"
    assert out["persistedSlashBeforeToggle"] is False
    assert out["persistedPressedAfterToggle"] == "true"
    assert out["restrictedInitialPressed"] == "true"
    assert out["restrictedSlashBeforeToggle"] is True
    assert out["restrictedPressedAfterToggle"] == "false"
