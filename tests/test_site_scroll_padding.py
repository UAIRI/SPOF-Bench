"""Regression tests for CSS scroll-padding-top and dynamic sticky-offset synchronization."""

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


def test_styles_define_scroll_padding_sticky_offset_and_guardrails() -> None:
    """styles.css must define --sticky-scroll-offset, html scroll-padding-top, reduced-motion, and short-viewport rules."""
    css = STYLES_CSS.read_text(encoding="utf-8")

    # Root token and fallback
    assert "--sticky-scroll-offset: calc(var(--nav-height) + 16px);" in css

    # html rule sets scroll-padding-top using --sticky-scroll-offset with fallback
    html_match = re.search(r"(?m)^html\s*\{([^}]*)\}", css)
    assert html_match, "Missing top-level html rule in styles.css"
    html_body = html_match.group(1)
    assert (
        "scroll-padding-top: var(--sticky-scroll-offset, calc(var(--nav-height) + 16px));"
        in html_body
    )

    # #main-content aligns with the shared token
    main_match = re.search(r"#main-content\s*\{([^}]*)\}", css)
    assert main_match, "Missing #main-content rule in styles.css"
    assert (
        "scroll-margin-top: var(--sticky-scroll-offset, calc(var(--nav-height) + 16px));"
        in main_match.group(1)
    )

    # Reduced motion guardrail sets html scroll-behavior: auto
    rm_match = re.search(
        r"@media\s*\(prefers-reduced-motion:\s*reduce\)\s*\{(.*?)\n\}",
        css,
        re.DOTALL,
    )
    assert rm_match, "Missing @media (prefers-reduced-motion: reduce) block"
    assert re.search(r"html\s*\{[^}]*scroll-behavior:\s*auto;", rm_match.group(1)), (
        "Reduced motion media query must reset html scroll-behavior to auto"
    )

    # Short-viewport guardrail un-sticks .timeline-bar (WCAG Technique C34)
    sh_match = re.search(
        r"@media\s*\(max-height:\s*520px\)\s*\{(.*?)\n\}",
        css,
        re.DOTALL,
    )
    assert sh_match, "Missing @media (max-height: 520px) block"
    assert re.search(
        r"\.timeline-bar\s*\{[^}]*position:\s*static;", sh_match.group(1)
    ), "@media (max-height: 520px) must un-stick .timeline-bar"


def test_all_six_pages_load_styles_and_common_js() -> None:
    """All six HTML pages must include styles.css and common.js for sticky offset support."""
    pages = [
        "index.html",
        "submit.html",
        "replays.html",
        "methodology.html",
        "play.html",
        "404.html",
    ]
    for name in pages:
        html = (SITE_DIR / name).read_text(encoding="utf-8")
        assert "styles.css" in html, f"{name} missing styles.css"
        assert "common.js" in html, f"{name} missing common.js"


@pytest.mark.skipif(
    shutil.which("node") is None, reason="Node.js runtime not available"
)
def test_common_js_sticky_scroll_offset_runtime_behavior() -> None:
    """Verify sticky offset computation, .spof-load-hidden toggle, static fallback, langchange, and 45% viewport cap."""
    driver = r"""
const fs = require("fs");
const vm = require("vm");

const commonSource = fs.readFileSync(process.argv[1], "utf8");

function makeOverlay(opts = {}) {
  const classes = new Set(opts.classes || []);
  const styleState = {
    display: opts.display || "block",
    visibility: opts.visibility || "visible",
    position: opts.position || "sticky",
    top: opts.top ?? "0px",
  };
  let rect = { width: opts.width ?? 1280, height: opts.height ?? 57 };
  return {
    classList: {
      contains(c) { return classes.has(c); },
      add(c) { classes.add(c); },
      remove(c) { classes.delete(c); },
      toggle(c, force) {
        const shouldHave = force === undefined ? !classes.has(c) : Boolean(force);
        if (shouldHave) classes.add(c);
        else classes.delete(c);
        return shouldHave;
      },
    },
    getBoundingClientRect() { return { ...rect }; },
    _styleState: styleState,
    _setHeight(h) { rect.height = h; },
  };
}

const siteNav = makeOverlay({ position: "sticky", top: "0px", height: 57, width: 1280 });
const timelineBar = makeOverlay({
  classes: ["spof-load-hidden"],
  position: "sticky",
  top: "64px",
  height: 127,
  width: 1172,
});

const rootProps = {};
const docListeners = {};
const winListeners = {};
const observed = [];
let resizeCb = null;

class MockResizeObserver {
  constructor(cb) { resizeCb = cb; }
  observe(target) { observed.push(target); }
}

const documentMock = {
  documentElement: {
    lang: "en",
    style: {
      setProperty(k, v) { rootProps[k] = String(v); },
      removeProperty(k) { delete rootProps[k]; },
    },
  },
  body: {},
  querySelector(sel) {
    if (sel === ".timeline-bar") return timelineBar;
    if (sel === ".site-nav") return siteNav;
    return null;
  },
  querySelectorAll(sel) {
    if (sel.includes(".site-nav")) return [siteNav, timelineBar];
    return [];
  },
  addEventListener(evt, fn) {
    docListeners[evt] = docListeners[evt] || [];
    docListeners[evt].push(fn);
  },
};

const windowMock = {
  innerHeight: 800,
  getComputedStyle(el) {
    return el._styleState;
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
  Map,
};
sandbox.globalThis = sandbox;

vm.runInNewContext(commonSource, sandbox);
for (const fn of docListeners.DOMContentLoaded || []) fn();

// 1. Initial desktop: .timeline-bar is .spof-load-hidden, so only .site-nav counts (57 + 16 = 73px)
const initialDesktop = rootProps["--sticky-scroll-offset"];

// 2. Reveal .timeline-bar via withDataLoader -> stacked offset = 64 + 127 + 16 = 207px
(async () => {
  const loader = windowMock.SPOF.withDataLoader({
    fetcher: async () => ({ ok: true }),
    hideWhileUnavailable: [".timeline-bar"],
  });
  await loader.run();
  const withTimelineVisible = rootProps["--sticky-scroll-offset"];

  // 3. Short viewport (<= 520px) un-sticks .timeline-bar -> drops back to 73px
  windowMock.innerHeight = 500;
  timelineBar._styleState.position = "static";
  for (const fn of winListeners.resize || []) fn();
  const shortViewport = rootProps["--sticky-scroll-offset"];

  // 4. Mobile (<= 680px) nav wraps to 86px, .timeline-bar static -> 86 + 16 = 102px
  windowMock.innerHeight = 844;
  siteNav._setHeight(86);
  resizeCb([]);
  const mobileWrapped = rootProps["--sticky-scroll-offset"];

  // 5. Language change wraps nav to 92px -> 92 + 16 = 108px
  siteNav._setHeight(92);
  for (const fn of winListeners["spof:langchange"] || []) fn();
  const afterLangChange = rootProps["--sticky-scroll-offset"];

  // 6. Viewport height cap at 45%: if sticky chrome would demand 260px on a 400px tall viewport -> capped at 180px
  windowMock.innerHeight = 400;
  timelineBar._styleState.position = "sticky";
  timelineBar._setHeight(180); // 64 + 180 + 16 = 260 > floor(400 * 0.45) = 180
  for (const fn of winListeners.resize || []) fn();
  const cappedAt45Pct = rootProps["--sticky-scroll-offset"];

  process.stdout.write(JSON.stringify({
    initialDesktop,
    withTimelineVisible,
    shortViewport,
    mobileWrapped,
    afterLangChange,
    cappedAt45Pct,
    observedCount: observed.length,
  }));
})();
"""
    proc = subprocess.run(
        ["node", "-e", driver, str(COMMON_JS)],
        check=True,
        capture_output=True,
        text=True,
    )
    out = json.loads(proc.stdout)
    assert out["initialDesktop"] == "73px"
    assert out["withTimelineVisible"] == "207px"
    assert out["shortViewport"] == "73px"
    assert out["mobileWrapped"] == "102px"
    assert out["afterLangChange"] == "108px"
    assert out["cappedAt45Pct"] == "180px"
    assert out["observedCount"] >= 3  # documentElement + .site-nav + .timeline-bar
