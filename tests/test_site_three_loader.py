"""Regression tests for Canvas2D hero ambient lattice and lazy-loaded Three.js."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from html.parser import HTMLParser
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SITE_DIR = REPO_ROOT / "site"
INDEX_HTML = SITE_DIR / "index.html"
METHODOLOGY_HTML = SITE_DIR / "methodology.html"
LOADER_JS = SITE_DIR / "assets" / "spof-three-loader.js"
THREE_JS = SITE_DIR / "assets" / "spof-three.js"
COMMON_JS = SITE_DIR / "assets" / "common.js"
STYLES_CSS = SITE_DIR / "assets" / "styles.css"

JSC_BINARY = Path(
    "/System/Library/Frameworks/JavaScriptCore.framework/Versions/Current/Helpers/jsc"
)


def _find_js_runtime() -> tuple[str, str] | None:
    """Return ('node', path) when Node.js is available, else ('jsc', path) on macOS."""
    node = shutil.which("node")
    if node:
        return ("node", node)
    if JSC_BINARY.is_file():
        return ("jsc", str(JSC_BINARY))
    return None


def _stage_esm_assets(tmp_path: Path) -> tuple[Path, Path]:
    """Copy ES module site assets into tmp_path with package.json type=module for Node 18/20/22+ compatibility."""
    assets_dir = tmp_path / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)
    (assets_dir / "package.json").write_text('{"type": "module"}\n', encoding="utf-8")
    loader_copy = assets_dir / "spof-three-loader.js"
    three_copy = assets_dir / "spof-three.js"
    loader_copy.write_text(LOADER_JS.read_text(encoding="utf-8"), encoding="utf-8")
    three_copy.write_text(THREE_JS.read_text(encoding="utf-8"), encoding="utf-8")
    vendor_src = SITE_DIR / "assets" / "vendor"
    vendor_dst = assets_dir / "vendor"
    if vendor_src.is_dir() and not vendor_dst.exists():
        vendor_dst.symlink_to(vendor_src)
    return loader_copy, three_copy


def _run_js_module(script_source: str, tmp_path: Path) -> dict:
    """Execute an ES module test driver in Node.js (preferred) or JSC and parse its JSON stdout."""
    runtime = _find_js_runtime()
    if runtime is None:
        pytest.skip("Neither Node.js nor JavaScriptCore runtime is available")
    kind, binary = runtime
    driver_path = tmp_path / "driver.mjs"
    driver_path.write_text(script_source, encoding="utf-8")
    cmd = (
        [binary, str(driver_path)]
        if kind == "node"
        else [binary, "-m", str(driver_path)]
    )
    proc = subprocess.run(cmd, check=True, capture_output=True, text=True)
    lines = [line for line in proc.stdout.splitlines() if line.strip()]
    assert lines, f"JS driver produced no output (stderr={proc.stderr!r})"
    return json.loads(lines[-1])


class _PageCSPAndStructureParser(HTMLParser):
    """Inspects scripts, inline handlers, IDs, and segmented-control attributes."""

    def __init__(self) -> None:
        super().__init__()
        self.scripts: list[dict[str, str | None]] = []
        self.inline_script_bodies: list[str] = []
        self.inline_event_handlers: list[tuple[str, str]] = []
        self.elements_by_id: dict[str, dict[str, str | None]] = {}
        self.buttons_by_attr: dict[str, list[dict[str, str | None]]] = {
            "data-cap-view": [],
            "data-3d-mode": [],
        }
        self.has_3d_explorer = False
        self._in_script = False
        self._script_is_executable_inline = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = dict(attrs)
        for name, _ in attrs:
            if name.lower().startswith("on"):
                self.inline_event_handlers.append((tag, name))

        elem_id = attr_map.get("id")
        if elem_id:
            self.elements_by_id[elem_id] = attr_map

        if "data-spof-3d-explorer" in attr_map:
            self.has_3d_explorer = True

        if tag == "button":
            for key in self.buttons_by_attr:
                if key in attr_map:
                    self.buttons_by_attr[key].append(attr_map)

        if tag == "script":
            self._in_script = True
            script_type = (attr_map.get("type") or "").strip().lower()
            is_data_block = script_type in {"application/ld+json", "application/json"}
            self._script_is_executable_inline = (
                not bool(attr_map.get("src")) and not is_data_block
            )
            self.scripts.append(attr_map)

    def handle_endtag(self, tag: str) -> None:
        if tag == "script":
            self._in_script = False
            self._script_is_executable_inline = False

    def handle_data(self, data: str) -> None:
        if self._in_script and self._script_is_executable_inline and data.strip():
            self.inline_script_bodies.append(data.strip())


def _parse_page(path: Path) -> _PageCSPAndStructureParser:
    parser = _PageCSPAndStructureParser()
    parser.feed(path.read_text(encoding="utf-8"))
    return parser


def test_html_pages_load_spof_three_loader_with_strict_csp_and_a11y() -> None:
    """index.html and methodology.html must load spof-three-loader.js (not eager spof-three.js) under strict CSP."""
    for page_path in (INDEX_HTML, METHODOLOGY_HTML):
        parsed = _parse_page(page_path)
        srcs = [s.get("src") or "" for s in parsed.scripts]

        assert not parsed.inline_script_bodies, (
            f"{page_path.name} must not contain inline scripts"
        )
        assert not parsed.inline_event_handlers, (
            f"{page_path.name} must not contain inline event handlers: {parsed.inline_event_handlers}"
        )
        assert any(
            s.get("type") == "module" and s.get("src") == "assets/spof-three-loader.js"
            for s in parsed.scripts
        ), f"{page_path.name} must load assets/spof-three-loader.js as an ES module"
        assert not any("spof-three.js" in src for src in srcs), (
            f"{page_path.name} must not eagerly load assets/spof-three.js"
        )
        assert not any("three.module" in src for src in srcs), (
            f"{page_path.name} must not eagerly load three.module.min.js"
        )

    # Verify Home page preserves #hero-three-bg, #cap-view-tabs segmented control a11y, and #pareto-3d-stage
    home = _parse_page(INDEX_HTML)
    assert "hero-three-bg" in home.elements_by_id
    assert "pareto-3d-stage" in home.elements_by_id
    assert "btn-cap3d-reset" in home.elements_by_id
    assert "cap-view-tabs" in home.elements_by_id
    assert home.elements_by_id["cap-view-tabs"].get("role") == "group"
    cap_btns = {b["data-cap-view"]: b for b in home.buttons_by_attr["data-cap-view"]}
    assert set(cap_btns.keys()) == {"2d", "3d"}
    assert cap_btns["2d"].get("aria-pressed") == "true"
    assert cap_btns["3d"].get("aria-pressed") == "false"

    # Verify Methodology page preserves [data-spof-3d-explorer], #meth-3d-stage, and segmented-control a11y
    meth = _parse_page(METHODOLOGY_HTML)
    assert meth.has_3d_explorer
    assert "meth-3d-stage" in meth.elements_by_id
    mode_btns = {b["data-3d-mode"]: b for b in meth.buttons_by_attr["data-3d-mode"]}
    assert set(mode_btns.keys()) == {"d2", "d3", "switch", "paper"}
    assert mode_btns["d3"].get("aria-pressed") == "true"
    for other in ("d2", "switch", "paper"):
        assert mode_btns[other].get("aria-pressed") == "false"


def test_spof_three_loader_source_is_readable_and_well_structured() -> None:
    """spof-three-loader.js must be readable (not minified) and follow all loader invariants."""
    src = LOADER_JS.read_text(encoding="utf-8")
    lines = src.splitlines()
    non_empty = [line for line in lines if line.strip()]

    assert len(lines) >= 200, (
        "spof-three-loader.js should be clean multi-line source, not minified"
    )
    max_line_len = max(len(line) for line in non_empty)
    assert max_line_len < 180, (
        f"Detected minified/overlong line of length {max_line_len}"
    )

    # Must cache matchMedia once and subscribe to change events
    assert len(re.findall(r"matchMedia\(", src)) == 1
    assert 'addEventListener("change"' in src

    # Must use shared PR #18 segmented control helper, lazy dynamic import, error handling, and setActive
    assert "initSegmentedControl" in src
    assert 'import("./spof-three.js")' in src
    assert "threeModulePromise = null" in src
    assert "console.error" in src
    assert 'rootMargin: "200px 0px"' in src
    assert "setActive(" in src
    assert "clipSegmentToNearPlane" in src

    # Strict CSP hygiene
    assert "eval(" not in src
    assert "new Function" not in src


def test_spof_three_js_and_styles_preserve_security_and_runtime_wins() -> None:
    """spof-three.js and styles.css must preserve PR #4 security, PR #15 perf wins, and PR #25 WebGL cleanup."""
    src = THREE_JS.read_text(encoding="utf-8")
    css = STYLES_CSS.read_text(encoding="utf-8")

    # PR #4 security fixes
    assert "window.SPOF.esc" in src
    assert "window.SPOF.safeColor" in src
    assert "safeColor(m.color)" in src
    assert "safeColor(model.color)" in src
    assert "esc(model.label)" in src

    # PR #25 memoized hasWebGL + WEBGL_lose_context cleanup, and removal of eager bootstrap / hero WebGL
    assert "cachedWebGL" in src
    assert 'getExtension("WEBGL_lose_context")' in src
    assert "loseContext()" in src
    assert "DOMContentLoaded" not in src
    assert "initHeroAmbientLattice" not in src

    # PR #15 runtime wins: cached matchMedia, translate3d labels, ResizeObserver, pointerdown button guard, setActive
    assert len(re.findall(r"matchMedia\(", src)) == 1
    assert 'addEventListener("change"' in src
    assert "translate3d(" in src
    assert "translate(-50%, -50%)" in src
    assert "ResizeObserver" in src
    assert "IntersectionObserver" in src
    assert "document.hidden" in src
    assert 'closest("button")' in src
    assert "setActive:" in src

    # Ensure .three-node-tag labels are never positioned via left/top in animate()
    assert "tag.style.left" not in src
    assert "tag.style.top" not in src
    assert "el.style.left" not in src
    assert "el.style.top" not in src

    # Matching CSS compositor hints & fallback notice styling
    tag_block_match = re.search(r"\.three-node-tag\s*\{([^}]+)\}", css)
    assert tag_block_match is not None
    tag_block = tag_block_match.group(1)
    assert "top: 0;" in tag_block
    assert "left: 0;" in tag_block
    assert "will-change: transform;" in tag_block
    assert ".three-fallback" in css


def test_js_modules_pass_syntax_check(tmp_path: Path) -> None:
    """Both spof-three-loader.js and spof-three.js must pass JS syntax verification."""
    runtime = _find_js_runtime()
    if runtime is None:
        pytest.skip("Neither Node.js nor JavaScriptCore runtime is available")
    kind, binary = runtime
    loader_copy, three_copy = _stage_esm_assets(tmp_path)

    for js_file in (loader_copy, three_copy):
        if kind == "node":
            proc = subprocess.run(
                [binary, "--check", str(js_file)], capture_output=True, text=True
            )
            assert proc.returncode == 0, (
                f"node --check failed on {js_file.name}: {proc.stderr}"
            )
        else:
            check_expr = f"checkModuleSyntax(readFile({json.dumps(str(js_file))}));"
            proc = subprocess.run(
                [binary, "-e", check_expr], capture_output=True, text=True
            )
            assert proc.returncode == 0, (
                f"jsc syntax check failed on {js_file.name}: {proc.stderr}"
            )


def test_hero_near_plane_clipping_renders_all_longitudinal_z_lines(
    tmp_path: Path,
) -> None:
    """Near-plane clipping must render all 27/27 longitudinal Z floor-grid lines with finite coordinates."""
    loader_copy, _ = _stage_esm_assets(tmp_path)
    loader_uri = loader_copy.resolve().as_uri()
    driver = f"""
import {{
  NEAR_PLANE,
  createHeroCameraState,
  worldToCamera,
  clipSegmentToNearPlane,
  projectCameraPoint,
  renderHeroAmbientFrame,
}} from {json.dumps(loader_uri)};

// 1. Unit assertions on clipSegmentToNearPlane
const bothBehind = clipSegmentToNearPlane([0, 0, -2], [1, 1, -0.5], NEAR_PLANE);
const bothFront = clipSegmentToNearPlane([0, 0, 2], [1, 1, 5], NEAR_PLANE);
const halfCross = clipSegmentToNearPlane([0, -1, 10], [0, -3, -2], NEAR_PLANE);
const reverseCross = clipSegmentToNearPlane([0, -3, -2], [0, -1, 10], NEAR_PLANE);

// 2. Full hero frame draw (both resting rotationY=0 and animated rotationY=0.05)
function runFrame(rotationY) {{
  let nonFiniteCoords = 0;
  let strokeCount = 0;
  let lineSegments = 0;
  const checkFinite = (...vals) => {{
    for (const v of vals) {{
      if (!Number.isFinite(v)) nonFiniteCoords += 1;
    }}
  }};
  const ctx = {{
    lineWidth: 1,
    globalAlpha: 1,
    strokeStyle: "",
    fillStyle: "",
    setTransform() {{}},
    clearRect() {{}},
    beginPath() {{}},
    moveTo(x, y) {{ checkFinite(x, y); }},
    lineTo(x, y) {{ checkFinite(x, y); lineSegments += 1; }},
    closePath() {{}},
    arc(x, y, r) {{ checkFinite(x, y, r); }},
    stroke() {{ strokeCount += 1; }},
    fill() {{}},
  }};
  const cam = createHeroCameraState(1200, 420, 0, 1.4, rotationY);
  const stats = renderHeroAmbientFrame(ctx, 1200, 420, 2, cam, 1.25, false);

  // Also explicitly verify all 27 longitudinal Z lines clip onto vz >= NEAR_PLANE
  let projectedLongitudinal = 0;
  for (let i = 0; i <= 26; i++) {{
    const x = -11 + (22 * i) / 26;
    const aCam = worldToCamera([x, -2.2, -11], cam);
    const bCam = worldToCamera([x, -2.2, 11], cam);
    const clipped = clipSegmentToNearPlane(aCam, bCam, NEAR_PLANE);
    if (clipped && clipped[0][2] >= NEAR_PLANE - 1e-9 && clipped[1][2] >= NEAR_PLANE - 1e-9) {{
      const pA = projectCameraPoint(clipped[0], cam);
      const pB = projectCameraPoint(clipped[1], cam);
      if (pA && pB && Number.isFinite(pA[0]) && Number.isFinite(pA[1]) && Number.isFinite(pB[0]) && Number.isFinite(pB[1])) {{
        projectedLongitudinal += 1;
      }}
    }}
  }}
  return {{ ...stats, projectedLongitudinal, nonFiniteCoords, strokeCount, lineSegments }};
}}

const resting = runFrame(0);
const rotated = runFrame(0.05);

const out = {{
  bothBehindNull: bothBehind === null,
  bothFrontKept: Array.isArray(bothFront) && bothFront[0][2] === 2 && bothFront[1][2] === 5,
  halfCrossClippedToNear: Array.isArray(halfCross) && Math.abs(halfCross[1][2] - NEAR_PLANE) < 1e-9,
  reverseCrossClippedToNear: Array.isArray(reverseCross) && Math.abs(reverseCross[0][2] - NEAR_PLANE) < 1e-9,
  resting,
  rotated,
}};
(typeof print === "function" ? print : console.log)(JSON.stringify(out));
"""
    res = _run_js_module(driver, tmp_path)
    assert res["bothBehindNull"] is True
    assert res["bothFrontKept"] is True
    assert res["halfCrossClippedToNear"] is True
    assert res["reverseCrossClippedToNear"] is True

    for key in ("resting", "rotated"):
        frame = res[key]
        assert frame["longitudinalDrawn"] == 27, (
            f"{key}: expected 27 longitudinal Z lines, got {frame}"
        )
        assert frame["projectedLongitudinal"] == 27
        assert frame["transverseDrawn"] >= 24
        assert frame["nonFiniteCoords"] == 0
        assert frame["strokeCount"] >= 50


def test_hero_reduced_motion_and_raf_gating_runtime(tmp_path: Path) -> None:
    """Hero Canvas2D must cache matchMedia once, stop continuous rAF under reduced motion, and gate visibility."""
    loader_copy, _ = _stage_esm_assets(tmp_path)
    loader_uri = loader_copy.resolve().as_uri()
    driver = f"""
let matchMediaCalls = 0;
let rmMatches = true;
const rmListeners = [];
const mql = {{
  get matches() {{ return rmMatches; }},
  addEventListener(evt, fn) {{ if (evt === "change") rmListeners.push(fn); }},
}};

const winListeners = {{}};
const docListeners = {{}};
let nextRafId = 1;
const rafQueue = new Map();
let rafScheduledCount = 0;
let rafCancelledCount = 0;
let framesDrawn = 0;
let ioCallback = null;
let roCallback = null;

const heroContainer = {{
  id: "hero-three-bg",
  clientWidth: 1200,
  clientHeight: 420,
  children: [],
  appendChild(child) {{ this.children.push(child); }},
  getBoundingClientRect() {{
    return {{ width: this.clientWidth, height: this.clientHeight, top: 0, bottom: this.clientHeight, left: 0, right: this.clientWidth }};
  }},
}};

const mockCtx = {{
  setTransform() {{}},
  clearRect() {{ framesDrawn += 1; }},
  beginPath() {{}},
  moveTo() {{}},
  lineTo() {{}},
  closePath() {{}},
  arc() {{}},
  stroke() {{}},
  fill() {{}},
}};

globalThis.window = {{
  innerWidth: 1440,
  innerHeight: 900,
  devicePixelRatio: 2,
  matchMedia(query) {{
    matchMediaCalls += 1;
    return mql;
  }},
  addEventListener(evt, fn) {{
    winListeners[evt] = winListeners[evt] || [];
    winListeners[evt].push(fn);
  }},
}};
globalThis.window.IntersectionObserver = class {{
  constructor(cb) {{ ioCallback = cb; }}
  observe() {{}}
  disconnect() {{}}
}};
globalThis.IntersectionObserver = globalThis.window.IntersectionObserver;
globalThis.ResizeObserver = class {{
  constructor(cb) {{ roCallback = cb; }}
  observe() {{}}
  disconnect() {{}}
}};
globalThis.performance = {{ now: () => 1000 }};
globalThis.requestAnimationFrame = (cb) => {{
  rafScheduledCount += 1;
  const id = nextRafId++;
  rafQueue.set(id, cb);
  return id;
}};
globalThis.cancelAnimationFrame = (id) => {{
  if (rafQueue.delete(id)) rafCancelledCount += 1;
}};
globalThis.document = {{
  readyState: "complete",
  hidden: false,
  documentElement: {{ clientWidth: 1440, clientHeight: 900 }},
  getElementById(id) {{ return id === "hero-three-bg" ? heroContainer : null; }},
  querySelector() {{ return null; }},
  querySelectorAll() {{ return []; }},
  createElement(tag) {{
    return {{
      tagName: tag.toUpperCase(),
      width: 300,
      height: 150,
      style: {{}},
      getContext(kind) {{ return kind === "2d" ? mockCtx : null; }},
    }};
  }},
  addEventListener(evt, fn) {{
    docListeners[evt] = docListeners[evt] || [];
    docListeners[evt].push(fn);
  }},
}};

function flushOneRafFrame(ts) {{
  const entries = Array.from(rafQueue.entries());
  rafQueue.clear();
  for (const [, cb] of entries) cb(ts);
  return entries.length;
}}

await import({json.dumps(loader_uri)});

// Reduced motion initial load: exactly 1 rAF scheduled for static frame, 0 after it runs
const scheduledInitRm = rafQueue.size;
flushOneRafFrame(1016);
const pendingAfterStaticFrame = rafQueue.size;
const framesAfterInitRm = framesDrawn;

// Pointermove under reduced motion must NOT wake rAF
for (const fn of winListeners.pointermove || []) fn({{ clientX: 500, clientY: 200 }});
const pendingAfterPointerRm = rafQueue.size;

// Resize under reduced motion schedules exactly 1 fresh static frame and stops
heroContainer.clientWidth = 1000;
roCallback();
const scheduledAfterResizeRm = rafQueue.size;
flushOneRafFrame(1032);
const pendingAfterResizeStatic = rafQueue.size;

// Switching reduced-motion OFF starts continuous rAF
rmMatches = false;
for (const fn of rmListeners) fn({{ matches: false }});
const pendingWhenMotionEnabled = rafQueue.size;
flushOneRafFrame(1048);
const pendingContinuesInMotion = rafQueue.size;

// Scrolling offscreen cancels rAF immediately
ioCallback([{{ isIntersecting: false }}]);
const pendingOffscreen = rafQueue.size;

// Scrolling back onscreen resumes, then tab hidden cancels rAF
ioCallback([{{ isIntersecting: true }}]);
const pendingBackOnscreen = rafQueue.size;
globalThis.document.hidden = true;
for (const fn of docListeners.visibilitychange || []) fn();
const pendingTabHidden = rafQueue.size;

// Tab visible again resumes, then zero stage size cancels rAF
globalThis.document.hidden = false;
for (const fn of docListeners.visibilitychange || []) fn();
const pendingTabVisible = rafQueue.size;
heroContainer.clientWidth = 0;
roCallback();
const pendingZeroWidth = rafQueue.size;

const out = {{
  matchMediaCalls,
  scheduledInitRm,
  pendingAfterStaticFrame,
  framesAfterInitRm,
  pendingAfterPointerRm,
  scheduledAfterResizeRm,
  pendingAfterResizeStatic,
  pendingWhenMotionEnabled,
  pendingContinuesInMotion,
  pendingOffscreen,
  pendingBackOnscreen,
  pendingTabHidden,
  pendingTabVisible,
  pendingZeroWidth,
  rafCancelledCount,
}};
(typeof print === "function" ? print : console.log)(JSON.stringify(out));
"""
    res = _run_js_module(driver, tmp_path)
    assert res["matchMediaCalls"] == 1
    assert res["scheduledInitRm"] == 1
    assert res["pendingAfterStaticFrame"] == 0
    assert res["framesAfterInitRm"] == 1
    assert res["pendingAfterPointerRm"] == 0
    assert res["scheduledAfterResizeRm"] == 1
    assert res["pendingAfterResizeStatic"] == 0
    assert res["pendingWhenMotionEnabled"] == 1
    assert res["pendingContinuesInMotion"] == 1
    assert res["pendingOffscreen"] == 0
    assert res["pendingBackOnscreen"] == 1
    assert res["pendingTabHidden"] == 0
    assert res["pendingTabVisible"] == 1
    assert res["pendingZeroWidth"] == 0
    assert res["rafCancelledCount"] >= 3


def test_lazy_three_switcher_a11y_error_handling_and_retry_runtime(
    tmp_path: Path,
) -> None:
    """Verify lazy import, initSegmentedControl aria-pressed, cap3d.setActive/data sync, and import retry."""
    loader_copy, _ = _stage_esm_assets(tmp_path)
    loader_uri = loader_copy.resolve().as_uri()
    common_src = COMMON_JS.read_text(encoding="utf-8")
    driver = f"""
const emit = typeof print === "function" ? print : console.log.bind(console);
const consoleErrors = [];
globalThis.console = {{
  error: (...args) => consoleErrors.push(args.map(String).join(" ")),
  log: () => {{}},
}};

function makeEl(tag, attrs = {{}}, id = "") {{
  const listeners = {{}};
  const classes = new Set((attrs.class || "").split(/\\s+/).filter(Boolean));
  const attrMap = {{ ...attrs }};
  if (id) attrMap.id = id;
  const el = {{
    tagName: tag.toUpperCase(),
    id,
    className: attrs.class || "",
    style: {{}},
    dataset: {{}},
    children: [],
    parentNode: null,
    textContent: "",
    getAttribute(name) {{
      return Object.prototype.hasOwnProperty.call(attrMap, name) ? attrMap[name] : null;
    }},
    setAttribute(name, val) {{
      attrMap[name] = String(val);
    }},
    classList: {{
      add(c) {{ classes.add(c); }},
      remove(c) {{ classes.delete(c); }},
      contains(c) {{ return classes.has(c); }},
      toggle(c, force) {{
        const on = force === undefined ? !classes.has(c) : Boolean(force);
        if (on) classes.add(c);
        else classes.delete(c);
        return on;
      }},
    }},
    appendChild(child) {{
      child.parentNode = this;
      this.children.push(child);
      return child;
    }},
    remove() {{
      if (!this.parentNode) return;
      const idx = this.parentNode.children.indexOf(this);
      if (idx >= 0) this.parentNode.children.splice(idx, 1);
      this.parentNode = null;
    }},
    addEventListener(evt, fn) {{
      listeners[evt] = listeners[evt] || [];
      listeners[evt].push(fn);
    }},
    click() {{
      for (const fn of listeners.click || []) fn({{ target: el }});
    }},
    querySelector(sel) {{
      return this.querySelectorAll(sel)[0] || null;
    }},
    querySelectorAll(sel) {{
      const matches = [];
      const walk = (node) => {{
        for (const ch of node.children) {{
          if (
            (sel.startsWith(".") && (ch.classList.contains(sel.slice(1)) || ch.className.split(/\\s+/).includes(sel.slice(1)))) ||
            (sel.startsWith("[") && sel.endsWith("]") && ch.getAttribute(sel.slice(1, -1)) !== null)
          ) {{
            matches.push(ch);
          }}
          walk(ch);
        }}
      }};
      walk(this);
      return matches;
    }},
  }};
  return el;
}}

// Build Home capability space DOM
const btn2d = makeEl("button", {{ class: "tab-btn active", "data-cap-view": "2d", "aria-pressed": "true" }});
const btn3d = makeEl("button", {{ class: "tab-btn", "data-cap-view": "3d", "aria-pressed": "false" }});
const capViewTabs = makeEl("div", {{ class: "tabs", role: "group" }}, "cap-view-tabs");
capViewTabs.appendChild(btn2d);
capViewTabs.appendChild(btn3d);
const wrap2d = makeEl("div", {{}}, "cap-view-2d");
const wrap3d = makeEl("div", {{}}, "cap-view-3d");
wrap3d.style.display = "none";
const xaxisTabs = makeEl("div", {{}}, "xaxis-tabs");
const paretoStage = makeEl("div", {{ class: "three-stage compact" }}, "pareto-3d-stage");
const reset3dBtn = makeEl("button", {{}}, "btn-cap3d-reset");

// Build Methodology supply-chain explorer DOM
const methCard = makeEl("div", {{ "data-spof-3d-explorer": "" }});
const methStage = makeEl("div", {{ class: "three-stage" }}, "meth-3d-stage");
methStage.dataset.initialMode = "d3";
const mD2 = makeEl("button", {{ class: "tab-btn", "data-3d-mode": "d2", "aria-pressed": "false" }});
const mD3 = makeEl("button", {{ class: "tab-btn active", "data-3d-mode": "d3", "aria-pressed": "true" }});
const mSwitch = makeEl("button", {{ class: "tab-btn", "data-3d-mode": "switch", "aria-pressed": "false" }});
const mOutage = makeEl("button", {{ "data-3d-outage": "" }});
const mReset = makeEl("button", {{ "data-3d-reset": "" }});
[mD2, mD3, mSwitch, mOutage, mReset, methStage].forEach((c) => methCard.appendChild(c));

const byId = {{
  "cap-view-tabs": capViewTabs,
  "cap-view-2d": wrap2d,
  "cap-view-3d": wrap3d,
  "xaxis-tabs": xaxisTabs,
  "pareto-3d-stage": paretoStage,
  "btn-cap3d-reset": reset3dBtn,
  "meth-3d-stage": methStage,
}};

const observedIO = [];
globalThis.window = {{
  SPOF_I18N: {{ getLang: () => "en" }},
  __SPOF_LATEST_CAP_DATA__: {{ models: [{{ key: "m1" }}], baselines: [], split: "base" }},
  addEventListener() {{}},
}};
globalThis.IntersectionObserver = class {{
  constructor(cb, opts) {{
    this.cb = cb;
    this.opts = opts;
    this.disconnected = false;
    observedIO.push(this);
  }}
  observe(target) {{ this.target = target; }}
  disconnect() {{ this.disconnected = true; }}
}};
globalThis.window.IntersectionObserver = globalThis.IntersectionObserver;
globalThis.requestAnimationFrame = (cb) => {{ cb(16); return 1; }};
globalThis.cancelAnimationFrame = () => {{}};
globalThis.document = {{
  readyState: "loading",
  hidden: false,
  getElementById(id) {{ return byId[id] || null; }},
  querySelector(sel) {{ return sel === "[data-cap-view]" ? btn2d : null; }},
  querySelectorAll(sel) {{ return sel === "[data-spof-3d-explorer]" ? [methCard] : []; }},
  createElement(tag) {{ return makeEl(tag); }},
  addEventListener() {{}},
}};

// Load real common.js to populate window.SPOF.initSegmentedControl
(new Function("window", "document", {json.dumps(common_src)}))(globalThis.window, globalThis.document);

const loader = await import({json.dumps(loader_uri)});

// --- Part A: Capability space switcher + import failure + retry ---
let capImportAttempts = 0;
let capMounts = 0;
const capEvents = [];
const capImporter = async () => {{
  capImportAttempts += 1;
  if (capImportAttempts === 1) {{
    throw new Error("simulated network failure");
  }}
  return {{
    initCapabilitySpace3D(stageId) {{
      capMounts += 1;
      capEvents.push(["mount", stageId]);
      return {{
        setData(models, baselines, split) {{ capEvents.push(["setData", models.length, split]); }},
        setActive(v) {{ capEvents.push(["setActive", v]); }},
        resize() {{ capEvents.push(["resize"]); }},
        reset() {{ capEvents.push(["reset"]); }},
      }};
    }},
  }};
}};

async function flushMicrotasks() {{
  for (let i = 0; i < 8; i++) {{
    await Promise.resolve();
  }}
}}

loader.resetThreeModuleCache();
loader.initCapabilitySpaceSwitcher({{ importer: capImporter }});
const capImportsBeforeClick = capImportAttempts;

// Click 3D space -> 1st import fails gracefully with localized fallback
btn3d.click();
await flushMicrotasks();
const fallbackAfterFirstFail = paretoStage.querySelector(".three-fallback");
const fallbackTextFirstFail = fallbackAfterFirstFail ? fallbackAfterFirstFail.textContent : "";
const fallbackRoleFirstFail = fallbackAfterFirstFail ? fallbackAfterFirstFail.getAttribute("role") : "";
const ariaAfter3dClick = [btn2d.getAttribute("aria-pressed"), btn3d.getAttribute("aria-pressed")];

// Retry by clicking 3D space again -> 2nd import succeeds, fallback cleared, data synced, setActive(true)
btn3d.click();
await flushMicrotasks();
const fallbackAfterRetry = paretoStage.querySelector(".three-fallback");

// Toggle back to 2D -> setActive(false), aria-pressed flipped
btn2d.click();
const ariaAfter2dClick = [btn2d.getAttribute("aria-pressed"), btn3d.getAttribute("aria-pressed")];

// Toggle to 3D again -> reuses mounted instance (no new import/mount), calls setActive(true) + resize
btn3d.click();

// --- Part B: Methodology explorer IO lazy mount + pending interaction replay ---
loader.resetThreeModuleCache();
let methImportAttempts = 0;
const methEvents = [];
const methImporter = async () => {{
  methImportAttempts += 1;
  if (methImportAttempts === 1) {{
    throw new Error("temporary offline");
  }}
  return {{
    initSupplyChain3D(stageId, opts) {{
      methEvents.push(["mount", stageId, opts.initialMode]);
      return {{
        setMode(m) {{ methEvents.push(["setMode", m]); opts.onModeChange(m); }},
        triggerOutage() {{ methEvents.push(["outage"]); }},
        resetCamera() {{ methEvents.push(["reset"]); }},
      }};
    }},
  }};
}};

loader.initSupplyChainExplorers({{ importer: methImporter }});
const methIo = observedIO[observedIO.length - 1];
const methImportsBeforeIO = methImportAttempts;

// Trigger intersection -> 1st attempt fails cleanly with fallback notice
methIo.cb([{{ isIntersecting: true }}]);
await flushMicrotasks();
const methFallbackPresent = Boolean(methStage.querySelector(".three-fallback"));

// User clicks "switch" mode -> updates aria-pressed via initSegmentedControl & retries import cleanly
mSwitch.click();
await flushMicrotasks();
const methFallbackAfterRetry = Boolean(methStage.querySelector(".three-fallback"));
const methAriaAfterSwitch = [
  mD2.getAttribute("aria-pressed"),
  mD3.getAttribute("aria-pressed"),
  mSwitch.getAttribute("aria-pressed"),
];

const out = {{
  hasSharedSegmentedControl: typeof globalThis.window.SPOF.initSegmentedControl === "function",
  capImportsBeforeClick,
  capImportAttempts,
  capMounts,
  fallbackTextFirstFail,
  fallbackRoleFirstFail,
  fallbackClearedAfterRetry: fallbackAfterRetry === null,
  ariaAfter3dClick,
  ariaAfter2dClick,
  capEvents,
  cap3dGlobalSet: Boolean(globalThis.window.SPOF_CAP_3D),
  methIoRootMargin: methIo && methIo.opts ? methIo.opts.rootMargin : null,
  methIoTargetId: methIo && methIo.target ? methIo.target.id : null,
  methIoDisconnectedAfterMount: Boolean(methIo && methIo.disconnected),
  methImportsBeforeIO,
  methImportAttempts,
  methFallbackPresent,
  methFallbackAfterRetry,
  methAriaAfterSwitch,
  methEvents,
  consoleErrorCount: consoleErrors.length,
}};
emit(JSON.stringify(out));
"""
    res = _run_js_module(driver, tmp_path)
    assert res["hasSharedSegmentedControl"] is True
    assert res["capImportsBeforeClick"] == 0
    assert res["capImportAttempts"] == 2
    assert res["capMounts"] == 1
    assert "Unable to load" in res["fallbackTextFirstFail"]
    assert res["fallbackRoleFirstFail"] == "status"
    assert res["fallbackClearedAfterRetry"] is True
    assert res["ariaAfter3dClick"] == ["false", "true"]
    assert res["ariaAfter2dClick"] == ["true", "false"]
    assert res["cap3dGlobalSet"] is True
    assert res["capEvents"] == [
        ["mount", "pareto-3d-stage"],
        ["setData", 1, "base"],
        ["setActive", True],
        ["resize"],
        ["setActive", False],
        ["setActive", True],
        ["resize"],
    ]

    assert res["methIoRootMargin"] == "200px 0px"
    assert res["methIoTargetId"] == "meth-3d-stage"
    assert res["methIoDisconnectedAfterMount"] is True
    assert res["methImportsBeforeIO"] == 0
    assert res["methImportAttempts"] == 2
    assert res["methFallbackPresent"] is True
    assert res["methFallbackAfterRetry"] is False
    assert res["methAriaAfterSwitch"] == ["false", "false", "true"]
    assert res["methEvents"] == [["mount", "meth-3d-stage", "switch"]]
    assert res["consoleErrorCount"] == 2


def test_spof_three_js_has_webgl_memoization_and_exports_runtime(
    tmp_path: Path,
) -> None:
    """spof-three.js must memoize hasWebGL(), call WEBGL_lose_context, and omit hero/DOMContentLoaded boot."""
    _, three_copy = _stage_esm_assets(tmp_path)
    three_uri = three_copy.resolve().as_uri()
    driver = f"""
let matchMediaCalls = 0;
let getContextCalls = 0;
let loseContextCalls = 0;
let domContentLoadedListeners = 0;

globalThis.window = {{
  matchMedia() {{
    matchMediaCalls += 1;
    return {{ matches: true, addEventListener() {{}} }};
  }},
  addEventListener(evt) {{
    if (evt === "DOMContentLoaded") domContentLoadedListeners += 1;
  }},
  WebGLRenderingContext: function WebGLRenderingContext() {{}},
}};
globalThis.document = {{
  createElement() {{
    return {{
      getContext(kind) {{
        getContextCalls += 1;
        return {{
          getExtension(ext) {{
            if (ext === "WEBGL_lose_context") {{
              return {{ loseContext() {{ loseContextCalls += 1; }} }};
            }}
            return null;
          }},
        }};
      }},
    }};
  }},
  addEventListener(evt) {{
    if (evt === "DOMContentLoaded") domContentLoadedListeners += 1;
  }},
}};

const mod = await import({json.dumps(three_uri)});
const first = mod.hasWebGL();
const second = mod.hasWebGL();

const out = {{
  exports: Object.keys(mod).sort(),
  first,
  second,
  matchMediaCalls,
  getContextCalls,
  loseContextCalls,
  domContentLoadedListeners,
}};
(typeof print === "function" ? print : console.log)(JSON.stringify(out));
"""
    res = _run_js_module(driver, tmp_path)
    assert res["exports"] == ["hasWebGL", "initCapabilitySpace3D", "initSupplyChain3D"]
    assert res["first"] is True
    assert res["second"] is True
    assert res["matchMediaCalls"] == 1
    assert res["getContextCalls"] == 1
    assert res["loseContextCalls"] == 1
    assert res["domContentLoadedListeners"] == 0
