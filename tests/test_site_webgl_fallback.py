"""Regression tests for WebGL initialization guards and unavailable 3D fallbacks."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SITE_DIR = REPO_ROOT / "site"
INDEX_HTML = SITE_DIR / "index.html"
METHODOLOGY_HTML = SITE_DIR / "methodology.html"
THREE_JS = SITE_DIR / "assets" / "spof-three.js"
LOADER_JS = SITE_DIR / "assets" / "spof-three-loader.js"
STYLES_CSS = SITE_DIR / "assets" / "styles.css"
I18N_JS = SITE_DIR / "assets" / "i18n.js"
COMMON_JS = SITE_DIR / "assets" / "common.js"

JSC_BINARY = Path(
    "/System/Library/Frameworks/JavaScriptCore.framework/Versions/Current/Helpers/jsc"
)


def _find_js_runtime() -> tuple[str, str] | None:
    node = shutil.which("node")
    if node:
        return ("node", node)
    if JSC_BINARY.is_file():
        return ("jsc", str(JSC_BINARY))
    return None


def _stage_esm_assets(tmp_path: Path) -> tuple[Path, Path]:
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


def test_webgl_renderer_calls_are_guarded_and_css_disables_tabs() -> None:
    """All WebGLRenderer constructions must go through createWebGLRenderer and styles must support disabled tabs."""
    three_src = THREE_JS.read_text(encoding="utf-8")
    css_src = STYLES_CSS.read_text(encoding="utf-8")
    index_src = INDEX_HTML.read_text(encoding="utf-8")

    # Exactly one `new THREE.WebGLRenderer(` call, inside createWebGLRenderer
    direct_calls = re.findall(r"new\s+THREE\.WebGLRenderer\s*\(", three_src)
    assert len(direct_calls) == 1, (
        f"Expected 1 guarded WebGLRenderer call, found {len(direct_calls)}"
    )
    assert "function createWebGLRenderer(" in three_src
    helper_calls = re.findall(r"createWebGLRenderer\s*\(", three_src)
    # 1 definition + 2 call sites (initSupplyChain3D, initCapabilitySpace3D)
    assert len(helper_calls) >= 3, (
        f"Expected createWebGLRenderer to be used in all 3D initializers, found {len(helper_calls)}"
    )
    assert "webglcontextlost" in three_src

    # CSS disabled tab styling & fallback visibility rules
    assert ".tab-btn:disabled" in css_src
    assert ".tab-btn:hover:not(:disabled)" in css_src
    assert ".three-inline-note" in css_src
    assert ".three-fallback[hidden]" in css_src
    assert ".three-stage.is-fallback" in css_src

    # Defensive markup in index.html
    assert 'id="cap-3d-unavailable-note"' in index_src
    assert 'id="pareto-3d-fallback"' in index_src
    assert "data-cap-back-2d" in index_src


def test_i18n_contains_en_and_zh_webgl_fallback_keys(tmp_path: Path) -> None:
    """All WebGL fallback i18n keys must exist and be non-empty in both EN and ZH dictionaries."""
    i18n_src = I18N_JS.read_text(encoding="utf-8")
    required_keys = [
        "home.cap3d.unavailableInline",
        "home.cap3d.unavailableTitle",
        "home.cap3d.fallbackMsg",
        "home.cap3d.contextLost",
        "home.cap3d.back2d",
        "home.3d.unavailableTitle",
        "meth.3d.webglUnavailable",
        "meth.3d.webglLost",
    ]
    driver = f"""
const emit = typeof print === "function" ? print : console.log.bind(console);
globalThis.window = {{
  location: {{ search: "", href: "http://localhost/" }},
  addEventListener() {{}},
  dispatchEvent() {{}},
}};
globalThis.localStorage = {{
  getItem() {{ return null; }},
  setItem() {{}},
}};
globalThis.document = {{
  documentElement: {{ lang: "en" }},
  body: {{ getAttribute() {{ return null; }} }},
  querySelectorAll() {{ return []; }},
  addEventListener() {{}},
}};
(new Function("window", "document", "localStorage", {json.dumps(i18n_src)}))(
  globalThis.window,
  globalThis.document,
  globalThis.localStorage
);
const dict = globalThis.window.SPOF_I18N.DICT;
const keys = {json.dumps(required_keys)};
const result = {{}};
for (const k of keys) {{
  result[k] = {{ en: dict.en[k] || null, zh: dict.zh[k] || null }};
}}
emit(JSON.stringify(result));
"""
    res = _run_js_module(driver, tmp_path)
    for key in required_keys:
        assert res[key]["en"], f"Missing EN i18n key: {key}"
        assert res[key]["zh"], f"Missing ZH i18n key: {key}"
        assert res[key]["en"] != res[key]["zh"], (
            f"EN and ZH should be localized for {key}"
        )


def test_create_webgl_renderer_catches_errors_and_returns_null(tmp_path: Path) -> None:
    """initSupplyChain3D and initCapabilitySpace3D must catch WebGLRenderer errors and return null."""
    _, three_copy = _stage_esm_assets(tmp_path)
    three_uri = three_copy.resolve().as_uri()
    driver = f"""
const emit = typeof print === "function" ? print : console.log.bind(console);
let canvasCount = 0;
const stage = {{
  clientWidth: 640,
  clientHeight: 370,
  querySelector() {{ return null; }},
  insertBefore() {{}},
}};
globalThis.window = {{
  WebGLRenderingContext: function() {{}},
  devicePixelRatio: 1,
  addEventListener() {{}},
}};
globalThis.document = {{
  getElementById(id) {{ return id === "stage-a" || id === "stage-b" ? stage : null; }},
  createElement() {{
    canvasCount += 1;
    // 1st canvas is the hasWebGL() probe (succeeds); subsequent canvases throw inside WebGLRenderer
    if (canvasCount === 1) {{
      return {{
        getContext() {{ return {{ getExtension: () => null }}; }},
        style: {{}},
      }};
    }}
    return {{
      getContext() {{ throw new Error("Simulated WebGLRenderer failure"); }},
      addEventListener() {{}},
      style: {{}},
    }};
  }},
  addEventListener() {{}},
}};
const mod = await import({json.dumps(three_uri)});
const capRes = mod.initCapabilitySpace3D("stage-a");
const supplyRes = mod.initSupplyChain3D("stage-b");
emit(JSON.stringify({{
  capIsNull: capRes === null,
  supplyIsNull: supplyRes === null,
  hasWebGLAfterFail: mod.hasWebGL(),
}}));
"""
    res = _run_js_module(driver, tmp_path)
    assert res["capIsNull"] is True
    assert res["supplyIsNull"] is True
    assert res["hasWebGLAfterFail"] is False


def test_index_and_methodology_webgl_fallback_runtime(tmp_path: Path) -> None:
    """Verify disabled controls, visible 2D plot, runtime context loss recovery, and langchange sync."""
    loader_copy, _ = _stage_esm_assets(tmp_path)
    loader_uri = loader_copy.resolve().as_uri()
    common_src = COMMON_JS.read_text(encoding="utf-8")
    i18n_src = I18N_JS.read_text(encoding="utf-8")

    driver = f"""
const emit = typeof print === "function" ? print : console.log.bind(console);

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
    disabled: false,
    hidden: Object.prototype.hasOwnProperty.call(attrs, "hidden"),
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
      if (this.disabled) return;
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

let currentLang = "en";
const winListeners = {{}};
globalThis.localStorage = {{
  getItem() {{ return currentLang; }},
  setItem(k, v) {{ if (k === "spof-lang") currentLang = v; }},
}};
globalThis.window = {{
  location: {{ search: "", href: "http://localhost/" }},
  WebGLRenderingContext: function() {{}},
  addEventListener(evt, fn) {{
    winListeners[evt] = winListeners[evt] || [];
    winListeners[evt].push(fn);
  }},
  dispatchEvent(evt) {{
    for (const fn of winListeners[evt.type] || []) fn(evt);
  }},
}};
globalThis.CustomEvent = class {{
  constructor(type, init = {{}}) {{ this.type = type; this.detail = init.detail; }}
}};
globalThis.requestAnimationFrame = (cb) => {{ cb(16); return 1; }};
globalThis.cancelAnimationFrame = () => {{}};

let byId = {{}};
let explorerCards = [];
let webglContextAvailable = false;

globalThis.document = {{
  readyState: "loading",
  hidden: false,
  documentElement: {{ lang: "en" }},
  body: {{ getAttribute() {{ return null; }} }},
  getElementById(id) {{ return byId[id] || null; }},
  querySelector(sel) {{ return null; }},
  querySelectorAll(sel) {{
    if (sel === "[data-spof-3d-explorer]") return explorerCards;
    return [];
  }},
  createElement(tag) {{
    const el = makeEl(tag);
    if (tag === "canvas") {{
      el.getContext = () => (webglContextAvailable ? {{ getExtension: () => null }} : null);
    }}
    return el;
  }},
  addEventListener() {{}},
}};

(new Function("window", "document", "localStorage", {json.dumps(i18n_src)}))(
  globalThis.window,
  globalThis.document,
  globalThis.localStorage
);
(new Function("window", "document", {json.dumps(common_src)}))(
  globalThis.window,
  globalThis.document
);

const loader = await import({json.dumps(loader_uri)});

// --- Scenario 1: WebGL unavailable on initial load (index.html + methodology.html) ---
const btn2d = makeEl("button", {{ class: "tab-btn active", "data-cap-view": "2d", "aria-pressed": "true" }});
const btn3d = makeEl("button", {{ class: "tab-btn", "data-cap-view": "3d", "aria-pressed": "false" }});
const capViewTabs = makeEl("div", {{ class: "tabs", role: "group" }}, "cap-view-tabs");
capViewTabs.appendChild(btn2d);
capViewTabs.appendChild(btn3d);
const inlineNote = makeEl("span", {{ class: "three-inline-note", hidden: "" }}, "cap-3d-unavailable-note");
const wrap2d = makeEl("div", {{}}, "cap-view-2d");
const wrap3d = makeEl("div", {{}}, "cap-view-3d");
wrap3d.style.display = "none";
const xaxisTabs = makeEl("div", {{}}, "xaxis-tabs");
const paretoStage = makeEl("div", {{ class: "three-stage compact" }}, "pareto-3d-stage");
const paretoHint = makeEl("div", {{ class: "three-hud-hint" }});
const reset3dBtn = makeEl("button", {{}}, "btn-cap3d-reset");
const fallbackPanel = makeEl("div", {{ class: "three-fallback three-fallback-panel", hidden: "" }}, "pareto-3d-fallback");
const fallbackMsg = makeEl("p", {{ class: "three-fallback-msg" }});
const back2dBtn = makeEl("button", {{ "data-cap-back-2d": "" }});
fallbackPanel.appendChild(fallbackMsg);
fallbackPanel.appendChild(back2dBtn);
paretoStage.appendChild(paretoHint);
paretoStage.appendChild(reset3dBtn);
paretoStage.appendChild(fallbackPanel);

const methCard = makeEl("div", {{ "data-spof-3d-explorer": "" }});
const methStage = makeEl("div", {{ class: "three-stage" }}, "meth-3d-stage");
methStage.dataset.initialMode = "d3";
const methHint = makeEl("div", {{ class: "three-hud-hint" }});
const methStatus = makeEl("div", {{ class: "three-hud-status" }});
methStage.appendChild(methHint);
methStage.appendChild(methStatus);
const mD2 = makeEl("button", {{ class: "tab-btn", "data-3d-mode": "d2" }});
const mD3 = makeEl("button", {{ class: "tab-btn active", "data-3d-mode": "d3" }});
const mOutage = makeEl("button", {{ "data-3d-outage": "" }});
const mReset = makeEl("button", {{ "data-3d-reset": "" }});
[mD2, mD3, mOutage, mReset, methStage].forEach((c) => methCard.appendChild(c));

byId = {{
  "cap-view-tabs": capViewTabs,
  "cap-3d-unavailable-note": inlineNote,
  "cap-view-2d": wrap2d,
  "cap-view-3d": wrap3d,
  "xaxis-tabs": xaxisTabs,
  "pareto-3d-stage": paretoStage,
  "btn-cap3d-reset": reset3dBtn,
  "pareto-3d-fallback": fallbackPanel,
  "meth-3d-stage": methStage,
}};
explorerCards = [methCard];
webglContextAvailable = false;

let importCalled = 0;
loader.initCapabilitySpaceSwitcher({{ importer: async () => {{ importCalled++; return {{}}; }} }});
loader.initSupplyChainExplorers({{ importer: async () => {{ importCalled++; return {{}}; }} }});

btn3d.click();

const methFallbackEn = methStage.querySelector(".three-fallback")?.textContent || "";
const capTitleEn = btn3d.getAttribute("title") || "";
const inlineEn = inlineNote.textContent;
const methTitleEn = mOutage.getAttribute("title") || "";

// Switch language to ZH and verify sync
globalThis.window.SPOF_I18N.setLang("zh");
const methFallbackZh = methStage.querySelector(".three-fallback")?.textContent || "";
const capTitleZh = btn3d.getAttribute("title") || "";
const inlineZh = inlineNote.textContent;
const methTitleZh = mOutage.getAttribute("title") || "";
globalThis.window.SPOF_I18N.setLang("en");

// --- Scenario 2: Runtime webglcontextlost while in 3D space ---
const btn2dR = makeEl("button", {{ class: "tab-btn active", "data-cap-view": "2d", "aria-pressed": "true" }});
const btn3dR = makeEl("button", {{ class: "tab-btn", "data-cap-view": "3d", "aria-pressed": "false" }});
const capTabsR = makeEl("div", {{ class: "tabs", role: "group" }}, "cap-view-tabs");
capTabsR.appendChild(btn2dR);
capTabsR.appendChild(btn3dR);
const inlineNoteR = makeEl("span", {{ class: "three-inline-note", hidden: "" }}, "cap-3d-unavailable-note");
const wrap2dR = makeEl("div", {{}}, "cap-view-2d");
const wrap3dR = makeEl("div", {{}}, "cap-view-3d");
wrap3dR.style.display = "none";
const xaxisTabsR = makeEl("div", {{}}, "xaxis-tabs");
const stageR = makeEl("div", {{ class: "three-stage compact" }}, "pareto-3d-stage");
const hintR = makeEl("div", {{ class: "three-hud-hint" }});
const resetR = makeEl("button", {{}}, "btn-cap3d-reset");
const panelR = makeEl("div", {{ class: "three-fallback three-fallback-panel", hidden: "" }}, "pareto-3d-fallback");
const msgR = makeEl("p", {{ class: "three-fallback-msg" }});
const backBtnR = makeEl("button", {{ "data-cap-back-2d": "" }});
panelR.appendChild(msgR);
panelR.appendChild(backBtnR);
stageR.appendChild(hintR);
stageR.appendChild(resetR);
stageR.appendChild(panelR);

byId = {{
  "cap-view-tabs": capTabsR,
  "cap-3d-unavailable-note": inlineNoteR,
  "cap-view-2d": wrap2dR,
  "cap-view-3d": wrap3dR,
  "xaxis-tabs": xaxisTabsR,
  "pareto-3d-stage": stageR,
  "btn-cap3d-reset": resetR,
  "pareto-3d-fallback": panelR,
}};
webglContextAvailable = true;
loader.resetThreeModuleCache();
loader.resetWebGLCache();

let triggerContextLost = null;
loader.initCapabilitySpaceSwitcher({{
  importer: async () => ({{
    initCapabilitySpace3D(_id, opts) {{
      triggerContextLost = opts.onContextLost;
      return {{ setActive() {{}}, resize() {{}}, reset() {{}} }};
    }},
  }}),
}});

btn3dR.click();
for (let i = 0; i < 6; i++) await Promise.resolve();
const in3dBeforeLoss = wrap3dR.style.display === "" && wrap2dR.style.display === "none";

triggerContextLost();
const afterLoss = {{
  panelVisible: !panelR.hidden,
  wrap3dVisible: wrap3dR.style.display === "",
  wrap2dHidden: wrap2dR.style.display === "none",
  msgText: msgR.textContent,
  hintHidden: hintR.hidden,
  resetHidden: resetR.hidden,
  btn2dActive: btn2dR.classList.contains("active"),
  btn2dPressed: btn2dR.getAttribute("aria-pressed"),
  btn3dActive: btn3dR.classList.contains("active"),
  btn3dPressed: btn3dR.getAttribute("aria-pressed"),
  btn3dDisabled: btn3dR.disabled,
  inlineNoteVisible: !inlineNoteR.hidden,
}};

backBtnR.click();
const afterBack2d = {{
  wrap2dVisible: wrap2dR.style.display === "",
  wrap3dHidden: wrap3dR.style.display === "none",
  xaxisVisible: xaxisTabsR.style.display === "",
  btn2dActive: btn2dR.classList.contains("active"),
  btn2dPressed: btn2dR.getAttribute("aria-pressed"),
  btn3dPressed: btn3dR.getAttribute("aria-pressed"),
}};

emit(JSON.stringify({{
  importCalled,
  s1: {{
    btn3dDisabled: btn3d.disabled,
    btn3dAriaDisabled: btn3d.getAttribute("aria-disabled"),
    wrap2dDisplay: wrap2d.style.display,
    wrap3dDisplay: wrap3d.style.display,
    xaxisDisplay: xaxisTabs.style.display,
    inlineNoteVisible: !inlineNote.hidden,
    inlineEn,
    inlineZh,
    capTitleEn,
    capTitleZh,
    methControlsDisabled: [mD2.disabled, mD3.disabled, mOutage.disabled, mReset.disabled],
    methControlsAriaDisabled: [
      mD2.getAttribute("aria-disabled"),
      mD3.getAttribute("aria-disabled"),
      mOutage.getAttribute("aria-disabled"),
      mReset.getAttribute("aria-disabled"),
    ],
    methHintHidden: methHint.hidden,
    methStatusHidden: methStatus.hidden,
    methFallbackEn,
    methFallbackZh,
    methTitleEn,
    methTitleZh,
  }},
  s2: {{
    in3dBeforeLoss,
    afterLoss,
    afterBack2d,
  }},
}}));
"""
    res = _run_js_module(driver, tmp_path)

    # Scenario 1 assertions
    assert res["importCalled"] == 0, (
        "Should not import Three.js when WebGL is unavailable"
    )
    s1 = res["s1"]
    assert s1["btn3dDisabled"] is True
    assert s1["btn3dAriaDisabled"] == "true"
    assert s1["wrap2dDisplay"] == ""
    assert s1["wrap3dDisplay"] == "none"
    assert s1["xaxisDisplay"] == ""
    assert s1["inlineNoteVisible"] is True
    assert s1["inlineEn"] == "3D unavailable · WebGL required"
    assert "WebGL" in s1["inlineZh"] and s1["inlineZh"] != s1["inlineEn"]
    assert "WebGL" in s1["capTitleEn"]
    assert "WebGL" in s1["capTitleZh"] and s1["capTitleZh"] != s1["capTitleEn"]

    assert s1["methControlsDisabled"] == [True, True, True, True]
    assert s1["methControlsAriaDisabled"] == ["true", "true", "true", "true"]
    assert s1["methHintHidden"] is True
    assert s1["methStatusHidden"] is True
    assert "WebGL" in s1["methFallbackEn"]
    assert (
        "WebGL" in s1["methFallbackZh"] and s1["methFallbackZh"] != s1["methFallbackEn"]
    )
    assert "WebGL" in s1["methTitleEn"]
    assert "WebGL" in s1["methTitleZh"] and s1["methTitleZh"] != s1["methTitleEn"]

    # Scenario 2 assertions
    s2 = res["s2"]
    assert s2["in3dBeforeLoss"] is True
    assert s2["afterLoss"]["panelVisible"] is True
    assert s2["afterLoss"]["wrap3dVisible"] is True
    assert s2["afterLoss"]["wrap2dHidden"] is True
    assert "WebGL" in s2["afterLoss"]["msgText"]
    assert s2["afterLoss"]["hintHidden"] is True
    assert s2["afterLoss"]["resetHidden"] is True
    assert s2["afterLoss"]["btn2dActive"] is False
    assert s2["afterLoss"]["btn2dPressed"] == "false"
    assert s2["afterLoss"]["btn3dActive"] is False
    assert s2["afterLoss"]["btn3dPressed"] == "false"
    assert s2["afterLoss"]["btn3dDisabled"] is True
    assert s2["afterLoss"]["inlineNoteVisible"] is True
    assert s2["afterBack2d"]["wrap2dVisible"] is True
    assert s2["afterBack2d"]["wrap3dHidden"] is True
    assert s2["afterBack2d"]["xaxisVisible"] is True
    assert s2["afterBack2d"]["btn2dActive"] is True
    assert s2["afterBack2d"]["btn2dPressed"] == "true"
    assert s2["afterBack2d"]["btn3dPressed"] == "false"


def test_index_load_creates_zero_webgl_contexts_and_memoizes_probe(
    tmp_path: Path,
) -> None:
    """Loading index.html must not create any WebGL contexts, and hasWebGL() must be memoized."""
    loader_copy, _ = _stage_esm_assets(tmp_path)
    loader_uri = loader_copy.resolve().as_uri()
    common_src = COMMON_JS.read_text(encoding="utf-8")

    driver = f"""
const emit = typeof print === "function" ? print : console.log.bind(console);
let webglContextCreations = 0;
let loseContextCalls = 0;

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
    disabled: false,
    hidden: Object.prototype.hasOwnProperty.call(attrs, "hidden"),
    getAttribute(name) {{
      return Object.prototype.hasOwnProperty.call(attrMap, name) ? attrMap[name] : null;
    }},
    setAttribute(name, val) {{ attrMap[name] = String(val); }},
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
    appendChild(child) {{ child.parentNode = this; this.children.push(child); return child; }},
    addEventListener(evt, fn) {{ (listeners[evt] = listeners[evt] || []).push(fn); }},
    click() {{ if (!this.disabled) for (const fn of listeners.click || []) fn({{ target: el }}); }},
    querySelector(sel) {{ return this.querySelectorAll(sel)[0] || null; }},
    querySelectorAll(sel) {{
      const matches = [];
      const walk = (node) => {{
        for (const ch of node.children) {{
          if (
            (sel.startsWith(".") && ch.classList.contains(sel.slice(1))) ||
            (sel.startsWith("[") && sel.endsWith("]") && ch.getAttribute(sel.slice(1, -1)) !== null)
          ) matches.push(ch);
          walk(ch);
        }}
      }};
      walk(this);
      return matches;
    }},
  }};
  return el;
}}

const btn2d = makeEl("button", {{ class: "tab-btn active", "data-cap-view": "2d", "aria-pressed": "true" }});
const btn3d = makeEl("button", {{ class: "tab-btn", "data-cap-view": "3d", "aria-pressed": "false" }});
const capViewTabs = makeEl("div", {{ class: "tabs", role: "group" }}, "cap-view-tabs");
capViewTabs.appendChild(btn2d);
capViewTabs.appendChild(btn3d);
const paretoStage = makeEl("div", {{ class: "three-stage compact" }}, "pareto-3d-stage");
const wrap2d = makeEl("div", {{}}, "cap-view-2d");
const wrap3d = makeEl("div", {{}}, "cap-view-3d");
wrap3d.style.display = "none";

const byId = {{
  "cap-view-tabs": capViewTabs,
  "pareto-3d-stage": paretoStage,
  "cap-view-2d": wrap2d,
  "cap-view-3d": wrap3d,
}};

globalThis.window = {{
  WebGLRenderingContext: function() {{}},
  addEventListener() {{}},
}};
globalThis.document = {{
  readyState: "loading",
  hidden: false,
  getElementById(id) {{ return byId[id] || null; }},
  querySelector() {{ return null; }},
  querySelectorAll() {{ return []; }},
  createElement(tag) {{
    const el = makeEl(tag);
    if (tag === "canvas") {{
      el.getContext = (kind) => {{
        if (kind === "webgl2" || kind === "webgl") {{
          webglContextCreations += 1;
          return {{
            getExtension(ext) {{
              if (ext === "WEBGL_lose_context") {{
                return {{ loseContext() {{ loseContextCalls += 1; }} }};
              }}
              return null;
            }},
          }};
        }}
        return null;
      }};
    }}
    return el;
  }},
  addEventListener() {{}},
}};

(new Function("window", "document", {json.dumps(common_src)}))(globalThis.window, globalThis.document);
const loader = await import({json.dumps(loader_uri)});

// Simulate index.html boot (no [data-spof-3d-explorer] cards, has #pareto-3d-stage)
loader.initSupplyChainExplorers();
loader.initCapabilitySpaceSwitcher();
const contextsAfterIndexLoad = webglContextCreations;

// Subsequent hasWebGL() calls must be memoized
const firstProbe = loader.hasWebGL();
const secondProbe = loader.hasWebGL();

emit(JSON.stringify({{
  contextsAfterIndexLoad,
  firstProbe,
  secondProbe,
  totalContextsAfterTwoProbes: webglContextCreations,
  loseContextCalls,
}}));
"""
    res = _run_js_module(driver, tmp_path)
    assert res["contextsAfterIndexLoad"] == 0, (
        "index.html load must not create WebGL contexts"
    )
    assert res["firstProbe"] is True
    assert res["secondProbe"] is True
    assert res["totalContextsAfterTwoProbes"] == 1, "hasWebGL() must be memoized"
    assert res["loseContextCalls"] == 1
