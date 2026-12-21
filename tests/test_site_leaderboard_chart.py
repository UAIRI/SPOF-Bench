"""Regression tests for 2D leaderboard chart empty state, synced legend, and label overlap."""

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
COMMON_JS = SITE_DIR / "assets" / "common.js"
I18N_JS = SITE_DIR / "assets" / "i18n.js"
LEADERBOARD_JS = SITE_DIR / "assets" / "leaderboard.js"
THREE_JS = SITE_DIR / "assets" / "spof-three.js"
BENCHMARK_DATA_JSON = SITE_DIR / "data" / "benchmark_data.json"
REPLAYS_INDEX_JSON = SITE_DIR / "data" / "replays_index.json"
REPLAYS_DATA_JSON = SITE_DIR / "data" / "replays_data.json"
REPLAYS_DIR = SITE_DIR / "data" / "replays"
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


def _run_js_script(script_body: str, tmp_path: Path) -> dict:
    """Execute a JS driver script in Node.js (preferred) or macOS JavaScriptCore."""
    runtime = _find_js_runtime()
    if runtime is None:
        pytest.skip("Neither Node.js nor JavaScriptCore runtime is available")
    _kind, binary = runtime
    shim = r"""
const __emit = typeof print === "function" ? print : console.log;
if (typeof globalThis.console === "undefined") {
  globalThis.console = { log: __emit, error: __emit, warn: __emit };
}
if (typeof globalThis.clearTimeout === "undefined") {
  globalThis.clearTimeout = function () {};
}
if (typeof globalThis.setTimeout === "undefined") {
  globalThis.setTimeout = function (fn) { Promise.resolve().then(fn); return 0; };
}
if (typeof globalThis.URLSearchParams === "undefined") {
  globalThis.URLSearchParams = class URLSearchParams {
    constructor(search = "") {
      this._map = new Map();
      const s = String(search || "").replace(/^\?/, "");
      if (s) {
        for (const part of s.split("&")) {
          if (!part) continue;
          const [k, v = ""] = part.split("=");
          this._map.set(decodeURIComponent(k), decodeURIComponent(v));
        }
      }
    }
    has(k) { return this._map.has(k); }
    get(k) { return this._map.has(k) ? this._map.get(k) : null; }
    set(k, v) { this._map.set(String(k), String(v)); }
    delete(k) { this._map.delete(String(k)); }
    toString() {
      return [...this._map.entries()]
        .map(([k, v]) => `${encodeURIComponent(k)}=${encodeURIComponent(v)}`)
        .join("&");
    }
  };
}
if (typeof globalThis.URL === "undefined") {
  globalThis.URL = class URL {
    constructor(href) {
      const str = String(href || "http://localhost/");
      const qIdx = str.indexOf("?");
      const hIdx = str.indexOf("#");
      this.href = str;
      this.search = qIdx >= 0 ? str.slice(qIdx, hIdx >= 0 && hIdx > qIdx ? hIdx : undefined) : "";
      this.hash = hIdx >= 0 ? str.slice(hIdx) : "";
      this.pathname = "/";
      this.searchParams = new URLSearchParams(this.search);
    }
    toString() {
      const qs = this.searchParams.toString();
      return `http://localhost${this.pathname}${qs ? `?${qs}` : ""}${this.hash}`;
    }
  };
}
if (typeof globalThis.CustomEvent === "undefined") {
  globalThis.CustomEvent = class CustomEvent {
    constructor(type, init) {
      this.type = type;
      this.detail = init && init.detail;
    }
  };
}
"""
    driver_path = tmp_path / "driver.js"
    driver_path.write_text(shim + "\n" + script_body, encoding="utf-8")
    proc = subprocess.run([binary, str(driver_path)], capture_output=True, text=True)
    if proc.returncode != 0:
        raise AssertionError(
            f"JS driver failed ({binary}, rc={proc.returncode}):\n{proc.stderr}\n{proc.stdout}"
        )
    lines = [line for line in proc.stdout.splitlines() if line.strip()]
    assert lines, f"JS driver produced no output (stderr={proc.stderr!r})"
    return json.loads(lines[-1])


def test_index_html_has_pareto_legend_items_id() -> None:
    """Footer legend container in site/index.html must expose id='pareto-legend-items'."""
    html = INDEX_HTML.read_text(encoding="utf-8")
    assert re.search(
        r'<div[^>]*class="[^"]*legend-items[^"]*"[^>]*id="pareto-legend-items"', html
    ) or re.search(
        r'<div[^>]*id="pareto-legend-items"[^>]*class="[^"]*legend-items[^"]*"', html
    )


def test_nice_bounds_empty_and_non_finite_inputs(tmp_path: Path) -> None:
    """niceBounds([]) must return finite bounds and non-empty finite ticks across clamp configs."""
    common_src = COMMON_JS.read_text(encoding="utf-8")
    lb_src = LEADERBOARD_JS.read_text(encoding="utf-8")
    script = f"""
globalThis.document = {{
  addEventListener() {{}},
  getElementById() {{ return null; }},
  querySelectorAll() {{ return []; }},
}};
globalThis.window = {{
  document: globalThis.document,
  addEventListener() {{}},
}};
{common_src}
{lb_src}
const {{ niceBounds }} = window.SPOF_LEADERBOARD_UTILS;
const results = {{
  probeEmpty: niceBounds([], 0.12, 40, 0, 100),
  unclampedEmpty: niceBounds([], 0.18, 200),
  minClampedEmpty: niceBounds([], 0.1, 50, 0, undefined),
  maxClampedEmpty: niceBounds([], 0.1, 50, undefined, 100),
  nanOnly: niceBounds([NaN, Infinity, -Infinity, null], 0.12, 40, 0, 100),
}};
__emit(JSON.stringify(results));
"""
    res = _run_js_script(script, tmp_path)

    for name, bounds in res.items():
        assert isinstance(bounds["min"], (int, float)), f"{name}: min is not numeric"
        assert isinstance(bounds["max"], (int, float)), f"{name}: max is not numeric"
        assert bounds["max"] > bounds["min"], f"{name}: max must exceed min"
        ticks = bounds["ticks"]
        assert isinstance(ticks, list) and len(ticks) >= 2, (
            f"{name}: ticks must be non-empty"
        )
        assert all(isinstance(v, (int, float)) for v in ticks), (
            f"{name}: all ticks must be finite"
        )

    assert res["probeEmpty"]["min"] == 0
    assert res["probeEmpty"]["max"] == 100
    assert res["probeEmpty"]["ticks"] == [0, 20, 40, 60, 80, 100]
    assert res["nanOnly"]["ticks"] == [0, 20, 40, 60, 80, 100]


def test_pareto_empty_state_legend_sync_lang_and_label_non_overlap(
    tmp_path: Path,
) -> None:
    """Verify empty state, legend sync, marker sizing, CJK width, and 0 overlaps across all 144 EN/ZH chart views."""
    common_src = COMMON_JS.read_text(encoding="utf-8")
    i18n_src = I18N_JS.read_text(encoding="utf-8")
    lb_src = LEADERBOARD_JS.read_text(encoding="utf-8")
    bundle_json = json.dumps(common_src + "\n" + i18n_src + "\n" + lb_src)
    data_json = BENCHMARK_DATA_JSON.read_text(encoding="utf-8")

    driver = f"""
const rawData = {data_json};

function makeClassList(initial = []) {{
  const set = new Set(initial);
  return {{
    add(c) {{ set.add(c); }},
    remove(c) {{ set.delete(c); }},
    contains(c) {{ return set.has(c); }},
    toggle(c, force) {{
      if (force === undefined) {{
        if (set.has(c)) {{ set.delete(c); return false; }}
        set.add(c); return true;
      }}
      if (force) set.add(c); else set.delete(c);
      return Boolean(force);
    }},
  }};
}}

function makeButton(attrName, attrVal, active = false) {{
  const listeners = {{}};
  const attrs = {{ [attrName]: attrVal, "aria-pressed": active ? "true" : "false" }};
  return {{
    classList: makeClassList(active ? ["tab-btn", "active"] : ["tab-btn"]),
    getAttribute(k) {{ return Object.prototype.hasOwnProperty.call(attrs, k) ? attrs[k] : null; }},
    setAttribute(k, v) {{ attrs[k] = String(v); }},
    addEventListener(evt, fn) {{ (listeners[evt] = listeners[evt] || []).push(fn); }},
    click() {{ for (const fn of listeners.click || []) fn(); }},
  }};
}}

function makeTabGroup(id, attrName, values, initialVal) {{
  const btns = values.map((v) => makeButton(attrName, v, v === initialVal));
  return {{
    id,
    buttons: btns,
    querySelectorAll() {{ return btns; }},
    activeValue() {{
      const b = btns.find((x) => x.classList.contains("active"));
      return b ? b.getAttribute(attrName) : null;
    }},
    clickValue(val) {{
      const b = btns.find((x) => x.getAttribute(attrName) === val);
      if (!b) throw new Error(`Button ${{val}} not found in ${{id}}`);
      b.click();
    }},
  }};
}}

function makeHost() {{
  let html = "";
  let actionButtons = {{}};
  return {{
    get innerHTML() {{ return html; }},
    set innerHTML(val) {{
      html = String(val);
      actionButtons = {{}};
      const re = /data-empty-action="([^"]+)"/g;
      let m;
      while ((m = re.exec(html)) !== null) {{
        const action = m[1];
        const listeners = {{}};
        actionButtons[action] = {{
          addEventListener(evt, fn) {{ (listeners[evt] = listeners[evt] || []).push(fn); }},
          click() {{ for (const fn of listeners.click || []) fn(); }},
        }};
      }}
    }},
    querySelector(sel) {{
      const match = sel.match(/\\[data-empty-action="([^"]+)"\\]/);
      if (match) return actionButtons[match[1]] || null;
      return null;
    }},
    querySelectorAll() {{ return []; }},
  }};
}}

async function runSuite(dataOverride) {{
  const xaxisGroup = makeTabGroup(
    "xaxis-tabs",
    "data-xaxis",
    ["trapsel", "actrec", "probe", "d3", "cost", "tokens"],
    "trapsel"
  );
  const splitGroup = makeTabGroup("split-tabs", "data-split", ["all", "d2", "d3", "cold"], "all");
  const protocolGroup = makeTabGroup("protocol-tabs", "data-protocol", ["all", "llm", "dm", "dm_fullctx"], "all");

  const paretoHost = makeHost();
  const legendHost = makeHost();
  const tooltipEl = {{ classList: makeClassList(["chart-tooltip"]), style: {{}}, innerHTML: "" }};
  const theadEl = {{ innerHTML: "", querySelectorAll() {{ return []; }}, querySelector() {{ return null; }} }};
  const tbodyEl = {{ innerHTML: "", querySelectorAll() {{ return []; }} }};
  const refStripEl = {{ innerHTML: "" }};

  const byId = {{
    "pareto-chart-container": paretoHost,
    "pareto-legend-items": legendHost,
    "pareto-tooltip": tooltipEl,
    "lb-thead": theadEl,
    "lb-tbody": tbodyEl,
    "lb-ref-strip": refStripEl,
    "xaxis-tabs": xaxisGroup,
    "split-tabs": splitGroup,
    "protocol-tabs": protocolGroup,
  }};

  const docListeners = {{}};
  const winListeners = {{}};
  const doc = {{
    documentElement: {{ lang: "en" }},
    body: {{ getAttribute() {{ return null; }} }},
    title: "",
    activeElement: null,
    addEventListener(evt, fn) {{ (docListeners[evt] = docListeners[evt] || []).push(fn); }},
    getElementById(id) {{ return byId[id] || null; }},
    querySelector(sel) {{
      if (sel.startsWith("#")) return byId[sel.slice(1)] || null;
      return null;
    }},
    querySelectorAll() {{ return []; }},
  }};

  const win = {{
    document: doc,
    location: {{ href: "http://localhost/", search: "" }},
    history: {{ replaceState() {{}} }},
    localStorage: {{ getItem() {{ return null; }}, setItem() {{}} }},
    addEventListener(evt, fn) {{ (winListeners[evt] = winListeners[evt] || []).push(fn); }},
    dispatchEvent(evt) {{
      for (const fn of winListeners[evt.type] || []) fn(evt);
    }},
  }};

  globalThis.document = doc;
  globalThis.window = win;
  globalThis.localStorage = win.localStorage;
  globalThis.fetch = async () => ({{ ok: true, status: 200, json: async () => dataOverride }});

  const runCode = new Function({bundle_json});
  runCode();

  for (const fn of docListeners.DOMContentLoaded || []) fn();
  await new Promise((r) => setTimeout(r, 10));
  await Promise.resolve();
  await Promise.resolve();

  return {{
    win,
    xaxisGroup,
    splitGroup,
    protocolGroup,
    paretoHost,
    legendHost,
  }};
}}

function parseSvgGeometry(svgHtml) {{
  const pills = [
    ...svgHtml.matchAll(
      /<g class="pareto-landmark-pill" data-key="([^"]+)" data-xmin="([^"]+)" data-xmax="([^"]+)" data-ymin="([^"]+)" data-ymax="([^"]+)">/g
    ),
  ].map((m) => ({{
    key: m[1],
    xMin: parseFloat(m[2]),
    xMax: parseFloat(m[3]),
    yMin: parseFloat(m[4]),
    yMax: parseFloat(m[5]),
  }}));

  const markers = [
    ...svgHtml.matchAll(
      /<g class="pareto-node" data-key="([^"]+)" data-cx="([^"]+)" data-cy="([^"]+)" data-r="([^"]+)" data-is-dm="([^"]+)" data-frontier="([^"]+)"/g
    ),
  ].map((m) => ({{
    key: m[1],
    kind: m[5] === "1" ? "rounded-square" : "circle",
    cx: parseFloat(m[2]),
    cy: parseFloat(m[3]),
    r: parseFloat(m[4]),
    isFrontier: m[6] === "1",
  }}));

  const refLabels = [
    ...svgHtml.matchAll(/<text class="pareto-ref-label" x="([^"]+)" y="([^"]+)"[^>]*>([^<]*)<\\/text>/g),
  ].map((m) => ({{
    xMin: parseFloat(m[1]),
    xMax: parseFloat(m[1]) + 150,
    yMin: parseFloat(m[2]) - 12,
    yMax: parseFloat(m[2]) + 4,
  }}));

  const hasFrontierLine = svgHtml.includes('class="pareto-frontier-line"');
  const connectorCount = (svgHtml.match(/class="pareto-label-connector"/g) || []).length;

  return {{ labels: pills, markers, refLabels, hasFrontierLine, connectorCount }};
}}

(async () => {{
  const env = await runSuite(rawData);
  const utils = env.win.SPOF_LEADERBOARD_UTILS;

  // 1. Default All Protocols + trapsel: 13 legend items, 5 diamonds, crisp viewBox
  const defaultSvgHtml = env.paretoHost.innerHTML;
  const defaultLegendCount = (env.legendHost.innerHTML.match(/class="legend-item"/g) || []).length;
  const defaultDiamondCount = (env.legendHost.innerHTML.match(/model-dot-diamond/g) || []).length;

  // 1b. CJK-aware width check
  const cjkWidth = utils.estimateTextWidth("+$382k · 决策型模型", 6.7, 12.4);
  const asciiWidth = utils.estimateTextWidth("+$382k · 12345", 6.7, 12.4);

  // 2. Exhaustive geometric sweep: 2 langs x 4 protocols x 4 splits x 6 X-axes = 192 combos
  let combosChecked = 0;
  const overlapFailures = [];
  const markerOverlapFailures = [];
  const refOverlapFailures = [];
  const connectorFailures = [];
  const radiusFailures = [];
  const boundFailures = [];
  const pillDistanceFailures = [];
  let defaultHasFrontier = false;
  let defaultCostHasFrontier = false;

  for (const lang of ["en", "zh"]) {{
    env.win.SPOF_I18N.setLang(lang);
    for (const proto of ["all", "llm", "dm", "dm_fullctx"]) {{
      env.protocolGroup.clickValue(proto);
      for (const split of ["all", "d2", "d3", "cold"]) {{
        env.splitGroup.clickValue(split);
        for (const axis of ["trapsel", "actrec", "probe", "d3", "cost", "tokens"]) {{
          env.xaxisGroup.clickValue(axis);
          combosChecked += 1;
          const combo = `${{lang}}/${{proto}}/${{split}}/${{axis}}`;
          const html = env.paretoHost.innerHTML;
          if (html.includes("Infinity") || html.includes("NaN")) {{
            boundFailures.push(`${{combo}}: contains Infinity or NaN`);
          }}
          const {{ labels, markers, refLabels, hasFrontierLine, connectorCount }} = parseSvgGeometry(html);
          if (lang === "en" && proto === "all" && split === "all" && axis === "trapsel") {{
            defaultHasFrontier = hasFrontierLine;
          }}
          if (lang === "en" && proto === "all" && split === "all" && axis === "cost") {{
            defaultCostHasFrontier = hasFrontierLine;
          }}
          if (connectorCount > 0) {{
            connectorFailures.push(`${{combo}}: unexpected spider-web connector lines (${{connectorCount}})`);
          }}

          for (const mk of markers) {{
            if (mk.r < 11.0 || mk.r > 13.5) {{
              radiusFailures.push(`${{combo}}/${{mk.key}}: badge r=${{mk.r}} out of [11.0, 13.5]`);
            }}
          }}

          const markerByKey = Object.fromEntries(markers.map((mk) => [mk.key, mk]));
          for (const lbl of labels) {{
            if (lbl.xMin < 76 || lbl.xMax > 868 || lbl.yMin < 42 || lbl.yMax > 482) {{
              boundFailures.push(
                `${{combo}}/${{lbl.key}}: pill [${{lbl.xMin.toFixed(1)}},${{lbl.xMax.toFixed(1)}}]x[${{lbl.yMin.toFixed(1)}},${{lbl.yMax.toFixed(1)}}] out of plot`
              );
            }}
            const owner = markerByKey[lbl.key];
            if (owner) {{
              const nx = Math.max(lbl.xMin, Math.min(owner.cx, lbl.xMax));
              const ny = Math.max(lbl.yMin, Math.min(owner.cy, lbl.yMax));
              const edgeDist = Math.hypot(owner.cx - nx, owner.cy - ny) - owner.r;
              if (edgeDist < -0.5 || edgeDist > 28) {{
                pillDistanceFailures.push(
                  `${{combo}}/${{lbl.key}}: detached pill edgeDist=${{edgeDist.toFixed(1)}}px`
                );
              }}
            }}
            for (const rf of refLabels) {{
              if (lbl.xMin < rf.xMax && lbl.xMax > rf.xMin && lbl.yMin < rf.yMax && lbl.yMax > rf.yMin) {{
                refOverlapFailures.push(`${{combo}}/${{lbl.key}} overlaps ref label`);
              }}
            }}
          }}

          for (let i = 0; i < labels.length; i++) {{
            for (let j = i + 1; j < labels.length; j++) {{
              const a = labels[i];
              const b = labels[j];
              if (a.xMin < b.xMax && a.xMax > b.xMin && a.yMin < b.yMax && a.yMax > b.yMin) {{
                overlapFailures.push(`${{combo}}: ${{a.key}} vs ${{b.key}}`);
              }}
            }}
            for (const mk of markers) {{
              const a = labels[i];
              if (mk.key === a.key) continue;
              const nx = Math.max(a.xMin, Math.min(mk.cx, a.xMax));
              const ny = Math.max(a.yMin, Math.min(mk.cy, a.yMax));
              const d = Math.hypot(mk.cx - nx, mk.cy - ny);
              if (d < mk.r + 1.5) {{
                markerOverlapFailures.push(`${{combo}}: pill ${{a.key}} vs badge ${{mk.key}} (d=${{d.toFixed(1)}}, r=${{mk.r}})`);
              }}
            }}
          }}
        }}
      }}
    }}
  }}

  // 3. Test dm_fullctx + probe empty state in EN & ZH
  env.win.SPOF_I18N.setLang("en");
  env.splitGroup.clickValue("all");
  env.protocolGroup.clickValue("dm_fullctx");
  env.xaxisGroup.clickValue("probe");
  const dmProbeEnHtml = env.paretoHost.innerHTML;
  const dmProbeEnLegend = env.legendHost.innerHTML;
  const dmProbeEnLegendItems = (dmProbeEnLegend.match(/class="legend-item"/g) || []).length;

  // Switch to ZH
  env.win.SPOF_I18N.setLang("zh");
  const dmProbeZhHtml = env.paretoHost.innerHTML;
  const dmProbeZhLegend = env.legendHost.innerHTML;

  // Switch back to EN and click "Switch to Backup selectivity"
  env.win.SPOF_I18N.setLang("en");
  env.paretoHost.querySelector('[data-empty-action="trapsel"]').click();
  const afterTrapselAxis = env.xaxisGroup.activeValue();
  const afterTrapselProto = env.protocolGroup.activeValue();
  const afterTrapselLegendItems = (env.legendHost.innerHTML.match(/class="legend-item"/g) || []).length;
  const afterTrapselDiamonds = (env.legendHost.innerHTML.match(/model-dot-diamond/g) || []).length;
  const afterTrapselHasEmpty = env.paretoHost.innerHTML.includes("pareto-empty-overlay");

  // Go back to dm_fullctx + probe and click "Show All Matched Models"
  env.xaxisGroup.clickValue("probe");
  env.paretoHost.querySelector('[data-empty-action="all"]').click();
  const afterAllAxis = env.xaxisGroup.activeValue();
  const afterAllProto = env.protocolGroup.activeValue();
  const afterAllLegendItems = (env.legendHost.innerHTML.match(/class="legend-item"/g) || []).length;
  const afterAllDiamonds = (env.legendHost.innerHTML.match(/model-dot-diamond/g) || []).length;
  const afterAllHasEmpty = env.paretoHost.innerHTML.includes("pareto-empty-overlay");

  // 4. Test generic empty state when All Protocols has 0 probe models
  const noProbeData = JSON.parse(JSON.stringify(rawData));
  for (const m of noProbeData.v07_models) {{
    m.underlying_probe_pct = null;
    if (m.splits) {{
      for (const s of Object.values(m.splits)) s.underlying_probe_pct = null;
    }}
  }}
  const envNoProbe = await runSuite(noProbeData);
  envNoProbe.xaxisGroup.clickValue("probe");
  const allNoProbeHtml = envNoProbe.paretoHost.innerHTML;
  const allNoProbeLegendItems = (envNoProbe.legendHost.innerHTML.match(/class="legend-item"/g) || []).length;

  __emit(JSON.stringify({{
    defaultViewBoxOk: defaultSvgHtml.includes('viewBox="0 0 1000 540"'),
    defaultLegendCount,
    defaultDiamondCount,
    cjkWidth,
    asciiWidth,
    combosChecked,
    overlapFailures,
    markerOverlapFailures,
    refOverlapFailures,
    connectorFailures,
    radiusFailures,
    boundFailures,
    pillDistanceFailures,
    defaultHasFrontier,
    defaultCostHasFrontier,
    dmProbeEnHtml,
    dmProbeEnLegend,
    dmProbeEnLegendItems,
    dmProbeZhHtml,
    dmProbeZhLegend,
    afterTrapselAxis,
    afterTrapselProto,
    afterTrapselLegendItems,
    afterTrapselDiamonds,
    afterTrapselHasEmpty,
    afterAllAxis,
    afterAllProto,
    afterAllLegendItems,
    afterAllDiamonds,
    afterAllHasEmpty,
    allNoProbeHasEmpty: allNoProbeHtml.includes("pareto-empty-overlay"),
    allNoProbeHasTrapselBtn: allNoProbeHtml.includes('data-empty-action="trapsel"'),
    allNoProbeHasAllBtn: allNoProbeHtml.includes('data-empty-action="all"'),
    allNoProbeLegendItems,
  }}));
}})();
"""
    res = _run_js_script(driver, tmp_path)

    # Default viewBox and legend synced with all 22 models (12 diamond Decision Models)
    assert res["defaultViewBoxOk"] is True
    assert res["defaultLegendCount"] == 22
    assert res["defaultDiamondCount"] == 12

    # CJK text width accounts for wide glyphs (>= 1.7x ASCII per CJK char: 5 wide chars add >= 25px)
    assert res["cjkWidth"] - res["asciiWidth"] >= 25

    # Exhaustive 192-combo sweep (2 langs x 4 protocols x 4 splits x 6 X-axes): zero overlaps & clean radii
    assert res["combosChecked"] == 192
    assert res["boundFailures"] == [], f"Chart bound failures: {res['boundFailures']}"
    assert res["radiusFailures"] == [], (
        f"Marker radius failures: {res['radiusFailures']}"
    )
    assert res["overlapFailures"] == [], (
        f"Label-vs-label overlap failures: {res['overlapFailures']}"
    )
    assert res["markerOverlapFailures"] == [], (
        f"Label-vs-marker overlap failures: {res['markerOverlapFailures']}"
    )
    assert res["refOverlapFailures"] == [], (
        f"Label-vs-ref overlap failures: {res['refOverlapFailures']}"
    )
    assert res["connectorFailures"] == [], (
        f"Unexpected connector lines: {res['connectorFailures']}"
    )
    assert res["pillDistanceFailures"] == [], (
        f"Detached landmark pill failures: {res['pillDistanceFailures']}"
    )
    assert res["defaultHasFrontier"] is True
    assert res["defaultCostHasFrontier"] is True

    # dm_fullctx + probe empty state in EN
    assert "pareto-empty-overlay" in res["dmProbeEnHtml"]
    assert "Primary-doc % does not apply to Full-Context mode" in res["dmProbeEnHtml"]
    assert "0%" in res["dmProbeEnHtml"] and "100%" in res["dmProbeEnHtml"]
    assert res["dmProbeEnLegendItems"] == 0
    assert (
        "No models plotted for Full-Context Decision Models on Primary-doc %"
        in res["dmProbeEnLegend"]
    )

    # spof:langchange updates empty state and legend to ZH
    assert "一手文档占比不适用于全量披露模式" in res["dmProbeZhHtml"]
    assert "全量披露决策型模型在一手文档占比维度无可绘制模型" in res["dmProbeZhLegend"]

    # Clicking "Switch to Backup selectivity" activates trapsel and syncs 12 diamond legend items
    assert res["afterTrapselAxis"] == "trapsel"
    assert res["afterTrapselProto"] == "dm_fullctx"
    assert res["afterTrapselHasEmpty"] is False
    assert res["afterTrapselLegendItems"] == 12
    assert res["afterTrapselDiamonds"] == 12

    # Clicking "Show All Matched Models" activates all and syncs all 22 matched models (12 diamond Interactive DMs + 10 LLMs) on probe
    assert res["afterAllAxis"] == "probe"
    assert res["afterAllProto"] == "all"
    assert res["afterAllHasEmpty"] is False
    assert res["afterAllLegendItems"] == 22
    assert res["afterAllDiamonds"] == 12

    # Generic empty state on All Protocols when all models lack probe metrics
    assert res["allNoProbeHasEmpty"] is True
    assert res["allNoProbeHasTrapselBtn"] is True
    assert res["allNoProbeHasAllBtn"] is False
    assert res["allNoProbeLegendItems"] == 0


def test_provider_logos_and_openrouter_ranked_legend_across_all_models(
    tmp_path: Path,
) -> None:
    """Every model must resolve to a named vendor SVG logo in both table & 2-column ranked legend, with 2D-only chart markup."""
    index_html = INDEX_HTML.read_text(encoding="utf-8")
    assert 'id="cap-view-2d"' in index_html
    assert 'id="cap-view-3d"' not in index_html
    assert 'id="cap-view-tabs"' not in index_html
    assert 'id="pareto-3d-stage"' not in index_html
    assert "pareto-foot-meta" in index_html

    common_src = COMMON_JS.read_text(encoding="utf-8")
    i18n_src = I18N_JS.read_text(encoding="utf-8")
    lb_src = LEADERBOARD_JS.read_text(encoding="utf-8")
    bundle_json = json.dumps(common_src + "\n" + i18n_src + "\n" + lb_src)
    data_json = BENCHMARK_DATA_JSON.read_text(encoding="utf-8")

    driver = f"""
const data = {data_json};
const byId = {{}};
const domListeners = {{}};

function makeEl(id = "") {{
  const attrs = {{}};
  const listeners = {{}};
  const classes = new Set();
  return {{
    id,
    innerHTML: "",
    textContent: "",
    checked: true,
    dataset: {{}},
    style: {{}},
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
    getAttribute(k) {{ return attrs[k] ?? null; }},
    setAttribute(k, v) {{ attrs[k] = String(v); }},
    addEventListener(evt, fn) {{ (listeners[evt] = listeners[evt] || []).push(fn); }},
    querySelector() {{ return null; }},
    querySelectorAll() {{ return []; }},
  }};
}}

for (const id of [
  "pareto-chart-container",
  "pareto-tooltip",
  "pareto-legend-items",
  "lb-thead",
  "lb-tbody",
  "lb-ref-strip",
  "show-advanced",
]) {{
  byId[id] = makeEl(id);
}}

globalThis.document = {{
  documentElement: {{ lang: "en" }},
  body: {{ getAttribute: () => null }},
  activeElement: null,
  getElementById: (id) => byId[id] || null,
  querySelector: () => null,
  querySelectorAll: () => [],
  addEventListener(evt, fn) {{ (domListeners[evt] = domListeners[evt] || []).push(fn); }},
}};
globalThis.localStorage = {{
  getItem: () => "en",
  setItem() {{}},
}};
globalThis.window = {{
  document: globalThis.document,
  localStorage: globalThis.localStorage,
  location: {{ search: "", href: "http://localhost/" }},
  history: {{ replaceState() {{}} }},
  addEventListener() {{}},
  dispatchEvent() {{}},
  matchMedia: () => ({{ matches: false }}),
}};
globalThis.fetch = async () => ({{ ok: true, status: 200, json: async () => data }});

(new Function({bundle_json}))();

(async () => {{
  for (const fn of domListeners.DOMContentLoaded || []) fn();
  for (let i = 0; i < 8; i++) await Promise.resolve();

  const utils = window.SPOF_LEADERBOARD_UTILS;
  const allModels = [...data.v07_models, ...(data.v07_fullctx_models || [])];
  const brandResults = allModels.map((m) => {{
    const b = utils.getProviderBrand(m);
    return {{ key: m.key, id: b.id, name: b.name, tone: b.tone, hasSvg: b.svg.includes("<svg ") && b.svg.includes('viewBox="0 0 24 24"') }};
  }});

  const tbodyHtml = byId["lb-tbody"].innerHTML;
  const legendHtml = byId["pareto-legend-items"].innerHTML;
  const chartHtml = byId["pareto-chart-container"].innerHTML;

  const tableLogos = (tbodyHtml.match(/class="provider-logo /g) || []).length;
  const legendLogos = (legendHtml.match(/class="provider-logo /g) || []).length;
  const legendItems = (legendHtml.match(/class="legend-item"/g) || []).length;
  const legendRanks = (legendHtml.match(/class="legend-rank"/g) || []).length;
  const legendMetrics = (legendHtml.match(/class="legend-metrics"/g) || []).length;
  const legendDiamonds = (legendHtml.match(/model-dot-diamond/g) || []).length;
  const hasCrosshairs = chartHtml.includes("pareto-crosshairs") && chartHtml.includes("pareto-xhair-v") && chartHtml.includes("pareto-xhair-h");

  __emit(JSON.stringify({{
    brandResults,
    expectedModelCount: data.v07_models.length,
    expectedDmCount: data.v07_models.filter((m) => Boolean(m.is_decision_model)).length,
    tableLogos,
    legendLogos,
    legendItems,
    legendRanks,
    legendMetrics,
    legendDiamonds,
    hasCrosshairs,
  }}));
}})();
"""
    res = _run_js_script(driver, tmp_path)

    # Every single model (all 22 matched + 12 full-ctx) must map to a dedicated named vendor logo
    generics = [
        b for b in res["brandResults"] if b["id"] == "generic" or not b["hasSvg"]
    ]
    assert generics == [], f"Models missing dedicated provider SVG logos: {generics}"
    distinct_vendors = {b["id"] for b in res["brandResults"]}
    assert len(distinct_vendors) >= 13, (
        f"Expected >= 13 distinct vendors, got {distinct_vendors}"
    )
    assert all(b["tone"] == "dark" for b in res["brandResults"]), (
        f"Expected all provider swatches to be dark-mode-native: {res['brandResults']}"
    )

    # Both the leaderboard table and 2-column ranked legend must show a provider logo for every model
    n = res["expectedModelCount"]
    assert res["tableLogos"] == n
    assert res["legendLogos"] == n
    assert res["legendItems"] == n
    assert res["legendRanks"] == n
    assert res["legendMetrics"] == n
    assert res["legendDiamonds"] == res["expectedDmCount"]
    assert res["hasCrosshairs"] is True


def test_drawer_replay_links_pass_left_param_and_match_replay_data(
    tmp_path: Path,
) -> None:
    """Replayed Tool-Calling LLMs must link to replays.html?left=<key>; non-replayed LLMs must fall back to replays.html."""
    common_src = COMMON_JS.read_text(encoding="utf-8")
    i18n_src = I18N_JS.read_text(encoding="utf-8")
    lb_src = LEADERBOARD_JS.read_text(encoding="utf-8")
    bundle_json = json.dumps(common_src + "\n" + i18n_src + "\n" + lb_src)
    data_json = BENCHMARK_DATA_JSON.read_text(encoding="utf-8")

    driver = f"""
const rawData = {data_json};

function makeClassList(initial = []) {{
  const set = new Set(initial);
  return {{
    add(c) {{ set.add(c); }},
    remove(c) {{ set.delete(c); }},
    contains(c) {{ return set.has(c); }},
    toggle(c, force) {{
      if (force === undefined) {{
        if (set.has(c)) {{ set.delete(c); return false; }}
        set.add(c); return true;
      }}
      if (force) set.add(c); else set.delete(c);
      return Boolean(force);
    }},
  }};
}}

let rowListeners = {{}};
const tbodyEl = {{
  _html: "",
  get innerHTML() {{ return this._html; }},
  set innerHTML(val) {{
    this._html = String(val);
    rowListeners = {{}};
  }},
  querySelectorAll(sel) {{
    if (sel === "tr[data-model-row]") {{
      const matches = [...this._html.matchAll(/data-model-row="([^"]+)"/g)];
      return matches.map((m) => {{
        const key = m[1];
        return {{
          getAttribute(a) {{ return a === "data-model-row" ? key : null; }},
          addEventListener(evt, fn) {{ rowListeners[key] = fn; }},
        }};
      }});
    }}
    return [];
  }},
}};

const theadEl = {{ innerHTML: "", querySelectorAll() {{ return []; }}, querySelector() {{ return null; }} }};
const paretoHost = {{ innerHTML: "", querySelector() {{ return null; }}, querySelectorAll() {{ return []; }} }};
const legendHost = {{ innerHTML: "" }};
const tooltipEl = {{ classList: makeClassList(["chart-tooltip"]), style: {{}}, innerHTML: "" }};
const refStripEl = {{ innerHTML: "" }};

const byId = {{
  "pareto-chart-container": paretoHost,
  "pareto-legend-items": legendHost,
  "pareto-tooltip": tooltipEl,
  "lb-thead": theadEl,
  "lb-tbody": tbodyEl,
  "lb-ref-strip": refStripEl,
}};

const docListeners = {{}};
const doc = {{
  documentElement: {{ lang: "en" }},
  body: {{ getAttribute() {{ return null; }} }},
  title: "",
  activeElement: null,
  addEventListener(evt, fn) {{ (docListeners[evt] = docListeners[evt] || []).push(fn); }},
  getElementById(id) {{ return byId[id] || null; }},
  querySelector(sel) {{ return sel.startsWith("#") ? byId[sel.slice(1)] || null : null; }},
  querySelectorAll() {{ return []; }},
}};

const win = {{
  document: doc,
  location: {{ href: "http://localhost/", search: "" }},
  history: {{ replaceState() {{}} }},
  localStorage: {{ getItem() {{ return null; }}, setItem() {{}} }},
  addEventListener() {{}},
  dispatchEvent() {{}},
}};

globalThis.document = doc;
globalThis.window = win;
globalThis.localStorage = win.localStorage;
globalThis.fetch = async () => ({{ ok: true, status: 200, json: async () => rawData }});

const runCode = new Function({bundle_json});
runCode();

(async () => {{
  for (const fn of docListeners.DOMContentLoaded || []) fn();
  await new Promise((r) => setTimeout(r, 10));
  await Promise.resolve();
  await Promise.resolve();

  const links = {{}};
  for (const m of rawData.v07_models) {{
    if (!rowListeners[m.key]) throw new Error(`Missing row listener for ${{m.key}}`);
    rowListeners[m.key]();
    const hrefMatch = tbodyEl.innerHTML.match(/<a class="btn btn-sm btn-primary" href="([^"]+)">/);
    links[m.key] = {{
      is_decision_model: Boolean(m.is_decision_model),
      href: hrefMatch ? hrefMatch[1] : null,
    }};
  }}
  __emit(JSON.stringify(links));
}})();
"""
    links = _run_js_script(driver, tmp_path)

    # Load replay case models from split replay files and monolithic replays_data.json
    replays_index = json.loads(REPLAYS_INDEX_JSON.read_text(encoding="utf-8"))
    case_ids = [c["item_id"] for c in replays_index["cases"]]
    assert case_ids, "Expected at least one replay case in replays_index.json"

    per_case_model_keys = [
        set(
            json.loads((REPLAYS_DIR / f"{cid}.json").read_text(encoding="utf-8"))[
                "models"
            ].keys()
        )
        for cid in case_ids
    ]
    replays_data = json.loads(REPLAYS_DATA_JSON.read_text(encoding="utf-8"))
    monolithic_cases = replays_data.get("cases") or replays_data.get("replays") or []
    assert monolithic_cases, "Expected at least one replay case in replays_data.json"
    monolithic_model_keys = [set(c["models"].keys()) for c in monolithic_cases]

    replay_model_keys = set.intersection(*per_case_model_keys)
    assert replay_model_keys, "Expected shared replayed model keys across split cases"
    for cid, model_keys in zip(case_ids, per_case_model_keys, strict=True):
        assert model_keys == replay_model_keys, (
            f"Split replay case {cid} models drifted from shared replay set"
        )
    for idx, model_keys in enumerate(monolithic_model_keys):
        assert model_keys == replay_model_keys, (
            f"replays_data.json case[{idx}] models drifted from shared replay set"
        )

    for key, info in links.items():
        if info["is_decision_model"]:
            assert info["href"] == "/submit#decision-model", (
                f"{key}: unexpected DM href {info['href']}"
            )
        elif key in replay_model_keys:
            expected_href = f"/replays?left={key}"
            assert info["href"] == expected_href, (
                f"{key}: expected {expected_href}, got {info['href']}"
            )
        else:
            assert info["href"] == "/replays", (
                f"{key}: non-replayed LLM should link to /replays, got {info['href']}"
            )


def test_leaderboard_a11y_keyboard_aria_veil_and_live_region(tmp_path: Path) -> None:
    """Verify localized Pareto ARIA, keyboardable nodes/rows/legend, veil inert toggle, and polite live status."""
    common_src = COMMON_JS.read_text(encoding="utf-8")
    i18n_src = I18N_JS.read_text(encoding="utf-8")
    lb_src = LEADERBOARD_JS.read_text(encoding="utf-8")
    bundle_json = json.dumps(common_src + "\n" + i18n_src + "\n" + lb_src)
    data_json = BENCHMARK_DATA_JSON.read_text(encoding="utf-8")

    driver = f"""
const rawData = {data_json};

function makeClassList(initial = []) {{
  const set = new Set(initial);
  return {{
    add(c) {{ set.add(c); }},
    remove(c) {{ set.delete(c); }},
    contains(c) {{ return set.has(c); }},
    toggle(c, force) {{
      if (force === undefined) {{
        if (set.has(c)) {{ set.delete(c); return false; }}
        set.add(c); return true;
      }}
      if (force) set.add(c); else set.delete(c);
      return Boolean(force);
    }},
  }};
}}

function makeEl(id, attrs = {{}}, classes = []) {{
  const attrMap = {{ ...attrs }};
  const listeners = {{}};
  return {{
    id,
    attrs: attrMap,
    inert: false,
    focused: false,
    innerHTML: "",
    textContent: "",
    style: {{}},
    classList: makeClassList(classes),
    getAttribute(k) {{ return Object.prototype.hasOwnProperty.call(attrMap, k) ? attrMap[k] : null; }},
    setAttribute(k, v) {{ attrMap[k] = String(v); }},
    removeAttribute(k) {{ delete attrMap[k]; }},
    addEventListener(evt, fn) {{ (listeners[evt] = listeners[evt] || []).push(fn); }},
    click() {{ for (const fn of listeners.click || []) fn({{ target: this, preventDefault() {{}} }}); }},
    focus() {{ this.focused = true; doc.activeElement = this; }},
    contains(node) {{ return node === this || (this._children || []).includes(node); }},
    querySelector() {{ return null; }},
    querySelectorAll() {{ return []; }},
  }};
}}

const shutterPaper = makeEl("", {{ "data-shutter": "paper", "aria-pressed": "false" }}, ["tab-btn"]);
const shutterXray = makeEl("", {{ "data-shutter": "xray", "aria-pressed": "true" }}, ["tab-btn", "active"]);
const veilRevealBtn = makeEl("hero-veil-reveal");
const veilEl = makeEl("hero-veil", {{}}, ["shutter-veil"]);
veilEl._children = [veilRevealBtn];
const stageEl = makeEl("hero-shutter-stage", {{ "data-mode": "xray" }});
stageEl.querySelector = (sel) => (sel === ".shutter-veil" ? veilEl : null);
const heroCard = {{
  id: "hero-xray-card",
  querySelectorAll(sel) {{ return sel === "[data-shutter]" ? [shutterPaper, shutterXray] : []; }},
  querySelector(sel) {{
    if (sel === '[data-shutter="xray"]') return shutterXray;
    if (sel === '[data-shutter="paper"]') return shutterPaper;
    return null;
  }},
}};

const protoAll = makeEl("", {{ "data-protocol": "all", "aria-pressed": "true" }}, ["tab-btn", "active"]);
protoAll.textContent = "All · Matched Budget (22)";
const protoLlm = makeEl("", {{ "data-protocol": "llm", "aria-pressed": "false" }}, ["tab-btn"]);
protoLlm.textContent = "Tool-Calling LLMs (10)";
const protoTabs = {{
  id: "protocol-tabs",
  querySelectorAll() {{ return [protoAll, protoLlm]; }},
}};

let rowToggleListeners = {{}};
const tbodyEl = {{
  _html: "",
  get innerHTML() {{ return this._html; }},
  set innerHTML(val) {{
    this._html = String(val);
    rowToggleListeners = {{}};
  }},
  querySelectorAll(sel) {{
    if (sel === "tr[data-model-row]") {{
      return [...this._html.matchAll(/data-model-row="([^"]+)"/g)].map((m) => {{
        const key = m[1];
        return {{
          getAttribute(a) {{ return a === "data-model-row" ? key : null; }},
          addEventListener(evt, fn) {{ rowToggleListeners[key] = fn; }},
        }};
      }});
    }}
    return [];
  }},
  querySelector() {{ return null; }},
}};

const paretoHost = makeEl("pareto-chart-container");
const legendHost = makeEl("pareto-legend-items");
const tooltipEl = makeEl("pareto-tooltip", {{}}, ["chart-tooltip"]);
const theadEl = makeEl("lb-thead");
const refStripEl = makeEl("lb-ref-strip");
const liveEl = makeEl("lb-live-status", {{ role: "status", "aria-live": "polite" }});

const byId = {{
  "hero-xray-card": heroCard,
  "hero-shutter-stage": stageEl,
  "hero-veil": veilEl,
  "hero-veil-reveal": veilRevealBtn,
  "protocol-tabs": protoTabs,
  "pareto-chart-container": paretoHost,
  "pareto-legend-items": legendHost,
  "pareto-tooltip": tooltipEl,
  "lb-thead": theadEl,
  "lb-tbody": tbodyEl,
  "lb-ref-strip": refStripEl,
  "lb-live-status": liveEl,
}};

const docListeners = {{}};
const winListeners = {{}};
const doc = {{
  documentElement: {{ lang: "en" }},
  body: {{ getAttribute() {{ return null; }} }},
  title: "",
  activeElement: null,
  addEventListener(evt, fn) {{ (docListeners[evt] = docListeners[evt] || []).push(fn); }},
  getElementById(id) {{ return byId[id] || null; }},
  querySelector(sel) {{
    if (sel.startsWith("#")) return byId[sel.slice(1)] || null;
    if (sel === '#hero-shutter-tabs [data-shutter="xray"]') return shutterXray;
    return null;
  }},
  querySelectorAll() {{ return []; }},
}};

const win = {{
  document: doc,
  location: {{ href: "http://localhost/", search: "" }},
  history: {{ replaceState() {{}} }},
  localStorage: {{ getItem() {{ return null; }}, setItem() {{}} }},
  addEventListener(evt, fn) {{ (winListeners[evt] = winListeners[evt] || []).push(fn); }},
  dispatchEvent(evt) {{ for (const fn of winListeners[evt.type] || []) fn(evt); }},
}};

globalThis.document = doc;
globalThis.window = win;
globalThis.localStorage = win.localStorage;
globalThis.fetch = async () => ({{ ok: true, status: 200, json: async () => rawData }});

const runCode = new Function({bundle_json});
runCode();

(async () => {{
  for (const fn of docListeners.DOMContentLoaded || []) fn();
  await new Promise((r) => setTimeout(r, 10));
  await Promise.resolve();
  await Promise.resolve();

  const enSvg = paretoHost.innerHTML;
  const enLegend = legendHost.innerHTML;
  const initialTbody = tbodyEl.innerHTML;
  const firstKey = rawData.v07_models[0].key;

  // Expand first row
  rowToggleListeners[firstKey]();
  const expandedTbody = tbodyEl.innerHTML;

  // Protocol filter updates polite live region
  protoLlm.click();
  const liveAfterFilter = liveEl.textContent;

  // Veil shutter transitions: initial xray -> paper -> reveal via button
  const veilInertInitial = veilEl.inert;
  const veilHiddenInitial = veilEl.getAttribute("aria-hidden");
  shutterPaper.click();
  const veilInertPaper = veilEl.inert;
  const veilHiddenPaper = veilEl.getAttribute("aria-hidden");
  doc.activeElement = veilRevealBtn;
  veilRevealBtn.click();
  const veilInertAfterReveal = veilEl.inert;
  const veilHiddenAfterReveal = veilEl.getAttribute("aria-hidden");
  const xrayFocusedAfterReveal = doc.activeElement === shutterXray;

  // Switch to ZH and check localized SVG aria-label
  win.SPOF_I18N.setLang("zh");
  const zhSvg = paretoHost.innerHTML;

  __emit(JSON.stringify({{
    enSvg,
    zhSvg,
    enLegend,
    initialTbody,
    expandedTbody,
    firstKey,
    liveAfterFilter,
    veilInertInitial,
    veilHiddenInitial,
    veilInertPaper,
    veilHiddenPaper,
    veilInertAfterReveal,
    veilHiddenAfterReveal,
    xrayFocusedAfterReveal,
  }}));
}})();
"""
    res = _run_js_script(driver, tmp_path)

    # Localized Pareto SVG aria-label
    assert (
        'aria-label="SPOF-Bench 2D Pareto chart comparing reliability and net delta V across models"'
        in res["enSvg"]
    )
    assert (
        'aria-label="SPOF-Bench 二维帕累托图：对比各模型可靠性与净 ΔV"' in res["zhSvg"]
    )

    # Keyboardable Pareto nodes & pressed legend items
    assert 'tabindex="0" role="button" aria-label="' in res["enSvg"]
    assert 'aria-pressed="false"' in res["enSvg"]
    assert 'class="legend-item"' in res["enLegend"]
    assert 'aria-pressed="false"' in res["enLegend"]

    # Focusable row toggle buttons + aria-expanded + aria-controls (when open) + drawer id
    first_key = res["firstKey"]
    assert 'class="lb-row-toggle"' in res["initialTbody"]
    assert f'data-model-toggle="{first_key}"' in res["initialTbody"]
    assert 'aria-expanded="false"' in res["initialTbody"]
    assert f'aria-controls="lb-drawer-{first_key}"' not in res["initialTbody"]
    assert 'aria-expanded="true"' in res["expandedTbody"]
    assert f'aria-controls="lb-drawer-{first_key}"' in res["expandedTbody"]
    assert f'id="lb-drawer-{first_key}"' in res["expandedTbody"]

    # Polite live-region announcement on filter change
    assert res["liveAfterFilter"] and "Tool-Calling LLMs" in res["liveAfterFilter"]

    # Hero shutter veil inert / aria-hidden & focus management
    assert res["veilInertInitial"] is True
    assert res["veilHiddenInitial"] == "true"
    assert res["veilInertPaper"] is False
    assert res["veilHiddenPaper"] == "false"
    assert res["veilInertAfterReveal"] is True
    assert res["veilHiddenAfterReveal"] == "true"
    assert res["xrayFocusedAfterReveal"] is True


def test_landmark_pills_max_distance_and_pinned_tooltip_close_button(
    tmp_path: Path,
) -> None:
    """Verify landmark pills stay anchored in trapsel/tokens/cost views and pinned touch tooltips expose an accessible close button."""
    common_src = COMMON_JS.read_text(encoding="utf-8")
    i18n_src = I18N_JS.read_text(encoding="utf-8")
    lb_src = LEADERBOARD_JS.read_text(encoding="utf-8")
    bundle_json = json.dumps(common_src + "\n" + i18n_src + "\n" + lb_src)
    data_json = BENCHMARK_DATA_JSON.read_text(encoding="utf-8")

    driver = f"""
const rawData = {data_json};

function makeClassList(initial = []) {{
  const set = new Set(initial);
  return {{
    add(c) {{ set.add(c); }},
    remove(c) {{ set.delete(c); }},
    contains(c) {{ return set.has(c); }},
    toggle(c, force) {{
      const on = force === undefined ? !set.has(c) : Boolean(force);
      if (on) set.add(c); else set.delete(c);
      return on;
    }},
  }};
}}

function makeBtn(attrName, attrVal, active = false) {{
  const listeners = {{}};
  const attrs = {{ [attrName]: attrVal, "aria-pressed": active ? "true" : "false" }};
  return {{
    classList: makeClassList(active ? ["tab-btn", "active"] : ["tab-btn"]),
    getAttribute(k) {{ return Object.prototype.hasOwnProperty.call(attrs, k) ? attrs[k] : null; }},
    setAttribute(k, v) {{ attrs[k] = String(v); }},
    addEventListener(evt, fn) {{ (listeners[evt] = listeners[evt] || []).push(fn); }},
    click() {{ for (const fn of listeners.click || []) fn(); }},
  }};
}}

function makeTabGroup(id, attrName, values, initialVal) {{
  const btns = values.map((v) => makeBtn(attrName, v, v === initialVal));
  return {{
    id,
    querySelectorAll() {{ return btns; }},
    clickValue(val) {{ btns.find((b) => b.getAttribute(attrName) === val).click(); }},
  }};
}}

let nodeEls = {{}};
const paretoHost = {{
  _html: "",
  get innerHTML() {{ return this._html; }},
  set innerHTML(val) {{
    this._html = String(val);
    nodeEls = {{}};
    for (const m of this._html.matchAll(/<g class="pareto-node" data-key="([^"]+)"/g)) {{
      const key = m[1];
      const listeners = {{}};
      nodeEls[key] = {{
        getAttribute(k) {{ return k === "data-key" ? key : null; }},
        addEventListener(evt, fn) {{ (listeners[evt] = listeners[evt] || []).push(fn); }},
        getBoundingClientRect() {{ return {{ left: 100, top: 100, width: 24, height: 24 }}; }},
        dispatch(evt, evObj = {{}}) {{ for (const fn of listeners[evt] || []) fn(evObj); }},
      }};
    }}
  }},
  getBoundingClientRect() {{ return {{ left: 0, top: 0, width: 360, height: 260 }}; }},
  querySelector() {{ return null; }},
  querySelectorAll(sel) {{
    if (sel === ".pareto-node") return Object.values(nodeEls);
    return [];
  }},
}};

let closeBtn = null;
const tooltipListeners = {{}};
const tooltipEl = {{
  _html: "",
  dataset: {{}},
  style: {{}},
  offsetWidth: 260,
  offsetHeight: 150,
  classList: makeClassList(["chart-tooltip"]),
  get innerHTML() {{ return this._html; }},
  set innerHTML(val) {{
    this._html = String(val);
    const m = this._html.match(/<button[^>]*class="chart-tooltip-close"[^>]*aria-label="([^"]+)"[^>]*>([^<]*)<\\/button>/);
    if (m) {{
      const listeners = {{}};
      closeBtn = {{
        ariaLabel: m[1],
        textContent: m[2],
        addEventListener(evt, fn) {{ (listeners[evt] = listeners[evt] || []).push(fn); }},
        click() {{ for (const fn of listeners.click || []) fn({{ stopPropagation() {{}} }}); }},
      }};
    }} else {{
      closeBtn = null;
    }}
  }},
  querySelector(sel) {{ return sel === ".chart-tooltip-close" ? closeBtn : null; }},
  addEventListener(evt, fn) {{ (tooltipListeners[evt] = tooltipListeners[evt] || []).push(fn); }},
}};

const xaxisGroup = makeTabGroup(
  "xaxis-tabs",
  "data-xaxis",
  ["trapsel", "actrec", "probe", "d3", "cost", "tokens"],
  "trapsel"
);
const splitGroup = makeTabGroup("split-tabs", "data-split", ["all", "d2", "d3", "cold"], "all");
const protocolGroup = makeTabGroup("protocol-tabs", "data-protocol", ["all", "llm", "dm", "dm_fullctx"], "all");

const byId = {{
  "pareto-chart-container": paretoHost,
  "pareto-legend-items": {{ innerHTML: "" }},
  "pareto-tooltip": tooltipEl,
  "lb-thead": {{ innerHTML: "", querySelectorAll() {{ return []; }}, querySelector() {{ return null; }} }},
  "lb-tbody": {{ innerHTML: "", querySelectorAll() {{ return []; }} }},
  "lb-ref-strip": {{ innerHTML: "" }},
  "xaxis-tabs": xaxisGroup,
  "split-tabs": splitGroup,
  "protocol-tabs": protocolGroup,
}};

const docListeners = {{}};
const winListeners = {{}};
globalThis.document = {{
  documentElement: {{ lang: "en" }},
  body: {{ getAttribute() {{ return null; }} }},
  title: "",
  activeElement: null,
  addEventListener(evt, fn) {{ (docListeners[evt] = docListeners[evt] || []).push(fn); }},
  getElementById(id) {{ return byId[id] || null; }},
  querySelector(sel) {{ return sel.startsWith("#") ? byId[sel.slice(1)] || null : null; }},
  querySelectorAll() {{ return []; }},
}};
globalThis.window = {{
  document: globalThis.document,
  location: {{ href: "http://localhost/", search: "" }},
  history: {{ replaceState() {{}} }},
  localStorage: {{ getItem() {{ return null; }}, setItem() {{}} }},
  matchMedia() {{ return {{ matches: false }}; }},
  addEventListener(evt, fn) {{ (winListeners[evt] = winListeners[evt] || []).push(fn); }},
  dispatchEvent(evt) {{ for (const fn of winListeners[evt.type] || []) fn(evt); }},
}};
globalThis.localStorage = window.localStorage;
globalThis.fetch = async () => ({{ ok: true, status: 200, json: async () => rawData }});

(new Function({bundle_json}))();

(async () => {{
  for (const fn of docListeners.DOMContentLoaded || []) fn();
  for (let i = 0; i < 8; i += 1) await Promise.resolve();

  // 1. Check landmark pill max edge distance in trapsel, tokens, cost views
  const axisDistances = {{}};
  for (const axis of ["trapsel", "tokens", "cost"]) {{
    xaxisGroup.clickValue(axis);
    const html = paretoHost.innerHTML;
    const nodes = Object.fromEntries(
      [...html.matchAll(/<g class="pareto-node" data-key="([^"]+)" data-cx="([^"]+)" data-cy="([^"]+)" data-r="([^"]+)"/g)].map(
        (m) => [m[1], {{ cx: parseFloat(m[2]), cy: parseFloat(m[3]), r: parseFloat(m[4]) }}]
      )
    );
    const pills = [
      ...html.matchAll(/<g class="pareto-landmark-pill" data-key="([^"]+)" data-xmin="([^"]+)" data-xmax="([^"]+)" data-ymin="([^"]+)" data-ymax="([^"]+)">/g),
    ].map((m) => ({{
      key: m[1],
      xMin: parseFloat(m[2]),
      xMax: parseFloat(m[3]),
      yMin: parseFloat(m[4]),
      yMax: parseFloat(m[5]),
    }}));
    axisDistances[axis] = pills.map((p) => {{
      const n = nodes[p.key];
      const nx = Math.max(p.xMin, Math.min(n.cx, p.xMax));
      const ny = Math.max(p.yMin, Math.min(n.cy, p.yMax));
      return {{ key: p.key, edgeDist: Number((Math.hypot(n.cx - nx, n.cy - ny) - n.r).toFixed(2)) }};
    }});
  }}

  // 2. Direct synthetic dense cluster test for placeLandmarkPills: never detach to far right
  const utils = window.SPOF_LEADERBOARD_UTILS;
  const denseNodes = [
    {{ key: "target", m: {{ label: "Gemini Decision 2" }}, cx: 300, cy: 220, yVal: 100, r: 11.5 }},
  ];
  for (let dx = -120; dx <= 120; dx += 20) {{
    for (let dy = -60; dy <= 60; dy += 20) {{
      if (dx === 0 && dy === 0) continue;
      denseNodes.push({{
        key: `obs-${{dx}}-${{dy}}`,
        m: {{ label: `Obs ${{dx}}` }},
        cx: 300 + dx,
        cy: 220 + dy,
        yVal: 50,
        r: 11.5,
      }});
    }}
  }}
  const syntheticPlaced = utils.placeLandmarkPills(
    denseNodes,
    new Set(["target"]),
    [],
    {{ left: 80, right: 864, top: 46, bottom: 478 }}
  );
  const targetSynthetic = syntheticPlaced.find((p) => p.node.key === "target") || null;

  // 3. Hover tooltip must NOT include close button; touch-pinned tooltip MUST include accessible close button
  xaxisGroup.clickValue("trapsel");
  const firstKey = rawData.v07_models[0].key;
  nodeEls[firstKey].dispatch("mouseenter", {{ clientX: 120, clientY: 120 }});
  const hoverHasClose = Boolean(closeBtn);
  const hoverVisible = tooltipEl.classList.contains("visible");

  nodeEls[firstKey].dispatch("click", {{ pointerType: "touch", clientX: 120, clientY: 120, stopPropagation() {{}} }});
  const pinnedEnVisible = tooltipEl.classList.contains("visible");
  const pinnedEnClass = tooltipEl.classList.contains("is-pinned");
  const pinnedEnAria = closeBtn ? closeBtn.ariaLabel : null;
  const pinnedEnText = closeBtn ? closeBtn.textContent : null;

  closeBtn.click();
  const afterCloseVisible = tooltipEl.classList.contains("visible");
  const afterClosePinned = Boolean(tooltipEl.dataset.pinnedKey);

  // Re-pin and dismiss via Escape
  nodeEls[firstKey].dispatch("click", {{ pointerType: "touch", clientX: 120, clientY: 120, stopPropagation() {{}} }});
  for (const fn of docListeners.keydown || []) fn({{ key: "Escape" }});
  const afterEscVisible = tooltipEl.classList.contains("visible");

  // ZH touch-pinned tooltip close button aria-label
  window.SPOF_I18N.setLang("zh");
  nodeEls[firstKey].dispatch("click", {{ pointerType: "touch", clientX: 120, clientY: 120, stopPropagation() {{}} }});
  const pinnedZhAria = closeBtn ? closeBtn.ariaLabel : null;

  __emit(JSON.stringify({{
    axisDistances,
    targetSyntheticDetached: targetSynthetic !== null,
    hoverHasClose,
    hoverVisible,
    pinnedEnVisible,
    pinnedEnClass,
    pinnedEnAria,
    pinnedEnText,
    afterCloseVisible,
    afterClosePinned,
    afterEscVisible,
    pinnedZhAria,
  }}));
}})();
"""
    res = _run_js_script(driver, tmp_path)

    for axis in ("trapsel", "tokens", "cost"):
        pills = res["axisDistances"][axis]
        assert len(pills) >= 4, f"Expected landmark pills in {axis} view, got {pills}"
        for p in pills:
            assert 0 <= p["edgeDist"] <= 28.0, (
                f"{axis}/{p['key']} pill detached: edgeDist={p['edgeDist']}px"
            )
    tokens_gem2 = [
        p for p in res["axisDistances"]["tokens"] if p["key"] == "gemini-decision-2-dm"
    ]
    assert tokens_gem2 and tokens_gem2[0]["edgeDist"] <= 28.0
    assert res["targetSyntheticDetached"] is False

    # Hover vs pinned close button & Escape behavior
    assert res["hoverVisible"] is True
    assert res["hoverHasClose"] is False
    assert res["pinnedEnVisible"] is True
    assert res["pinnedEnClass"] is True
    assert res["pinnedEnAria"] == "Close tooltip"
    assert res["pinnedEnText"] == "×"
    assert res["afterCloseVisible"] is False
    assert res["afterClosePinned"] is False
    assert res["afterEscVisible"] is False
    assert res["pinnedZhAria"] == "关闭提示"


def test_mobile_390px_compact_pareto_deconfliction_and_zhipu_dark_swatch(
    tmp_path: Path,
) -> None:
    """L6 #3 & #8: verify 390px compact SVG readability & frontier visibility, bounded badge deconfliction, and dark Zhipu swatch."""
    common_src = COMMON_JS.read_text(encoding="utf-8")
    i18n_src = I18N_JS.read_text(encoding="utf-8")
    lb_src = LEADERBOARD_JS.read_text(encoding="utf-8")
    bundle_json = json.dumps(common_src + "\n" + i18n_src + "\n" + lb_src)
    data_json = BENCHMARK_DATA_JSON.read_text(encoding="utf-8")

    driver = f"""
const rawData = {data_json};

function makeClassList(initial = []) {{
  const set = new Set(initial);
  return {{
    add(c) {{ set.add(c); }},
    remove(c) {{ set.delete(c); }},
    contains(c) {{ return set.has(c); }},
    toggle(c, force) {{
      const on = force === undefined ? !set.has(c) : Boolean(force);
      if (on) set.add(c); else set.delete(c);
      return on;
    }},
  }};
}}

function makeBtn(attrName, attrVal, active = false) {{
  const listeners = {{}};
  const attrs = {{ [attrName]: attrVal, "aria-pressed": active ? "true" : "false" }};
  return {{
    classList: makeClassList(active ? ["tab-btn", "active"] : ["tab-btn"]),
    getAttribute(k) {{ return Object.prototype.hasOwnProperty.call(attrs, k) ? attrs[k] : null; }},
    setAttribute(k, v) {{ attrs[k] = String(v); }},
    addEventListener(evt, fn) {{ (listeners[evt] = listeners[evt] || []).push(fn); }},
    click() {{ for (const fn of listeners.click || []) fn(); }},
  }};
}}

function makeTabGroup(id, attrName, values, initialVal) {{
  const btns = values.map((v) => makeBtn(attrName, v, v === initialVal));
  return {{
    id,
    querySelectorAll() {{ return btns; }},
    clickValue(val) {{ btns.find((b) => b.getAttribute(attrName) === val).click(); }},
  }};
}}

async function runViewport(containerWidth) {{
  let nodeEls = {{}};
  const paretoHost = {{
    _html: "",
    clientWidth: containerWidth,
    get innerHTML() {{ return this._html; }},
    set innerHTML(val) {{
      this._html = String(val);
      nodeEls = {{}};
      for (const m of this._html.matchAll(/<g class="pareto-node" data-key="([^"]+)"/g)) {{
        const key = m[1];
        const listeners = {{}};
        nodeEls[key] = {{
          getAttribute(k) {{ return k === "data-key" ? key : null; }},
          addEventListener(evt, fn) {{ (listeners[evt] = listeners[evt] || []).push(fn); }},
          dispatch(evt, evObj = {{}}) {{ for (const fn of listeners[evt] || []) fn(evObj); }},
        }};
      }}
    }},
    getBoundingClientRect() {{ return {{ left: 0, top: 0, width: containerWidth, height: 280 }}; }},
    querySelector() {{ return null; }},
    querySelectorAll(sel) {{ return sel === ".pareto-node" ? Object.values(nodeEls) : []; }},
  }};
  const tooltipEl = {{
    innerHTML: "",
    dataset: {{}},
    style: {{}},
    offsetWidth: 240,
    offsetHeight: 150,
    classList: makeClassList(["chart-tooltip"]),
    querySelector() {{ return null; }},
    addEventListener() {{}},
  }};
  const xaxisGroup = makeTabGroup(
    "xaxis-tabs",
    "data-xaxis",
    ["trapsel", "actrec", "probe", "d3", "cost", "tokens"],
    "trapsel"
  );
  const splitGroup = makeTabGroup("split-tabs", "data-split", ["all", "d2", "d3", "cold"], "all");
  const protocolGroup = makeTabGroup("protocol-tabs", "data-protocol", ["all", "llm", "dm", "dm_fullctx"], "all");
  const legendHost = {{ innerHTML: "" }};
  const byId = {{
    "pareto-chart-container": paretoHost,
    "pareto-legend-items": legendHost,
    "pareto-tooltip": tooltipEl,
    "lb-thead": {{ innerHTML: "", querySelectorAll() {{ return []; }}, querySelector() {{ return null; }} }},
    "lb-tbody": {{ innerHTML: "", querySelectorAll() {{ return []; }} }},
    "lb-ref-strip": {{ innerHTML: "" }},
    "xaxis-tabs": xaxisGroup,
    "split-tabs": splitGroup,
    "protocol-tabs": protocolGroup,
  }};
  const docListeners = {{}};
  const winListeners = {{}};
  globalThis.document = {{
    documentElement: {{ lang: "en" }},
    body: {{ getAttribute() {{ return null; }} }},
    title: "",
    activeElement: null,
    addEventListener(evt, fn) {{ (docListeners[evt] = docListeners[evt] || []).push(fn); }},
    getElementById(id) {{ return byId[id] || null; }},
    querySelector(sel) {{ return sel.startsWith("#") ? byId[sel.slice(1)] || null : null; }},
    querySelectorAll() {{ return []; }},
  }};
  globalThis.window = {{
    document: globalThis.document,
    location: {{ href: "http://localhost/", search: "" }},
    history: {{ replaceState() {{}} }},
    localStorage: {{ getItem() {{ return null; }}, setItem() {{}} }},
    matchMedia() {{ return {{ matches: containerWidth <= 680 }}; }},
    addEventListener(evt, fn) {{ (winListeners[evt] = winListeners[evt] || []).push(fn); }},
    dispatchEvent(evt) {{ for (const fn of winListeners[evt.type] || []) fn(evt); }},
  }};
  globalThis.localStorage = window.localStorage;
  globalThis.fetch = async () => ({{ ok: true, status: 200, json: async () => rawData }});

  (new Function({bundle_json}))();
  for (const fn of docListeners.DOMContentLoaded || []) fn();
  for (let i = 0; i < 8; i += 1) await Promise.resolve();

  const utils = window.SPOF_LEADERBOARD_UTILS;
  const layout = utils.getParetoLayout(containerWidth);
  const perAxis = {{}};
  for (const axis of ["trapsel", "tokens", "cost"]) {{
    xaxisGroup.clickValue(axis);
    const html = paretoHost.innerHTML;
    const nodes = [
      ...html.matchAll(
        /<g class="pareto-node" data-key="([^"]+)" data-cx="([^"]+)" data-cy="([^"]+)" data-r="([^"]+)" data-is-dm="([^"]+)" data-frontier="([^"]+)" data-true-cx="([^"]+)" data-true-cy="([^"]+)"/g
      ),
    ].map((m) => ({{
      key: m[1],
      cx: parseFloat(m[2]),
      cy: parseFloat(m[3]),
      r: parseFloat(m[4]),
      tx: parseFloat(m[7]),
      ty: parseFloat(m[8]),
    }}));
    let collisions = 0;
    for (let i = 0; i < nodes.length; i += 1) {{
      for (let j = i + 1; j < nodes.length; j += 1) {{
        if (Math.hypot(nodes[i].cx - nodes[j].cx, nodes[i].cy - nodes[j].cy) < nodes[i].r + nodes[j].r) {{
          collisions += 1;
        }}
      }}
    }}
    const maxOffset = Math.max(0, ...nodes.map((n) => Math.hypot(n.cx - n.tx, n.cy - n.ty)));
    const anchorTicks = (html.match(/class="pareto-anchor-tick"/g) || []).length;
    const minRenderedFont = Math.min(
      ...[...html.matchAll(/font-size="([^"]+)"/g)].map((m) => parseFloat(m[1]) * (containerWidth / layout.W))
    );
    const pills = [
      ...html.matchAll(/<g class="pareto-landmark-pill" data-key="([^"]+)" data-xmin="([^"]+)" data-xmax="([^"]+)" data-ymin="([^"]+)" data-ymax="([^"]+)">/g),
    ].map((m) => ({{ key: m[1], xMin: +m[2], xMax: +m[3], yMin: +m[4], yMax: +m[5] }}));
    perAxis[axis] = {{
      viewBoxOk: html.includes(`viewBox="0 0 ${{layout.W}} ${{layout.H}}"`),
      hasCompactCls: html.includes("pareto-svg-compact"),
      collisions,
      maxOffset: Number(maxOffset.toFixed(2)),
      anchorTicks,
      minRenderedFont: Number(minRenderedFont.toFixed(2)),
      pillCount: pills.length,
      nodes: Object.fromEntries(nodes.map((n) => [n.key, n])),
    }};
  }}

  // Trigger tooltip on a deconflicted model (deepseek-v4.1-flash-isoquant in trapsel) and verify exact unmodified metrics
  xaxisGroup.clickValue("trapsel");
  nodeEls["deepseek-v4.1-flash-isoquant"].dispatch("mouseenter", {{ clientX: 120, clientY: 120 }});
  const dsTooltipHtml = tooltipEl.innerHTML;

  // Zhipu dark swatch check
  const glmModel = rawData.v07_models.find((m) => m.key === "glm-5.4");
  const zhipuBrand = utils.getProviderBrand(glmModel);
  const zhipuLogoHtml = utils.renderProviderLogo(glmModel);

  // Determinism check for deconflictMarkerPositions
  const sample = [
    {{ key: "a", cx: 200, cy: 200, r: 11.5, isFrontier: false }},
    {{ key: "b", cx: 202, cy: 200, r: 11.5, isFrontier: false }},
  ];
  const d1 = utils.deconflictMarkerPositions(sample, {{ left: 80, right: 860, top: 40, bottom: 480 }});
  const d2 = utils.deconflictMarkerPositions([...sample].reverse(), {{ left: 80, right: 860, top: 40, bottom: 480 }});
  const deterministicOk =
    Math.abs(d1[0].cx - d2[1].cx) < 1e-6 &&
    Math.abs(d1[0].cy - d2[1].cy) < 1e-6 &&
    Math.hypot(d1[0].cx - d1[1].cx, d1[0].cy - d1[1].cy) >= 23.0;

  return {{
    layout,
    perAxis,
    dsTooltipHtml,
    zhipuBrand: {{ id: zhipuBrand.id, tone: zhipuBrand.tone, svg: zhipuBrand.svg }},
    zhipuLogoHtml,
    deterministicOk,
  }};
}}

(async () => {{
  const mobile = await runViewport(342);
  const desktop = await runViewport(1000);
  __emit(JSON.stringify({{ mobile, desktop }}));
}})();
"""
    res = _run_js_script(driver, tmp_path)

    # Mobile 390px viewport (342px chart container)
    mob = res["mobile"]
    assert mob["layout"]["compact"] is True
    assert mob["layout"]["W"] == 630 and mob["layout"]["H"] == 460
    for axis in ("trapsel", "tokens", "cost"):
        ax = mob["perAxis"][axis]
        assert ax["viewBoxOk"] is True
        assert ax["hasCompactCls"] is True
        assert ax["minRenderedFont"] >= 9.0, (
            f"Mobile {axis} font too small: {ax['minRenderedFont']}px"
        )
        assert ax["collisions"] == 0, (
            f"Mobile {axis} still has {ax['collisions']} badge collisions"
        )
        assert ax["maxOffset"] <= 12.0, (
            f"Mobile {axis} offset exceeded 12px: {ax['maxOffset']}"
        )
        assert ax["anchorTicks"] >= 2, (
            f"Mobile {axis} expected anchor ticks for deconflicted nodes"
        )
        assert ax["pillCount"] >= 4

    # All 4 right-hand frontier models sit comfortably inside the mobile frame without clipping
    trapsel_nodes = mob["perAxis"]["trapsel"]["nodes"]
    max_plot_x = mob["layout"]["W"] - mob["layout"]["pad"]["right"]
    for key in (
        "pplx-decider-v1.2-dm",
        "drex-max-v2-dm",
        "drex-max-finance-dm",
        "gemini-decision-2-dm",
    ):
        n = trapsel_nodes[key]
        assert n["cx"] + n["r"] <= max_plot_x, f"{key} clipped on 390px mobile: {n}"

    # Desktop keeps viewBox="0 0 1000 540", 0 collisions in trapsel/tokens/cost, bounded <= 12px offset
    desk = res["desktop"]
    assert desk["layout"]["compact"] is False
    assert desk["layout"]["W"] == 1000 and desk["layout"]["H"] == 540
    for axis in ("trapsel", "tokens", "cost"):
        ax = desk["perAxis"][axis]
        assert ax["viewBoxOk"] is True
        assert ax["hasCompactCls"] is False
        assert ax["collisions"] == 0, (
            f"Desktop {axis} still has {ax['collisions']} badge collisions"
        )
        assert ax["maxOffset"] <= 12.0
        assert ax["anchorTicks"] >= 2

    # Tooltip still reports exact unmodified metrics for deconflicted model
    assert "+$353.3k" in desk["dsTooltipHtml"]
    assert "+50.1pp" in desk["dsTooltipHtml"]
    assert desk["deterministicOk"] is True

    # Zhipu provider swatch is dark-mode-native (#E2E8F0 glyph, no provider-logo--light)
    assert desk["zhipuBrand"]["id"] == "zhipu"
    assert desk["zhipuBrand"]["tone"] == "dark"
    assert "#E2E8F0" in desk["zhipuBrand"]["svg"]
    assert "provider-logo--zhipu" in desk["zhipuLogoHtml"]
    assert "provider-logo--light" not in desk["zhipuLogoHtml"]
