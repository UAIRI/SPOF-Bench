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

function parseSvgGeometry(svgHtml, utils) {{
  const {{ estimateLabelWidth, LABEL_BOX_H: boxH, LABEL_TITLE_OFFSET_Y: titleOff }} = utils;
  const titles = [...svgHtml.matchAll(/<text class="pareto-label-title" data-key="([^"]+)" x="([^"]+)" y="([^"]+)" text-anchor="([^"]+)"[^>]*>([^<]*)<\\/text>/g)];
  const subs = [...svgHtml.matchAll(/<text class="pareto-label-sub" data-key="([^"]+)" x="([^"]+)" y="([^"]+)" text-anchor="([^"]+)"[^>]*>([^<]*)<\\/text>/g)];
  const subByKey = Object.fromEntries(subs.map((m) => [m[1], m[5]]));
  const labels = titles.map((m) => {{
    const key = m[1];
    const x = parseFloat(m[2]);
    const y = parseFloat(m[3]);
    const anchor = m[4];
    const title = m[5];
    const sub = subByKey[key] || "";
    const w = estimateLabelWidth(title, sub);
    const xMin = anchor === "start" ? x : anchor === "middle" ? x - w / 2 : x - w;
    const xMax = anchor === "start" ? x + w : anchor === "middle" ? x + w / 2 : x;
    const yMin = y - titleOff;
    const yMax = yMin + boxH;
    return {{ key, x, y, anchor, title, sub, w, xMin, xMax, yMin, yMax }};
  }});

  const markers = [];
  for (const m of svgHtml.matchAll(/<circle class="pareto-node" data-key="([^"]+)" cx="([^"]+)" cy="([^"]+)" r="([^"]+)"/g)) {{
    markers.push({{ key: m[1], kind: "circle", cx: parseFloat(m[2]), cy: parseFloat(m[3]), r: parseFloat(m[4]) }});
  }}
  for (const m of svgHtml.matchAll(/<polygon class="pareto-node" data-key="([^"]+)" points="([^"]+)"/g)) {{
    const pts = m[2].trim().split(/\\s+/).map((p) => p.split(",").map(Number));
    const xs = pts.map((p) => p[0]);
    const ys = pts.map((p) => p[1]);
    markers.push({{
      key: m[1],
      kind: "diamond",
      cx: (Math.min(...xs) + Math.max(...xs)) / 2,
      cy: (Math.min(...ys) + Math.max(...ys)) / 2,
      r: (Math.max(...xs) - Math.min(...xs)) / 2,
    }});
  }}

  const refLabels = [...svgHtml.matchAll(/<text class="pareto-ref-label" x="([^"]+)" y="([^"]+)"[^>]*>([^<]*)<\\/text>/g)].map((m) => ({{
    xMin: parseFloat(m[1]),
    xMax: parseFloat(m[1]) + 150,
    yMin: parseFloat(m[2]) - 12,
    yMax: parseFloat(m[2]) + 4,
  }}));

  const connectors = [...svgHtml.matchAll(/<line class="pareto-label-connector" data-key="([^"]+)" x1="([^"]+)" y1="([^"]+)" x2="([^"]+)" y2="([^"]+)"/g)].map((m) => ({{
    key: m[1],
    x1: parseFloat(m[2]),
    y1: parseFloat(m[3]),
    x2: parseFloat(m[4]),
    y2: parseFloat(m[5]),
  }}));

  return {{ labels, markers, refLabels, connectors }};
}}

function segIntersects(ax, ay, bx, by, cx, cy, dx, dy) {{
  const cross = (px, py, qx, qy, rx, ry) => (qx - px) * (ry - py) - (qy - py) * (rx - px);
  const d1 = cross(cx, cy, dx, dy, ax, ay);
  const d2 = cross(cx, cy, dx, dy, bx, by);
  const d3 = cross(ax, ay, bx, by, cx, cy);
  const d4 = cross(ax, ay, bx, by, dx, dy);
  return ((d1 > 0 && d2 < 0) || (d1 < 0 && d2 > 0)) && ((d3 > 0 && d4 < 0) || (d3 < 0 && d4 > 0));
}}

function segHitsBox(x1, y1, x2, y2, box) {{
  if (Math.max(x1, x2) < box.xMin || Math.min(x1, x2) > box.xMax) return false;
  if (Math.max(y1, y2) < box.yMin || Math.min(y1, y2) > box.yMax) return false;
  if (
    (x1 >= box.xMin && x1 <= box.xMax && y1 >= box.yMin && y1 <= box.yMax) ||
    (x2 >= box.xMin && x2 <= box.xMax && y2 >= box.yMin && y2 <= box.yMax)
  ) {{
    return true;
  }}
  return (
    segIntersects(x1, y1, x2, y2, box.xMin, box.yMin, box.xMax, box.yMin) ||
    segIntersects(x1, y1, x2, y2, box.xMax, box.yMin, box.xMax, box.yMax) ||
    segIntersects(x1, y1, x2, y2, box.xMax, box.yMax, box.xMin, box.yMax) ||
    segIntersects(x1, y1, x2, y2, box.xMin, box.yMax, box.xMin, box.yMin)
  );
}}

(async () => {{
  const env = await runSuite(rawData);
  const utils = env.win.SPOF_LEADERBOARD_UTILS;

  // 1. Default All Protocols + trapsel: 13 legend items, 5 diamonds, crisp viewBox
  const defaultSvgHtml = env.paretoHost.innerHTML;
  const defaultLegendCount = (env.legendHost.innerHTML.match(/class="legend-item"/g) || []).length;
  const defaultDiamondCount = (env.legendHost.innerHTML.match(/model-dot-diamond/g) || []).length;

  // 1b. CJK-aware width check
  const cjkWidth = utils.estimateLabelWidth("Model", "+$382k · 决策型模型");
  const asciiWidth = utils.estimateLabelWidth("Model", "+$382k · 12345");

  // 2. Exhaustive geometric sweep: 2 langs x 4 protocols x 4 splits x 6 X-axes = 192 combos
  let combosChecked = 0;
  const overlapFailures = [];
  const markerOverlapFailures = [];
  const refOverlapFailures = [];
  const connectorSelfFailures = [];
  const radiusFailures = [];
  const boundFailures = [];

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
          const {{ labels, markers, refLabels, connectors }} = parseSvgGeometry(html, utils);

          for (const mk of markers) {{
            if (mk.kind === "circle" && (mk.r < 4.8 || mk.r > 7.6)) {{
              radiusFailures.push(`${{combo}}/${{mk.key}}: circle r=${{mk.r}} out of [4.8, 7.6]`);
            }}
            if (mk.kind === "diamond" && (mk.r < 5.5 || mk.r > 6.5)) {{
              radiusFailures.push(`${{combo}}/${{mk.key}}: diamond half=${{mk.r}} out of [5.5, 6.5]`);
            }}
          }}

          for (const lbl of labels) {{
            if (lbl.xMin < 76 || lbl.xMax > 822 || lbl.yMin < 36 || lbl.yMax > 482) {{
              boundFailures.push(
                `${{combo}}/${{lbl.key}}: box [${{lbl.xMin.toFixed(1)}},${{lbl.xMax.toFixed(1)}}]x[${{lbl.yMin.toFixed(1)}},${{lbl.yMax.toFixed(1)}}] out of plot`
              );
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
              const nx = Math.max(a.xMin, Math.min(mk.cx, a.xMax));
              const ny = Math.max(a.yMin, Math.min(mk.cy, a.yMax));
              const d = Math.hypot(mk.cx - nx, mk.cy - ny);
              if (d < mk.r + 7.5) {{
                markerOverlapFailures.push(`${{combo}}: label ${{a.key}} vs marker ${{mk.key}} (d=${{d.toFixed(1)}}, r=${{mk.r}})`);
              }}
            }}
          }}

          const labelByKey = Object.fromEntries(labels.map((l) => [l.key, l]));
          for (const c of connectors) {{
            const own = labelByKey[c.key];
            if (own && segHitsBox(c.x1, c.y1, c.x2, c.y2, own)) {{
              connectorSelfFailures.push(`${{combo}}/${{c.key}}: connector enters own label box`);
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
    connectorSelfFailures,
    radiusFailures,
    boundFailures,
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

    # Default viewBox and legend synced with all 19 models (10 diamond Decision Models)
    assert res["defaultViewBoxOk"] is True
    assert res["defaultLegendCount"] == 19
    assert res["defaultDiamondCount"] == 10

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
    assert res["connectorSelfFailures"] == [], (
        f"Connector self-crossing failures: {res['connectorSelfFailures']}"
    )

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

    # Clicking "Switch to Backup selectivity" activates trapsel and syncs 10 diamond legend items
    assert res["afterTrapselAxis"] == "trapsel"
    assert res["afterTrapselProto"] == "dm_fullctx"
    assert res["afterTrapselHasEmpty"] is False
    assert res["afterTrapselLegendItems"] == 10
    assert res["afterTrapselDiamonds"] == 10

    # Clicking "Show All Matched Models" activates all and syncs all 19 matched models (10 diamond Interactive DMs + 9 LLMs) on probe
    assert res["afterAllAxis"] == "probe"
    assert res["afterAllProto"] == "all"
    assert res["afterAllHasEmpty"] is False
    assert res["afterAllLegendItems"] == 19
    assert res["afterAllDiamonds"] == 10

    # Generic empty state on All Protocols when all models lack probe metrics
    assert res["allNoProbeHasEmpty"] is True
    assert res["allNoProbeHasTrapselBtn"] is True
    assert res["allNoProbeHasAllBtn"] is False
    assert res["allNoProbeLegendItems"] == 0


@pytest.mark.skipif(
    shutil.which("node") is None, reason="Node.js runtime not available"
)
def test_capability_3d_dynamic_scaling_across_splits_and_protocols(
    tmp_path: Path,
) -> None:
    """3D capability space scaling must remain unclipped and anchored at y=0 across all splits & protocols."""
    assets_dir = tmp_path / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)
    (assets_dir / "package.json").write_text('{"type": "module"}\n', encoding="utf-8")
    three_copy = assets_dir / "spof-three.js"
    three_copy.write_text(THREE_JS.read_text(encoding="utf-8"), encoding="utf-8")
    vendor_src = SITE_DIR / "assets" / "vendor"
    vendor_dst = assets_dir / "vendor"
    if vendor_src.is_dir() and not vendor_dst.exists():
        vendor_dst.symlink_to(vendor_src)

    driver_path = tmp_path / "verify_3d.mjs"
    driver_path.write_text(
        """
import fs from "node:fs";
import { initCapabilitySpace3D } from "./assets/spof-three.js";
const computeCapability3DScale = initCapabilitySpace3D.computeScale;

const data = JSON.parse(fs.readFileSync(process.argv[2], "utf8"));
const splits = ["all", "d2", "d3", "cold"];
const protocols = ["all", "llm", "dm"];

const failures = [];
const snapshots = {};

for (const proto of protocols) {
  const models = proto === "llm"
    ? data.v07_models.filter((m) => !m.is_decision_model)
    : proto === "dm"
      ? data.v07_models.filter((m) => Boolean(m.is_decision_model))
      : data.v07_models;

  for (const split of splits) {
    const scale = computeCapability3DScale(models, data.offline_baselines, split);
    if (scale.mapY(0) !== 0) {
      failures.push(`${proto}/${split}: mapY(0) !== 0 (${scale.mapY(0)})`);
    }

    const mapped = {};
    for (const m of models) {
      const sp = scale.getSplit(m);
      const x = scale.mapX(sp.trap_sel_plain);
      const y = scale.mapY(sp.delta_v);
      const z = scale.mapZ(sp.active_recall);
      if (![x, y, z].every(Number.isFinite)) {
        failures.push(`${proto}/${split}/${m.key}: non-finite coords (${x}, ${y}, ${z})`);
      }
      if (Math.abs(x) >= 3.0) {
        failures.push(`${proto}/${split}/${m.key}: X clipped or at boundary (${x})`);
      }
      if (y <= -2.0 || y >= 2.0) {
        failures.push(`${proto}/${split}/${m.key}: Y clipped or out of (-2.0, 2.0) (${y})`);
      }
      if (z < -2.9 - 1e-9 || z > 2.9 + 1e-9) {
        failures.push(`${proto}/${split}/${m.key}: Z out of [-2.9, 2.9] (${z})`);
      }
      mapped[m.key] = { x, y, z, dv: sp.delta_v, sel: sp.trap_sel_plain };
    }

    const baselineCoords = {};
    for (const b of data.offline_baselines) {
      if (b.key === "do_nothing" || b.key === "overcautious_all_red") {
        const dv = scale.getBaselineDeltaV(b);
        if (split === "cold" && b.key === "overcautious_all_red") {
          if (dv !== null) {
            failures.push(`${proto}/${split}/baseline:${b.key}: expected null on cold, got ${dv}`);
          }
          baselineCoords[b.key] = { dv };
          continue;
        }
        if (dv === null || !Number.isFinite(Number(dv))) {
          failures.push(`${proto}/${split}/baseline:${b.key}: unexpected missing dv (${dv})`);
          continue;
        }
        const x = scale.mapX(0);
        const y = scale.mapY(dv);
        const z = scale.mapZ(0);
        if (!Number.isFinite(x) || Math.abs(x) >= 3.0) {
          failures.push(`${proto}/${split}/baseline:${b.key}: X out of (-3.0, 3.0) (${x})`);
        }
        if (!Number.isFinite(y) || y <= -2.0 || y >= 2.0) {
          failures.push(`${proto}/${split}/baseline:${b.key}: Y out of bounds (${y})`);
        }
        if (!Number.isFinite(z) || z < -2.9 - 1e-9 || z > 2.9 + 1e-9) {
          failures.push(`${proto}/${split}/baseline:${b.key}: Z out of [-2.9, 2.9] (${z})`);
        }
        baselineCoords[b.key] = { dv, x, y, z };
      }
    }

    snapshots[`${proto}/${split}`] = mapped;
    snapshots[`${proto}/${split}__baselines`] = baselineCoords;
  }
}

// Verify synthetic extreme models (> +60pp, > +$512.79k) remain distinct & unclipped
const synthetic = [
  { key: "m1", base_delta_v: 600, trap_sel_plain: 62, active_recall: 50 },
  { key: "m2", base_delta_v: 900, trap_sel_plain: 85, active_recall: 110 },
];
const synScale = computeCapability3DScale(synthetic, [], "all");
const synOut = {
  m1: { x: synScale.mapX(62), y: synScale.mapY(600), z: synScale.mapZ(50) },
  m2: { x: synScale.mapX(85), y: synScale.mapY(900), z: synScale.mapZ(110) },
};

// Verify empty models fallback returns finite values
const emptyScale = computeCapability3DScale([], [], "all");
const emptyOut = {
  x: emptyScale.mapX(0),
  y: emptyScale.mapY(0),
  z: emptyScale.mapZ(50),
};

console.log(JSON.stringify({ failures, snapshots, synOut, emptyOut }));
""",
        encoding="utf-8",
    )

    proc = subprocess.run(
        ["node", str(driver_path), str(BENCHMARK_DATA_JSON)],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise AssertionError(
            f"3D scale verification failed (rc={proc.returncode}):\n{proc.stderr}\n{proc.stdout}"
        )
    res = json.loads(proc.stdout)

    assert res["failures"] == [], f"3D scaling failures: {res['failures']}"

    # On d2 under matched probing, Gemini 4 Neon (+$533.99k) leads Claude Opus 5.5 (+$512.94k) and Clef 2 (+$452.06k), all strictly distinct
    d2 = res["snapshots"]["all/d2"]
    assert d2["gemini-4-neon"]["y"] > d2["claude-opus-5.5"]["y"] > d2["clef-2-dm"]["y"]
    assert d2["gemini-4-neon"]["x"] < 3.0

    # On cold split, Qwen-Max (-$421.13k) stays strictly above the -2.0 floor
    cold = res["snapshots"]["all/cold"]
    assert -2.0 < cold["qwen-max"]["y"] < 0

    # On cold split, overcautious_all_red returns null while do_nothing plots at (0pp, 0%)
    for proto in ("all", "llm", "dm"):
        cold_bl = res["snapshots"][f"{proto}/cold__baselines"]
        assert cold_bl["overcautious_all_red"]["dv"] is None
        assert cold_bl["do_nothing"]["dv"] is not None
        assert -3.0 < cold_bl["do_nothing"]["x"] < 3.0
        assert -2.9 - 1e-9 <= cold_bl["do_nothing"]["z"] <= 2.9 + 1e-9

    # On Tool-Calling LLMs cohort (all models > +32.9pp), mapX(0) and mapZ(0) stay inside bounds
    llm_all_bl = res["snapshots"]["llm/all__baselines"]
    assert llm_all_bl["do_nothing"]["x"] == llm_all_bl["overcautious_all_red"]["x"]
    assert llm_all_bl["do_nothing"]["z"] == llm_all_bl["overcautious_all_red"]["z"]
    assert -3.0 < llm_all_bl["do_nothing"]["x"] < 3.0
    assert -2.9 - 1e-9 <= llm_all_bl["do_nothing"]["z"] <= 2.9 + 1e-9

    # Synthetic extreme models above +60pp / +$512.79k remain strictly ordered and unclipped
    assert res["synOut"]["m2"]["x"] > res["synOut"]["m1"]["x"]
    assert res["synOut"]["m2"]["x"] < 3.0
    assert res["synOut"]["m2"]["y"] > res["synOut"]["m1"]["y"]
    assert res["synOut"]["m2"]["y"] < 2.0
    assert res["synOut"]["m2"]["z"] <= 2.9 + 1e-9

    # Empty fallback is finite and anchored at y=0
    assert res["emptyOut"]["y"] == 0
    assert all(isinstance(v, (int, float)) for v in res["emptyOut"].values())

    # spof-three.js dynamically maps baselines and renders cost, tokens, and cache hit % in 3D hover tooltip
    three_src = THREE_JS.read_text(encoding="utf-8")
    assert "mapX(0)" in three_src
    assert "mapZ(0)" in three_src
    assert "SPOF_LEADERBOARD_UTILS" in three_src
    assert "lb.tt.cost" in three_src
    assert "lb.tt.tokens" in three_src
    assert "lb.tt.cache" in three_src
    assert "offsetWidth" in three_src
    assert "offsetHeight" in three_src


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
            assert info["href"] == "submit.html#decision-model", (
                f"{key}: unexpected DM href {info['href']}"
            )
        elif key in replay_model_keys:
            expected_href = f"replays.html?left={key}"
            assert info["href"] == expected_href, (
                f"{key}: expected {expected_href}, got {info['href']}"
            )
        else:
            assert info["href"] == "replays.html", (
                f"{key}: non-replayed LLM should link to replays.html, got {info['href']}"
            )
