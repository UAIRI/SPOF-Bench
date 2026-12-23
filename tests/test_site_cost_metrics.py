"""Regression tests for cost, token, and cache metrics in the SPOF-Bench leaderboard."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SITE_DIR = REPO_ROOT / "site"
BENCHMARK_DATA = SITE_DIR / "data" / "benchmark_data.json"
INDEX_HTML = SITE_DIR / "index.html"
COMMON_JS = SITE_DIR / "assets" / "common.js"
LEADERBOARD_JS = SITE_DIR / "assets" / "leaderboard.js"
I18N_JS = SITE_DIR / "assets" / "i18n.js"

JSC_BINARY = Path(
    "/System/Library/Frameworks/JavaScriptCore.framework/Versions/Current/Helpers/jsc"
)

REQUIRED_I18N_KEYS = [
    "home.xaxis.cost",
    "home.xaxis.tokens",
    "lb.axis.cost",
    "lb.axis.tokens",
    "lb.col.cost",
    "lb.col.costRole",
    "lb.col.costTip",
    "lb.col.tokens",
    "lb.col.tokensTip",
    "lb.col.cache",
    "lb.col.cacheTip",
    "lb.cost.convertedTitle",
    "lb.cost.unpricedTitle",
    "lb.tt.cost",
    "lb.tt.tokens",
    "lb.tt.cache",
    "lb.drawer.costTitle",
    "lb.drawer.estCost",
    "lb.drawer.nativeRmb",
    "lb.drawer.totalTokens",
    "lb.drawer.cacheHit",
]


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


def test_benchmark_data_preserves_cost_and_token_fields() -> None:
    """All 23 v07_models retain expected cost, token, and cache fields without schema changes."""
    data = json.loads(BENCHMARK_DATA.read_text(encoding="utf-8"))
    models = data["v07_models"]
    assert len(models) == 23

    usd_priced = [m for m in models if m.get("est_usd") is not None]
    rmb_priced = [
        m for m in models if m.get("est_usd") is None and m.get("est_rmb") is not None
    ]
    unpriced = [
        m for m in models if m.get("est_usd") is None and m.get("est_rmb") is None
    ]

    assert len(usd_priced) == 18
    assert len(rmb_priced) == 4
    assert [m["key"] for m in unpriced] == ["deepseek-v4.1-flash-isoquant"]
    meta_muse = next(m for m in models if m["key"] == "meta-muse-ember-1.1")
    assert meta_muse["est_usd"] == 0.0
    ds_1214 = next(m for m in models if m["key"] == "deepseek-v4.1-flash-1214")
    assert ds_1214["est_usd"] == 7.08
    for m in models:
        assert isinstance(m.get("total_tokens_m"), (int, float))
        assert isinstance(m.get("cache_hit_pct"), (int, float))


def test_index_html_has_cost_and_tokens_xaxis_tabs() -> None:
    """#xaxis-tabs in site/index.html must expose cost and tokens tabs with i18n keys."""
    html = INDEX_HTML.read_text(encoding="utf-8")
    assert 'data-xaxis="cost"' in html
    assert 'data-i18n="home.xaxis.cost"' in html
    assert 'data-xaxis="tokens"' in html
    assert 'data-i18n="home.xaxis.tokens"' in html
    assert 'id="pareto-legend-items"' in html


def test_i18n_has_synchronized_en_and_zh_cost_keys(tmp_path: Path) -> None:
    """Every new cost/token/cache i18n key must exist and be non-empty in both EN and ZH."""
    i18n_src = I18N_JS.read_text(encoding="utf-8")
    script = f"""
globalThis.window = {{
  location: {{ search: "", href: "https://spof-bench.uairi.org/" }},
  addEventListener() {{}},
  dispatchEvent() {{}},
}};
globalThis.document = {{
  documentElement: {{ lang: "en" }},
  body: {{ getAttribute() {{ return null; }} }},
  addEventListener() {{}},
  querySelectorAll() {{ return []; }},
}};
globalThis.localStorage = {{ getItem() {{ return null; }}, setItem() {{}} }};
{i18n_src}
const keys = {json.dumps(REQUIRED_I18N_KEYS)};
const dict = window.SPOF_I18N.DICT;
const missingEn = keys.filter((k) => !dict.en[k] || !dict.en[k].trim());
const missingZh = keys.filter((k) => !dict.zh[k] || !dict.zh[k].trim());
__emit(JSON.stringify({{ checked: keys.length, missingEn, missingZh }}));
"""
    res = _run_js_script(script, tmp_path)
    assert res["checked"] == len(REQUIRED_I18N_KEYS)
    assert res["missingEn"] == []
    assert res["missingZh"] == []


def test_real_leaderboard_utils_cost_tokens_cache_and_log_bounds(
    tmp_path: Path,
) -> None:
    """Exercise real SPOF_LEADERBOARD_UTILS from site/assets/leaderboard.js."""
    src = LEADERBOARD_JS.read_text(encoding="utf-8")
    assert "const RMB_PER_USD = 7.25;" in src
    assert 'scale: "log10"' in src
    assert 'data-drawer-card="cost-tokens"' in src

    common_src = COMMON_JS.read_text(encoding="utf-8")
    i18n_src = I18N_JS.read_text(encoding="utf-8")
    data_json = BENCHMARK_DATA.read_text(encoding="utf-8")

    script = f"""
globalThis.document = {{
  documentElement: {{ lang: "en" }},
  body: {{ getAttribute() {{ return null; }} }},
  addEventListener() {{}},
  getElementById() {{ return null; }},
  querySelector() {{ return null; }},
  querySelectorAll() {{ return []; }},
}};
globalThis.localStorage = {{ getItem() {{ return null; }}, setItem() {{}} }};
globalThis.window = {{
  document: globalThis.document,
  location: {{ search: "", href: "http://localhost/" }},
  history: {{ replaceState() {{}} }},
  localStorage: globalThis.localStorage,
  addEventListener() {{}},
  dispatchEvent() {{}},
}};
{common_src}
{i18n_src}
{src}

const data = {data_json};
const U = window.SPOF_LEADERBOARD_UTILS;
const byKey = Object.fromEntries(data.v07_models.map((m) => [m.key, m]));

const out = {{
  fx: U.RMB_PER_USD,
  gemini: U.normalizeCost(byKey["gemini-4-neon"]),
  opus55: U.normalizeCost(byKey["claude-opus-5.5"]),
  gpt63: U.normalizeCost(byKey["gpt-6.3-astra"]),
  qwen4: U.normalizeCost(byKey["qwen4-max"]),
  qwen4Fmt: U.fmtCost(U.normalizeCost(byKey["qwen4-max"])),
  qwen4Title: U.fmtCostTitle(U.normalizeCost(byKey["qwen4-max"])),
  deepseek: U.normalizeCost(byKey["deepseek-v4.1-flash-isoquant"]),
  deepseekFmt: U.fmtCost(U.normalizeCost(byKey["deepseek-v4.1-flash-isoquant"])),
  metaMuse: U.normalizeCost(byKey["meta-muse-ember-1.1"]),
  metaMuseFmt: U.fmtCost(U.normalizeCost(byKey["meta-muse-ember-1.1"])),
  emptyStringCost: U.normalizeCost({{ est_usd: "", est_rmb: "   " }}),
  infinityCost: U.normalizeCost({{ est_usd: Infinity, est_rmb: -Infinity }}),
  boolCost: U.normalizeCost({{ est_usd: false, est_rmb: true }}),
  zeroUsdCost: U.normalizeCost({{ est_usd: 0 }}),
  zeroUsdFmt: U.fmtCost(U.normalizeCost({{ est_usd: 0 }})),
  tokensEdge: {{
    empty: U.fmtTokens(""),
    spaces: U.fmtTokens("  "),
    nullVal: U.fmtTokens(null),
    undefVal: U.fmtTokens(undefined),
    inf: U.fmtTokens(Infinity),
    negInf: U.fmtTokens(-Infinity),
    nan: U.fmtTokens(NaN),
    boolVal: U.fmtTokens(false),
    zero: U.fmtTokens(0),
    numStr: U.fmtTokens("12.345"),
  }},
  cacheEdge: {{
    empty: U.fmtCacheHit(""),
    spaces: U.fmtCacheHit("  "),
    nullVal: U.fmtCacheHit(null),
    undefVal: U.fmtCacheHit(undefined),
    inf: U.fmtCacheHit(Infinity),
    nan: U.fmtCacheHit(NaN),
    boolVal: U.fmtCacheHit(false),
    zero: U.fmtCacheHit(0),
    numStr: U.fmtCacheHit("88.88"),
  }},
  logBounds: {{
    empty: U.niceLogBounds([]),
    nonPositive: U.niceLogBounds([0, -5, NaN, Infinity, null]),
    singleGap: U.niceLogBounds([3]),
    subFiveCents: U.niceLogBounds([0.001, 0.01]),
    aboveFiveHundred: U.niceLogBounds([1000, 25000]),
    wideSpan: U.niceLogBounds([0.0001, 100000]),
    realData: U.niceLogBounds(
      data.v07_models
        .map((m) => U.normalizeCost(m))
        .filter((c) => c && c.usd > 0)
        .map((c) => c.usd)
    ),
  }},
}};
__emit(JSON.stringify(out));
"""
    res = _run_js_script(script, tmp_path)

    assert res["fx"] == 7.25
    assert res["gemini"] == {"usd": 51.1, "converted": False, "nativeRmb": None}
    assert res["opus55"] == {"usd": 63.03, "converted": False, "nativeRmb": None}
    assert res["gpt63"] == {"usd": 50.59, "converted": False, "nativeRmb": None}
    assert res["qwen4"]["converted"] is True
    assert res["qwen4"]["nativeRmb"] == 208.57
    assert f"{res['qwen4']['usd']:.2f}" == "28.77"
    assert res["qwen4Fmt"] == "~$28.77"
    assert "208.57" in res["qwen4Title"]
    assert res["deepseek"] is None
    assert res["deepseekFmt"] == "—"
    assert res["metaMuse"] == {"usd": 0, "converted": False, "nativeRmb": None}
    assert res["metaMuseFmt"] == "$0.00"

    # Empty string, whitespace, Infinity, and boolean must not coerce to 0 or finite
    assert res["emptyStringCost"] is None
    assert res["infinityCost"] is None
    assert res["boolCost"] is None
    assert res["zeroUsdCost"] == {"usd": 0, "converted": False, "nativeRmb": None}
    assert res["zeroUsdFmt"] == "$0.00"

    for bad_key in (
        "empty",
        "spaces",
        "nullVal",
        "undefVal",
        "inf",
        "negInf",
        "nan",
        "boolVal",
    ):
        assert res["tokensEdge"][bad_key] == "—", f"fmtTokens({bad_key}) should be —"
    assert res["tokensEdge"]["zero"] == "0.00M"
    assert res["tokensEdge"]["numStr"] == "12.35M"

    for bad_key in ("empty", "spaces", "nullVal", "undefVal", "inf", "nan", "boolVal"):
        assert res["cacheEdge"][bad_key] == "—", f"fmtCacheHit({bad_key}) should be —"
    assert res["cacheEdge"]["zero"] == "0.0%"
    assert res["cacheEdge"]["numStr"] == "88.9%"

    # niceLogBounds must return finite bounds and non-empty positive ticks across all edge cases
    for name, b in res["logBounds"].items():
        assert isinstance(b["minLog"], (int, float)), f"{name}: minLog not numeric"
        assert isinstance(b["maxLog"], (int, float)), f"{name}: maxLog not numeric"
        assert b["maxLog"] > b["minLog"], f"{name}: maxLog must exceed minLog"
        ticks = b["ticks"]
        assert isinstance(ticks, list) and len(ticks) >= 1, (
            f"{name}: ticks must be non-empty"
        )
        assert all(isinstance(v, (int, float)) and v > 0 for v in ticks), (
            f"{name}: ticks must be positive finite"
        )

    assert res["logBounds"]["empty"]["ticks"] == [0.1, 1, 10, 100]
    assert res["logBounds"]["nonPositive"]["ticks"] == [0.1, 1, 10, 100]
    assert len(res["logBounds"]["singleGap"]["ticks"]) >= 1
    assert any(t < 0.05 for t in res["logBounds"]["subFiveCents"]["ticks"])
    assert any(t > 500 for t in res["logBounds"]["aboveFiveHundred"]["ticks"])
    assert any(t < 0.05 for t in res["logBounds"]["wideSpan"]["ticks"])
    assert any(t > 500 for t in res["logBounds"]["wideSpan"]["ticks"])
    assert res["logBounds"]["realData"]["ticks"] == [
        0.2,
        0.5,
        1,
        2,
        5,
        10,
        20,
        50,
        100,
    ]


def test_real_leaderboard_dom_cost_sorting_unpriced_and_empty_state(
    tmp_path: Path,
) -> None:
    """Mount real leaderboard.js and verify cost/token chart, sorting, drawers, PR #43 empty state, and PR #47 null safety."""
    common_src = COMMON_JS.read_text(encoding="utf-8")
    i18n_src = I18N_JS.read_text(encoding="utf-8")
    lb_src = LEADERBOARD_JS.read_text(encoding="utf-8")
    bundle_json = json.dumps(common_src + "\n" + i18n_src + "\n" + lb_src)
    data_json = BENCHMARK_DATA.read_text(encoding="utf-8")

    script = f"""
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
  let sortButtons = {{}};
  let modelRows = {{}};
  return {{
    get innerHTML() {{ return html; }},
    set innerHTML(val) {{
      html = String(val);
      actionButtons = {{}};
      sortButtons = {{}};
      modelRows = {{}};
      let m;
      const reAction = /data-empty-action="([^"]+)"/g;
      while ((m = reAction.exec(html)) !== null) {{
        const action = m[1];
        const listeners = {{}};
        actionButtons[action] = {{
          addEventListener(evt, fn) {{ (listeners[evt] = listeners[evt] || []).push(fn); }},
          click() {{ for (const fn of listeners.click || []) fn(); }},
        }};
      }}
      const reSort = /data-sort="([^"]+)"/g;
      while ((m = reSort.exec(html)) !== null) {{
        const key = m[1];
        const listeners = {{}};
        sortButtons[key] = {{
          getAttribute(k) {{ return k === "data-sort" ? key : null; }},
          focus() {{}},
          addEventListener(evt, fn) {{ (listeners[evt] = listeners[evt] || []).push(fn); }},
          click() {{ for (const fn of listeners.click || []) fn(); }},
        }};
      }}
      const reRow = /data-model-row="([^"]+)"/g;
      while ((m = reRow.exec(html)) !== null) {{
        const key = m[1];
        const listeners = {{}};
        modelRows[key] = {{
          getAttribute(k) {{ return k === "data-model-row" ? key : null; }},
          scrollIntoView() {{}},
          addEventListener(evt, fn) {{ (listeners[evt] = listeners[evt] || []).push(fn); }},
          click() {{ for (const fn of listeners.click || []) fn(); }},
        }};
      }}
    }},
    querySelector(sel) {{
      let match = sel.match(/\\[data-empty-action="([^"]+)"\\]/);
      if (match) return actionButtons[match[1]] || null;
      match = sel.match(/\\[data-sort="([^"]+)"\\]/);
      if (match) return sortButtons[match[1]] || null;
      match = sel.match(/\\[data-model-row="([^"]+)"\\]/);
      if (match) return modelRows[match[1]] || null;
      return null;
    }},
    querySelectorAll(sel) {{
      if (sel === "button.sort-btn") return Object.values(sortButtons);
      if (sel === "tr[data-model-row]") return Object.values(modelRows);
      return [];
    }},
  }};
}}

function runHarness(dataOverride) {{
  const xaxisGroup = makeTabGroup(
    "xaxis-tabs",
    "data-xaxis",
    ["trapsel", "actrec", "probe", "d3", "cost", "tokens"],
    "trapsel"
  );
  const splitGroup = makeTabGroup("split-tabs", "data-split", ["all", "d2", "d3", "cold"], "all");
  const protocolGroup = makeTabGroup("protocol-tabs", "data-protocol", ["all", "llm", "dm", "dm_fullctx"], "all");
  const advListeners = {{}};
  const advCheck = {{
    checked: true,
    addEventListener(evt, fn) {{ (advListeners[evt] = advListeners[evt] || []).push(fn); }},
    setChecked(v) {{
      this.checked = v;
      for (const fn of advListeners.change || []) fn();
    }},
  }};

  const paretoHost = makeHost();
  const legendHost = makeHost();
  const tooltipEl = {{ classList: makeClassList(["chart-tooltip"]), style: {{}}, innerHTML: "" }};
  const theadEl = makeHost();
  const tbodyEl = makeHost();
  const refStripEl = makeHost();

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
    "show-advanced": advCheck,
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

  const runCode = new Function(
    {bundle_json}
  );
  runCode();

  for (const fn of docListeners.DOMContentLoaded || []) fn();

  return {{
    xaxisGroup,
    splitGroup,
    protocolGroup,
    advCheck,
    paretoHost,
    legendHost,
    theadEl,
    tbodyEl,
  }};
}}

function rowOrder(tbodyHtml) {{
  return [...tbodyHtml.matchAll(/data-model-row="([^"]+)"/g)].map((m) => m[1]);
}}

function plotNodeKeys(svgHtml) {{
  return [...svgHtml.matchAll(/class="pareto-node" data-key="([^"]+)"/g)].map((m) => m[1]);
}}

(async () => {{
  const rawData = {data_json};
  const env = runHarness(rawData);
  await new Promise((r) => setTimeout(r, 20));

  // 1. Core vs advanced columns
  const advHead = env.theadEl.innerHTML;
  env.advCheck.setChecked(false);
  const coreHead = env.theadEl.innerHTML;
  env.advCheck.setChecked(true);

  // 2. Sorting by run_cost_usd desc and asc keeps unpriced deepseek-v4.1-flash-isoquant last
  env.theadEl.querySelector('[data-sort="run_cost_usd"]').click();
  const costDescOrder = rowOrder(env.tbodyEl.innerHTML);
  env.theadEl.querySelector('[data-sort="run_cost_usd"]').click();
  const costAscOrder = rowOrder(env.tbodyEl.innerHTML);

  // 3. Expand qwen4-max drawer (RMB native note), deepseek drawer (unpriced dash), and meta-muse drawer ($0.00 free tier)
  env.tbodyEl.querySelector('[data-model-row="qwen4-max"]').click();
  const qwenDrawerHtml = env.tbodyEl.innerHTML;
  env.tbodyEl.querySelector('[data-model-row="deepseek-v4.1-flash-isoquant"]').click();
  const dsDrawerHtml = env.tbodyEl.innerHTML;
  env.tbodyEl.querySelector('[data-model-row="meta-muse-ember-1.1"]').click();
  const metaMuseDrawerHtml = env.tbodyEl.innerHTML;

  // 4. Pareto X-axis: cost excludes unpriced deepseek & $0.00 free-tier meta-muse (17 nodes), tokens plots all 19
  env.xaxisGroup.clickValue("cost");
  const costSvg = env.paretoHost.innerHTML;
  const costNodeKeys = plotNodeKeys(costSvg);
  const costLegendCount = (env.legendHost.innerHTML.match(/class="legend-item"/g) || []).length;

  env.xaxisGroup.clickValue("tokens");
  const tokensSvg = env.paretoHost.innerHTML;
  const tokensNodeKeys = plotNodeKeys(tokensSvg);
  const tokensLegendCount = (env.legendHost.innerHTML.match(/class="legend-item"/g) || []).length;

  // 5. PR #43 empty-state card preserved for dm_fullctx + probe (while interactive dm + probe plots 10 models)
  env.protocolGroup.clickValue("dm");
  env.xaxisGroup.clickValue("probe");
  const dmInteractiveProbeNodeCount = plotNodeKeys(env.paretoHost.innerHTML).length;
  env.protocolGroup.clickValue("dm_fullctx");
  env.xaxisGroup.clickValue("probe");
  const dmProbeHtml = env.paretoHost.innerHTML;

  // 6. Empty plotModels on cost axis (all models unpriced) renders PR #43 empty-state card and recovers cleanly
  const allUnpriced = JSON.parse(JSON.stringify(rawData));
  for (const m of allUnpriced.v07_models) {{
    m.est_usd = null;
    m.est_rmb = null;
  }}
  const envUnpriced = runHarness(allUnpriced);
  await new Promise((r) => setTimeout(r, 20));
  envUnpriced.xaxisGroup.clickValue("cost");
  const unpricedCostHtml = envUnpriced.paretoHost.innerHTML;
  const unpricedCostLegendItems = (envUnpriced.legendHost.innerHTML.match(/class="legend-item"/g) || []).length;
  envUnpriced.paretoHost.querySelector('[data-empty-action="trapsel"]').click();
  const afterRecoveryAxis = envUnpriced.xaxisGroup.activeValue();
  const afterRecoveryEmpty = envUnpriced.paretoHost.innerHTML.includes("pareto-empty-overlay");

  // 7. PR #47 null-safe compact submission renders cleanly without crashing
  const compactData = JSON.parse(JSON.stringify(rawData));
  const compactModel = JSON.parse(JSON.stringify(compactData.v07_models[0]));
  compactModel.key = "compact-llm";
  compactModel.label = "Compact LLM";
  compactModel.is_decision_model = false;
  compactModel.is_full_context = false;
  compactModel.est_usd = null;
  compactModel.est_rmb = null;
  compactModel.total_tokens_m = null;
  compactModel.cache_hit_pct = null;
  compactModel.pct_bal_ref = null;
  compactModel.underlying_probe_pct = null;
  compactModel.d3_reprobe_pct = null;
  compactModel.d3_nb_revision_pct = null;
  for (const s of Object.values(compactModel.splits || {{}})) {{
    s.underlying_probe_pct = null;
    s.vendor_probe_pct = null;
    s.relay_probe_pct = null;
    s.memo_probe_pct = null;
    s.trap_sel_plain = null;
    s.active_recall = null;
  }}
  compactData.v07_models = [compactModel];
  const envCompact = runHarness(compactData);
  await new Promise((r) => setTimeout(r, 20));
  envCompact.tbodyEl.querySelector('[data-model-row="compact-llm"]').click();
  const compactTableHtml = envCompact.tbodyEl.innerHTML;
  const compactSvgHtml = envCompact.paretoHost.innerHTML;

  __emit(JSON.stringify({{
    advHasCost: advHead.includes('data-sort="run_cost_usd"'),
    advHasTokens: advHead.includes('data-sort="total_tokens_m"'),
    advHasCache: advHead.includes('data-sort="cache_hit_pct"'),
    coreHasCost: coreHead.includes('data-sort="run_cost_usd"'),
    coreHasTokens: coreHead.includes('data-sort="total_tokens_m"'),
    coreHasCache: coreHead.includes('data-sort="cache_hit_pct"'),
    costDescOrder,
    costAscOrder,
    qwenDrawerHasCard: qwenDrawerHtml.includes('data-drawer-card="cost-tokens"'),
    qwenDrawerHasConverted: qwenDrawerHtml.includes("~$28.77") && qwenDrawerHtml.includes("¥208.57"),
    dsDrawerHasDash: dsDrawerHtml.includes('data-drawer-card="cost-tokens"') && dsDrawerHtml.includes("—"),
    metaMuseDrawerHasZeroUsd: metaMuseDrawerHtml.includes('data-drawer-card="cost-tokens"') && metaMuseDrawerHtml.includes("$0.00"),
    costNodeCount: costNodeKeys.length,
    costIncludesDeepseek: costNodeKeys.includes("deepseek-v4.1-flash-isoquant"),
    costIncludesMetaMuse: costNodeKeys.includes("meta-muse-ember-1.1"),
    costLegendCount,
    costHasInvalidNumber: costSvg.includes("NaN") || costSvg.includes("Infinity"),
    tokensNodeCount: tokensNodeKeys.length,
    tokensIncludesDeepseek: tokensNodeKeys.includes("deepseek-v4.1-flash-isoquant"),
    tokensIncludesMetaMuse: tokensNodeKeys.includes("meta-muse-ember-1.1"),
    tokensLegendCount,
    tokensHasInvalidNumber: tokensSvg.includes("NaN") || tokensSvg.includes("Infinity"),
    dmInteractiveProbeNodeCount,
    dmProbeHasEmptyOverlay: dmProbeHtml.includes("pareto-empty-overlay"),
    unpricedCostHasEmptyOverlay: unpricedCostHtml.includes("pareto-empty-overlay"),
    unpricedCostHasTrapselAction: unpricedCostHtml.includes('data-empty-action="trapsel"'),
    unpricedCostHasInvalidNumber: unpricedCostHtml.includes("NaN") || unpricedCostHtml.includes("Infinity"),
    unpricedCostLegendItems,
    afterRecoveryAxis,
    afterRecoveryEmpty,
    compactHasPrimDash: compactSvgHtml.includes("Prim —"),
    compactTableHasCompactNote: compactTableHtml.includes("compact submission"),
    compactHasInvalidNumber: compactSvgHtml.includes("NaN") || compactSvgHtml.includes("Infinity"),
  }}));
}})();
"""
    res = _run_js_script(script, tmp_path)

    # Core vs Advanced columns
    assert res["advHasCost"] is True
    assert res["advHasTokens"] is True
    assert res["advHasCache"] is True
    assert res["coreHasCost"] is True
    assert res["coreHasTokens"] is False
    assert res["coreHasCache"] is False

    # Cost sorting keeps unpriced model last in both directions and places $0.00 free tier first ascending
    assert res["costDescOrder"][0] == "claude-opus-5.5"
    assert res["costDescOrder"][-1] == "deepseek-v4.1-flash-isoquant"
    assert res["costAscOrder"][0] == "meta-muse-ember-1.1"
    assert res["costAscOrder"][1] == "nemotron-3-ultra-550b-a55b"
    assert res["costAscOrder"][2] == "pplx-decider-v1.2-dm"
    assert res["costAscOrder"][-1] == "deepseek-v4.1-flash-isoquant"

    # Row drawers
    assert res["qwenDrawerHasCard"] is True
    assert res["qwenDrawerHasConverted"] is True
    assert res["dsDrawerHasDash"] is True
    assert res["metaMuseDrawerHasZeroUsd"] is True

    # Pareto cost & tokens plots ($0.00 free-tier meta-muse excluded from log10 cost axis, included in tokens)
    assert res["costNodeCount"] == 20
    assert res["costIncludesDeepseek"] is False
    assert res["costIncludesMetaMuse"] is False
    assert res["costLegendCount"] == 20
    assert res["costHasInvalidNumber"] is False

    assert res["tokensNodeCount"] == 23
    assert res["tokensIncludesDeepseek"] is True
    assert res["tokensIncludesMetaMuse"] is True
    assert res["tokensLegendCount"] == 23
    assert res["tokensHasInvalidNumber"] is False

    # PR #43 empty-state overlay preserved for dm_fullctx+probe and all-unpriced cost; interactive dm+probe plots 12
    assert res["dmInteractiveProbeNodeCount"] == 12
    assert res["dmProbeHasEmptyOverlay"] is True
    assert res["unpricedCostHasEmptyOverlay"] is True
    assert res["unpricedCostHasTrapselAction"] is True
    assert res["unpricedCostHasInvalidNumber"] is False
    assert res["unpricedCostLegendItems"] == 0
    assert res["afterRecoveryAxis"] == "trapsel"
    assert res["afterRecoveryEmpty"] is False

    # PR #47 null-safe compact submission
    assert res["compactHasPrimDash"] is True
    assert res["compactTableHasCompactNote"] is True
    assert res["compactHasInvalidNumber"] is False
