"""Regression tests for URL-synced filter bar, multi-row expand, compare drawer, and CSV export."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SITE_DIR = REPO_ROOT / "site"
BENCHMARK_DATA = SITE_DIR / "data" / "benchmark_data.json"
INDEX_HTML = SITE_DIR / "index.html"
COMMON_JS = SITE_DIR / "assets" / "common.js"
I18N_JS = SITE_DIR / "assets" / "i18n.js"
LEADERBOARD_JS = SITE_DIR / "assets" / "leaderboard.js"

REQUIRED_NEW_I18N_KEYS = [
    "home.proto.all",
    "home.proto.llm",
    "home.proto.dm",
    "home.proto.dmFullctx",
    "lb.filter.ariaRegion",
    "lb.filter.searchPlaceholder",
    "lb.filter.searchAria",
    "lb.filter.familyAria",
    "lb.filter.allFamilies",
    "lb.filter.reasoningAria",
    "lb.filter.reasonAll",
    "lb.filter.reasonYes",
    "lb.filter.reasonNo",
    "lb.filter.copyLink",
    "lb.filter.copiedLink",
    "lb.filter.exportCsv",
    "lb.filter.exportedCsv",
    "lb.filter.reset",
    "lb.filter.noMatches",
    "lb.compare.colAria",
    "lb.compare.ariaRegion",
    "lb.compare.selectModel",
    "lb.compare.maxHint",
    "lb.compare.comparing",
    "lb.compare.comparingOne",
    "lb.compare.clear",
    "lb.compare.remove",
    "lb.compare.caseStudies",
    "lb.compare.netGain",
    "lb.compare.selectivity",
    "lb.compare.lossCut",
    "lb.compare.runCost",
    "lb.compare.primaryDoc",
]


def _run_node_script(script_body: str, tmp_path: Path) -> dict:
    node = shutil.which("node")
    if not node:
        pytest.skip("Node.js runtime is not available")
    driver = tmp_path / "driver.js"
    driver.write_text(script_body, encoding="utf-8")
    proc = subprocess.run([node, str(driver)], capture_output=True, text=True)
    if proc.returncode != 0:
        raise AssertionError(
            f"Node driver failed (rc={proc.returncode}):\n{proc.stderr}\n{proc.stdout}"
        )
    lines = [line for line in proc.stdout.splitlines() if line.strip()]
    assert lines, f"Node driver produced no output (stderr={proc.stderr!r})"
    return json.loads(lines[-1])


def test_index_html_filter_bar_and_no_hardcoded_protocol_counts() -> None:
    """site/index.html must include filter bar & compare drawer and omit hardcoded protocol counts."""
    html = INDEX_HTML.read_text(encoding="utf-8")
    proto_block = re.search(
        r'<div[^>]+id="protocol-tabs"[^>]*>(.*?)</div>', html, flags=re.DOTALL
    )
    assert proto_block is not None, "Missing #protocol-tabs in site/index.html"
    proto_html = proto_block.group(1)
    assert "(18)" not in proto_html
    assert "(8)" not in proto_html
    assert "(10)" not in proto_html

    for expected_id in (
        'id="lb-filter-bar"',
        'id="lb-search"',
        'id="lb-family-select"',
        'id="reasoning-tabs"',
        'data-reasoning="all"',
        'data-reasoning="yes"',
        'data-reasoning="no"',
        'id="lb-copy-link"',
        'id="lb-export-csv"',
        'id="lb-compare-drawer"',
    ):
        assert expected_id in html, f"Missing {expected_id} in site/index.html"


def test_i18n_has_synchronized_en_zh_filter_and_compare_keys(tmp_path: Path) -> None:
    """All new filter/compare i18n keys must exist in EN and ZH, and proto labels must omit counts."""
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
const keys = {json.dumps(REQUIRED_NEW_I18N_KEYS)};
const dict = window.SPOF_I18N.DICT;
const missingEn = keys.filter((k) => !dict.en[k] || !dict.en[k].trim());
const missingZh = keys.filter((k) => !dict.zh[k] || !dict.zh[k].trim());
const protoCountsEn = ["home.proto.all", "home.proto.llm", "home.proto.dm", "home.proto.dmFullctx"]
  .filter((k) => /\\(\\d+\\)/.test(dict.en[k]));
const protoCountsZh = ["home.proto.all", "home.proto.llm", "home.proto.dm", "home.proto.dmFullctx"]
  .filter((k) => /\\(\\d+\\)/.test(dict.zh[k]));
console.log(JSON.stringify({{ missingEn, missingZh, protoCountsEn, protoCountsZh }}));
"""
    res = _run_node_script(script, tmp_path)
    assert res["missingEn"] == []
    assert res["missingZh"] == []
    assert res["protoCountsEn"] == []
    assert res["protoCountsZh"] == []


def test_leaderboard_utils_filtering_url_sync_and_csv_export(tmp_path: Path) -> None:
    """Exercise filterModels, parseUrlState, serializeUrlState, csvEscape, and buildLeaderboardCsv."""
    data_text = BENCHMARK_DATA.read_text(encoding="utf-8")
    common_src = COMMON_JS.read_text(encoding="utf-8")
    i18n_src = I18N_JS.read_text(encoding="utf-8")
    lb_src = LEADERBOARD_JS.read_text(encoding="utf-8")

    script = f"""
const rawData = {data_text};
globalThis.window = {{
  location: {{ search: "", href: "http://localhost/", pathname: "/", hash: "" }},
  history: {{ replaceState() {{}} }},
  addEventListener() {{}},
  dispatchEvent() {{}},
}};
globalThis.document = {{
  documentElement: {{ lang: "en" }},
  body: {{ getAttribute() {{ return null; }} }},
  addEventListener() {{}},
  getElementById() {{ return null; }},
  querySelector() {{ return null; }},
  querySelectorAll() {{ return []; }},
}};
globalThis.localStorage = {{ getItem() {{ return null; }}, setItem() {{}} }};
{common_src}
{i18n_src}
{lb_src}

const U = window.SPOF_LEADERBOARD_UTILS;

// 1. Families
const families = U.getUniqueFamilies(rawData);

// 2. Filtering: protocol + search + family + reasoning
const qwenReasoningLlms = U.filterModels(rawData, {{
  protocol: "llm",
  search: "qwen",
  family: "",
  reasoning: "yes",
}}).map((m) => m.key);

const qwenNonReasoning = U.filterModels(rawData, {{
  protocol: "all",
  search: "qwen",
  family: "",
  reasoning: "no",
}}).map((m) => m.key);

const alibabaFamily = U.filterModels(rawData, {{
  protocol: "all",
  search: "",
  family: "Alibaba Qwen 4",
  reasoning: "all",
}}).map((m) => m.key);

// 3. URL parsing (valid + malformed fallback + compare cap at 4)
const parsedValid = U.parseUrlState(
  "?protocol=llm&split=d3&q=Qwen&reasoning=yes&sort=trap_sel_plain&dir=asc&xaxis=cost&adv=0&compare=gemini-4-neon,qwen4-max,claude-opus-5.5,glm-5.4,gpt-6.3-astra",
  rawData
);
const parsedMalformed = U.parseUrlState(
  "?protocol=bogus&split=invalid&family=DoesNotExist&reasoning=maybe&sort=hack&dir=sideways&xaxis=nope&compare=unknown-model,gemini-4-neon,gemini-4-neon",
  rawData
);
const parsedAdvSortFallback = U.parseUrlState("?adv=0&sort=d3_delta_v", rawData);

// 4. URL serialization (preserves unrelated params like lang=zh, omits defaults)
const serialized = U.serializeUrlState({{
  split: "d3",
  protocol: "llm",
  search: "Qwen",
  family: "",
  reasoning: "yes",
  sortKey: "trap_sel_plain",
  sortDir: "asc",
  showAdvanced: true,
  xAxis: "trapsel",
  compareKeys: ["gemini-4-neon", "qwen4-max"],
}}, "?lang=zh");

const serializedDefaults = U.serializeUrlState({{
  split: "all",
  protocol: "all",
  search: "",
  family: "",
  reasoning: "all",
  sortKey: "delta_v",
  sortDir: "desc",
  showAdvanced: true,
  xAxis: "trapsel",
  compareKeys: [],
}}, "?lang=zh&split=d3&q=Qwen");

// 5. CSV escaping & RFC 4180 export
const escapedQuoteComma = U.csvEscape('Model "A", v2');
const escapedNewline = U.csvEscape("line1\\nline2");
const sampleModels = U.filterModels(rawData, {{
  protocol: "llm",
  search: "Qwen",
  family: "",
  reasoning: "yes",
}});
const colsCompact = [
  {{ k: "compare", label: "Compare" }},
  {{ k: "rank", label: "#" }},
  {{ k: "label", label: "Model" }},
  {{ k: "delta_v", label: "Cold Net Gain (n=4)" }},
  {{ k: "trap_sel_plain", label: "Backup Selectivity" }},
  {{ k: "active_recall", label: "Loss-Cut Rate" }},
  {{ k: "run_cost_usd", label: "Run Cost ($)" }},
];
const csv = U.buildLeaderboardCsv(
  sampleModels,
  sampleModels.map((m) => m.key),
  colsCompact,
  "cold",
  false
);

console.log(JSON.stringify({{
  familyCount: families.length,
  hasAlibabaQwen4: families.includes("Alibaba Qwen 4"),
  qwenReasoningLlms,
  qwenNonReasoning,
  alibabaFamily,
  parsedValid,
  parsedMalformed,
  parsedAdvSortFallback,
  serialized,
  serializedDefaults,
  escapedQuoteComma,
  escapedNewline,
  csv,
}}));
"""
    res = _run_node_script(script, tmp_path)
    assert res["familyCount"] >= 10
    assert res["hasAlibabaQwen4"] is True
    assert res["qwenReasoningLlms"] == ["qwen4-max", "qwen4-35b-a3b"]
    assert res["qwenNonReasoning"] == ["qwen-max"]
    assert res["alibabaFamily"] == ["qwen4-max"]

    pv = res["parsedValid"]
    assert pv["protocol"] == "llm"
    assert pv["split"] == "d3"
    assert pv["search"] == "Qwen"
    assert pv["reasoning"] == "yes"
    assert pv["sortKey"] == "trap_sel_plain"
    assert pv["sortDir"] == "asc"
    assert pv["xAxis"] == "cost"
    assert pv["showAdvanced"] is False
    assert pv["compareKeys"] == [
        "gemini-4-neon",
        "qwen4-max",
        "claude-opus-5.5",
        "glm-5.4",
    ]

    pm = res["parsedMalformed"]
    assert pm["protocol"] == "all"
    assert pm["split"] == "all"
    assert pm["family"] == ""
    assert pm["reasoning"] == "all"
    assert pm["sortKey"] == "delta_v"
    assert pm["sortDir"] == "desc"
    assert pm["xAxis"] == "trapsel"
    assert pm["compareKeys"] == ["gemini-4-neon"]

    assert res["parsedAdvSortFallback"]["sortKey"] == "delta_v"

    assert "lang=zh" in res["serialized"]
    assert "protocol=llm" in res["serialized"]
    assert "split=d3" in res["serialized"]
    assert "q=Qwen" in res["serialized"]
    assert "reasoning=yes" in res["serialized"]
    assert "sort=trap_sel_plain" in res["serialized"]
    assert "dir=asc" in res["serialized"]
    assert "compare=gemini-4-neon%2Cqwen4-max" in res["serialized"]
    assert res["serializedDefaults"] == "lang=zh"

    assert res["escapedQuoteComma"] == '"Model ""A"", v2"'
    assert res["escapedNewline"] == '"line1\nline2"'

    csv_lines = res["csv"].split("\r\n")
    assert len(csv_lines) == 3  # header + 2 Qwen reasoning LLMs
    assert csv_lines[0] == (
        "#,Model,Cold Net Gain (n=4),Backup Selectivity,Loss-Cut Rate,Run Cost ($)"
    )
    assert "Compare" not in csv_lines[0]
    assert "Qwen4-Max" in csv_lines[1]
    assert "Qwen4-35B-A3B" in csv_lines[2]


def test_leaderboard_dom_url_hydration_split_sort_multi_expand_and_compare_drawer(
    tmp_path: Path,
) -> None:
    """End-to-end DOM check for dynamic counts, URL hydration, split sort retention, multi-row expand, and compare drawer."""
    data_text = BENCHMARK_DATA.read_text(encoding="utf-8")
    common_src = COMMON_JS.read_text(encoding="utf-8")
    i18n_src = I18N_JS.read_text(encoding="utf-8")
    lb_src = LEADERBOARD_JS.read_text(encoding="utf-8")

    script = f"""
const rawData = {data_text};

function makeClassList(initial = []) {{
  const set = new Set(initial);
  return {{
    add(c) {{ set.add(c); }},
    remove(c) {{ set.delete(c); }},
    toggle(c, force) {{
      if (force === undefined) {{
        if (set.has(c)) {{ set.delete(c); return false; }}
        set.add(c); return true;
      }}
      if (force) set.add(c); else set.delete(c);
      return Boolean(force);
    }},
    contains(c) {{ return set.has(c); }},
  }};
}}

function makeBtn(attrs) {{
  const listeners = {{}};
  const a = {{ ...attrs }};
  return {{
    textContent: "",
    classList: makeClassList(a.active ? ["tab-btn", "active"] : ["tab-btn"]),
    getAttribute(k) {{ return a[k] ?? null; }},
    setAttribute(k, v) {{ a[k] = String(v); }},
    addEventListener(evt, fn) {{ (listeners[evt] = listeners[evt] || []).push(fn); }},
    click() {{ (listeners.click || []).forEach((fn) => fn({{ stopPropagation() {{}} }})); }},
  }};
}}

const protoBtns = [
  makeBtn({{ "data-protocol": "all", active: true }}),
  makeBtn({{ "data-protocol": "llm" }}),
  makeBtn({{ "data-protocol": "dm" }}),
  makeBtn({{ "data-protocol": "dm_fullctx" }}),
];
const splitBtns = [
  makeBtn({{ "data-split": "all", active: true }}),
  makeBtn({{ "data-split": "d2" }}),
  makeBtn({{ "data-split": "d3" }}),
  makeBtn({{ "data-split": "cold" }}),
];
const reasonBtns = [
  makeBtn({{ "data-reasoning": "all", active: true }}),
  makeBtn({{ "data-reasoning": "yes" }}),
  makeBtn({{ "data-reasoning": "no" }}),
];
const xaxisBtns = [
  makeBtn({{ "data-xaxis": "trapsel", active: true }}),
  makeBtn({{ "data-xaxis": "actrec" }}),
];

function makeContainer(btns) {{
  return {{
    querySelectorAll() {{ return btns; }},
  }};
}}

let rowListeners = {{}};
let cbListeners = {{}};
let sortListeners = {{}};

const theadEl = {{
  _html: "",
  get innerHTML() {{ return this._html; }},
  set innerHTML(val) {{
    this._html = String(val);
    sortListeners = {{}};
  }},
  querySelectorAll(sel) {{
    if (sel === "button.sort-btn") {{
      return [...this._html.matchAll(/data-sort="([^"]+)"/g)].map((m) => ({{
        getAttribute(k) {{ return k === "data-sort" ? m[1] : null; }},
        addEventListener(evt, fn) {{ sortListeners[m[1]] = fn; }},
      }}));
    }}
    return [];
  }},
  querySelector() {{ return null; }},
}};

const tbodyEl = {{
  _html: "",
  get innerHTML() {{ return this._html; }},
  set innerHTML(val) {{
    this._html = String(val);
    rowListeners = {{}};
    cbListeners = {{}};
  }},
  querySelectorAll(sel) {{
    if (sel === "tr[data-model-row]") {{
      return [...this._html.matchAll(/data-model-row="([^"]+)"/g)].map((m) => ({{
        getAttribute(k) {{ return k === "data-model-row" ? m[1] : null; }},
        addEventListener(evt, fn) {{ rowListeners[m[1]] = fn; }},
      }}));
    }}
    if (sel === "input.lb-compare-cb") {{
      return [...this._html.matchAll(/data-compare-key="([^"]+)"/g)].map((m) => ({{
        getAttribute(k) {{ return k === "data-compare-key" ? m[1] : null; }},
        addEventListener(evt, fn) {{
          if (evt === "change") cbListeners[m[1]] = fn;
        }},
      }}));
    }}
    return [];
  }},
}};

let drawerClearFn = null;
const drawerEl = {{
  hidden: true,
  _html: "",
  get innerHTML() {{ return this._html; }},
  set innerHTML(val) {{
    this._html = String(val);
    drawerClearFn = null;
  }},
  querySelector(sel) {{
    if (sel === "#lb-compare-clear" && this._html.includes('id="lb-compare-clear"')) {{
      return {{ addEventListener(evt, fn) {{ if (evt === "click") drawerClearFn = fn; }} }};
    }}
    return null;
  }},
  querySelectorAll() {{ return []; }},
}};

const searchEl = {{ value: "", addEventListener() {{}} }};
const familyEl = {{ value: "", innerHTML: "", addEventListener() {{}} }};
const advEl = {{ checked: true, addEventListener() {{}} }};
const paretoHost = {{ innerHTML: "", querySelector() {{ return null; }}, querySelectorAll() {{ return []; }} }};
const legendHost = {{ innerHTML: "" }};
const tooltipEl = {{ classList: makeClassList(["chart-tooltip"]), style: {{}}, innerHTML: "" }};
const refStripEl = {{ innerHTML: "" }};

const byId = {{
  "protocol-tabs": makeContainer(protoBtns),
  "split-tabs": makeContainer(splitBtns),
  "reasoning-tabs": makeContainer(reasonBtns),
  "xaxis-tabs": makeContainer(xaxisBtns),
  "lb-search": searchEl,
  "lb-family-select": familyEl,
  "show-advanced": advEl,
  "lb-thead": theadEl,
  "lb-tbody": tbodyEl,
  "lb-compare-drawer": drawerEl,
  "pareto-chart-container": paretoHost,
  "pareto-legend-items": legendHost,
  "pareto-tooltip": tooltipEl,
  "lb-ref-strip": refStripEl,
}};

const docListeners = {{}};
const winListeners = {{}};
const historyCalls = [];
const loc = {{
  href: "http://localhost/?protocol=llm&split=d3&q=Qwen&reasoning=yes&sort=trap_sel_plain&dir=asc",
  pathname: "/",
  search: "?protocol=llm&split=d3&q=Qwen&reasoning=yes&sort=trap_sel_plain&dir=asc",
  hash: "",
}};

const doc = {{
  documentElement: {{ lang: "en" }},
  body: {{ classList: makeClassList(), getAttribute() {{ return null; }} }},
  title: "",
  activeElement: null,
  addEventListener(evt, fn) {{ (docListeners[evt] = docListeners[evt] || []).push(fn); }},
  getElementById(id) {{ return byId[id] || null; }},
  querySelector(sel) {{ return sel.startsWith("#") ? byId[sel.slice(1)] || null : null; }},
  querySelectorAll(sel) {{
    if (sel === "#protocol-tabs [data-protocol]") return protoBtns;
    return [];
  }},
}};

const win = {{
  document: doc,
  location: loc,
  history: {{
    replaceState(_s, _t, url) {{
      historyCalls.push(url);
      const qIdx = url.indexOf("?");
      loc.search = qIdx >= 0 ? url.slice(qIdx) : "";
      loc.href = `http://localhost${{url}}`;
    }},
  }},
  localStorage: {{ getItem() {{ return null; }}, setItem() {{}} }},
  addEventListener(evt, fn) {{ (winListeners[evt] = winListeners[evt] || []).push(fn); }},
  dispatchEvent() {{}},
}};

globalThis.document = doc;
globalThis.window = win;
globalThis.history = win.history;
globalThis.localStorage = win.localStorage;
globalThis.fetch = async () => ({{ ok: true, status: 200, json: async () => rawData }});

{common_src}
{i18n_src}
{lb_src}

(async () => {{
  for (const fn of docListeners.DOMContentLoaded || []) fn();
  await new Promise((r) => setTimeout(r, 15));

  const protoTexts = protoBtns.map((b) => b.textContent);
  const initialRows = [...tbodyEl.innerHTML.matchAll(/data-model-row="([^"]+)"/g)].map((m) => m[1]);
  const initialSortAsc = theadEl.innerHTML.includes('aria-sort="ascending"');
  const initialParetoNodes = [...paretoHost.innerHTML.matchAll(/class="pareto-node" data-key="([^"]+)"/g)].map((m) => m[1]);

  // Reset to all protocols, clear search/reasoning via popstate, test sort retention across split switch
  loc.search = "";
  (winListeners.popstate || []).forEach((fn) => fn());
  const allRowsCount = [...tbodyEl.innerHTML.matchAll(/data-model-row="([^"]+)"/g)].length;

  // Sort by Loss-Cut Rate (active_recall) descending, then switch split from all -> d3
  sortListeners["active_recall"]();
  const sortBeforeSplit = loc.search;
  splitBtns[2].click(); // d3 (2-Hop)
  const sortAfterSplit = loc.search;
  const activeRecallStillSorted = /data-sort="active_recall"/.test(theadEl.innerHTML) &&
    theadEl.innerHTML.includes('aria-sort="descending"');

  // Multi-row expansion: click two different rows and verify both dna-rows remain open
  rowListeners["gemini-4-neon"]();
  rowListeners["qwen4-max"]();
  const openDetailCount = (tbodyEl.innerHTML.match(/class="dna-row"/g) || []).length;

  // Compare two tool-calling LLMs and check drawer + Case Studies link
  cbListeners["gemini-4-neon"]({{ stopPropagation() {{}} }});
  cbListeners["qwen4-max"]({{ stopPropagation() {{}} }});
  const drawerVisible = !drawerEl.hidden;
  const drawerHtml = drawerEl.innerHTML;
  const hasReplayDualLink = drawerHtml.includes("replays.html?left=gemini-4-neon&amp;right=qwen4-max");

  // Clear compare drawer
  drawerClearFn();
  const drawerHiddenAfterClear = drawerEl.hidden;

  console.log(JSON.stringify({{
    protoTexts,
    initialRows,
    initialSortAsc,
    initialParetoNodes,
    allRowsCount,
    sortBeforeSplit,
    sortAfterSplit,
    activeRecallStillSorted,
    openDetailCount,
    drawerVisible,
    hasReplayDualLink,
    drawerHiddenAfterClear,
  }}));
}})();
"""
    res = _run_node_script(script, tmp_path)
    assert res["protoTexts"] == [
        "All · Matched Budget (18)",
        "Tool-Calling LLMs (8)",
        "Decision Models · Interactive (10)",
        "Decision Models · Full-Ctx (10)",
    ]
    # On d3 split, Qwen4-35B-A3B has lower trap_sel_plain than Qwen4-Max, so asc order puts 35B first
    assert set(res["initialRows"]) == {"qwen4-max", "qwen4-35b-a3b"}
    assert res["initialRows"][0] == "qwen4-35b-a3b"
    assert res["initialSortAsc"] is True
    assert set(res["initialParetoNodes"]) == {"qwen4-max", "qwen4-35b-a3b"}

    assert res["allRowsCount"] == 18
    assert "sort=active_recall" in res["sortBeforeSplit"]
    assert "sort=active_recall" in res["sortAfterSplit"]
    assert "split=d3" in res["sortAfterSplit"]
    assert res["activeRecallStillSorted"] is True

    assert res["openDetailCount"] == 2
    assert res["drawerVisible"] is True
    assert res["hasReplayDualLink"] is True
    assert res["drawerHiddenAfterClear"] is True
