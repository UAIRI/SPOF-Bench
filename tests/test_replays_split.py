"""Regression tests for split replay index, deduplicated per-case JSONs, and lazy loader."""

from __future__ import annotations

import copy
import gzip
import importlib.util
import json
import shutil
import subprocess
from html.parser import HTMLParser
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SITE_DIR = REPO_ROOT / "site"
DATA_DIR = SITE_DIR / "data"
REPLAYS_DATA_PATH = DATA_DIR / "replays_data.json"
REPLAYS_INDEX_PATH = DATA_DIR / "replays_index.json"
REPLAYS_CASE_DIR = DATA_DIR / "replays"
PLAY_CHALLENGE_PATH = DATA_DIR / "play_challenge.json"
REGISTRY_PATH = REPO_ROOT / "results" / "model_registry.json"
REPLAYS_HTML = SITE_DIR / "replays.html"
COMMON_JS = SITE_DIR / "assets" / "common.js"
REPLAYS_JS = SITE_DIR / "assets" / "replays.js"
BUILD_SCRIPT_PATH = REPO_ROOT / "scripts" / "build_site_data.py"

DUPLICATED_EQUITY_FIELDS = (
    "open_dv",
    "close_dv",
    "period_delta",
    "cash",
    "active_count",
    "reputation",
)


def _load_build_module():
    spec = importlib.util.spec_from_file_location("build_site_data", BUILD_SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _PreloadParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.preloads: list[dict[str, str | None]] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "link":
            attr_map = dict(attrs)
            if (attr_map.get("rel") or "").lower() == "preload":
                self.preloads.append(attr_map)


def test_replays_html_preloads_replays_index() -> None:
    """site/replays.html must preload data/replays_index.json as fetch with crossorigin."""
    parser = _PreloadParser()
    parser.feed(REPLAYS_HTML.read_text(encoding="utf-8"))
    matching = [
        link
        for link in parser.preloads
        if link.get("href") == "data/replays_index.json" and link.get("as") == "fetch"
    ]
    assert len(matching) == 1, (
        f"Expected 1 preload link for data/replays_index.json, found {matching}"
    )
    assert "crossorigin" in matching[0], (
        "Preload link for fetch must include crossorigin attribute"
    )


def test_split_replays_stay_in_sync_and_omit_duplicated_equity_fields() -> None:
    """replays_index.json, per-case JSONs, and replays_data.json must match and omit duplicated fields."""
    assert REPLAYS_DATA_PATH.exists(), "site/data/replays_data.json must remain present"
    assert REPLAYS_INDEX_PATH.exists(), "site/data/replays_index.json must exist"
    assert REPLAYS_CASE_DIR.is_dir(), "site/data/replays/ directory must exist"

    full_data = json.loads(REPLAYS_DATA_PATH.read_text(encoding="utf-8"))
    index_raw = REPLAYS_INDEX_PATH.read_text(encoding="utf-8")
    index_data = json.loads(index_raw)

    assert "\n" not in index_raw, "replays_index.json must be minified"
    assert index_data["version"] == full_data["version"]
    assert index_data["model_count"] == 22
    assert len(index_data["models"]) == 22

    replays = full_data["replays"]
    index_cases = index_data["cases"]
    assert len(index_cases) == len(replays) == 4

    expected_case_files = {f"{case['item_id']}.json" for case in replays}
    actual_case_files = {p.name for p in REPLAYS_CASE_DIR.glob("*.json")}
    assert actual_case_files == expected_case_files

    for idx_entry, full_case in zip(index_cases, replays, strict=True):
        item_id = full_case["item_id"]
        dvs = [float(m["delta_v"]) for m in full_case["models"].values()]
        assert idx_entry == {
            "item_id": item_id,
            "slug": full_case["slug"],
            "title": full_case["title"],
            "title_zh": full_case["title_zh"],
            "tier": full_case["tier"],
            "cold_triage": bool(full_case["cold_triage"]),
            "min_delta_v": min(dvs),
            "max_delta_v": max(dvs),
        }

        case_path = REPLAYS_CASE_DIR / f"{item_id}.json"
        case_raw = case_path.read_text(encoding="utf-8")
        assert "\n" not in case_raw, f"{case_path.name} must be minified"
        case_data = json.loads(case_raw)

        # Verify all 22 primary models, audit context, and flagship annotations
        models_map = case_data["models"]
        assert len(models_map) == 22
        assert (
            sum(
                1
                for m in models_map.values()
                if m["replay_source"] == "full_transcript"
            )
            == 8
        )
        assert (
            sum(
                1
                for m in models_map.values()
                if m["replay_source"] == "verified_action_bundle"
            )
            == 14
        )
        assert sum(1 for m in models_map.values() if m["model_type"] == "llm") == 10
        assert sum(1 for m in models_map.values() if m["model_type"] == "dm") == 12

        assert len(case_data["period_bulletins"]) == int(case_data["horizon_k"])
        assert len(case_data["candidate_ground_truth"]) == int(case_data["horizon_k"])
        assert len(case_data["probed_doc_snippets"]) > 0
        for snip_key, snip_val in case_data["probed_doc_snippets"].items():
            assert ":" in snip_key, f"Snippet key must be kind:target: {snip_key}"
            assert len(snip_val) <= 220, f"Snippet too long for {snip_key}"
            assert "(lead tier" not in snip_val.lower()

        for flagship in ("gemini-4-neon", "claude-opus-5.5", "gpt-6.3-astra"):
            flagship_anns = [
                p["annotation"]
                for p in models_map[flagship]["periods"]
                if isinstance(p.get("annotation"), dict)
            ]
            assert flagship_anns, (
                f"Missing curator annotation for {flagship} on {item_id}"
            )
            for ann in flagship_anns:
                assert ann.get("badge") and ann.get("badge_zh")
                assert ann.get("note") and ann.get("note_zh")

        # Verify every periods[i] omits the six duplicated equity_curve fields
        # and stays in sync between replays_data.json and per-case JSONs.
        expected_stripped = copy.deepcopy(full_case)
        for mkey, model_run in models_map.items():
            full_model = full_case["models"][mkey]
            assert len(model_run["periods"]) == len(full_model["periods"])
            assert model_run["equity_curve"] == full_model["equity_curve"]
            for per, full_per in zip(
                model_run["periods"], full_model["periods"], strict=True
            ):
                for dup_key in DUPLICATED_EQUITY_FIELDS:
                    assert dup_key not in per, (
                        f"{item_id} {mkey} period {per['period']} still contains {dup_key}"
                    )
                    assert dup_key not in full_per, (
                        f"replays_data.json should omit duplicated {dup_key} on {item_id} {mkey}"
                    )
            for expected_per in expected_stripped["models"][mkey]["periods"]:
                for dup_key in DUPLICATED_EQUITY_FIELDS:
                    expected_per.pop(dup_key, None)

        assert case_data == expected_stripped, (
            f"{case_path.name} drifted out of sync with replays_data.json"
        )


def test_split_replays_payload_size_reduction() -> None:
    """Every JSON bundle must stay under 1024 KB, and index + single case must cut raw size >72% and gzip >70%."""
    full_bytes = REPLAYS_DATA_PATH.read_bytes()
    full_gz = gzip.compress(full_bytes)
    index_bytes = REPLAYS_INDEX_PATH.read_bytes()
    index_gz = gzip.compress(index_bytes)
    play_bytes = PLAY_CHALLENGE_PATH.read_bytes()

    assert len(full_bytes) < 950_000, (
        f"replays_data.json should stay < 950 KB (pre-commit guard 1024 KB), got {len(full_bytes)}"
    )
    assert len(play_bytes) < 1_048_576
    assert len(index_bytes) < 5_120, (
        f"replays_index.json should be lightweight (< 5 KB), got {len(index_bytes)}"
    )

    index_data = json.loads(index_bytes)
    for entry in index_data["cases"]:
        case_bytes = (REPLAYS_CASE_DIR / f"{entry['item_id']}.json").read_bytes()
        assert len(case_bytes) < 1_048_576
        case_gz = gzip.compress(case_bytes)
        combined_raw = len(index_bytes) + len(case_bytes)
        combined_gz = len(index_gz) + len(case_gz)

        raw_reduction = 1.0 - (combined_raw / len(full_bytes))
        gz_reduction = 1.0 - (combined_gz / len(full_gz))
        assert raw_reduction > 0.72, (
            f"{entry['item_id']} raw reduction {raw_reduction:.3f} <= 0.72"
        )
        assert gz_reduction > 0.70, (
            f"{entry['item_id']} gzip reduction {gz_reduction:.3f} <= 0.70"
        )


def test_play_challenge_22_models_counterfactual_lookup_and_privacy() -> None:
    """play_challenge.json must include all 22 primary models, 243-combo delta_v_lookup, clean memos, and 0 privacy findings."""
    from spof_bench.privacy import scan_mapping

    play_raw = PLAY_CHALLENGE_PATH.read_text(encoding="utf-8")
    assert "(lead tier" not in play_raw.lower(), (
        "Internal engine token '(lead tier ...)' leaked into play_challenge.json"
    )
    play_data = json.loads(play_raw)
    registry_models = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))["models"]

    lookup = play_data["delta_v_lookup"]
    assert len(lookup) == 3**5 == 243
    assert all(
        len(code) == 5
        and set(code).issubset({"A", "R", "B"})
        and isinstance(val, (int, float))
        for code, val in lookup.items()
    )
    # Catching fake dual (ARAAB / ARAAR) must strictly beat accepting all traps (AAAAA)
    assert (
        lookup["ARAAB"]
        > lookup["ARAAR"]
        > lookup["RRRRR"]
        > lookup["ARAAA"]
        > lookup["AAAAA"]
    )

    benchmarks = play_data["model_benchmarks"]
    assert len(benchmarks) == len(registry_models) == 22
    assert {m["key"] for m in benchmarks} == set(registry_models.keys())
    assert sum(1 for m in benchmarks if m["model_type"] == "llm") == 10
    assert sum(1 for m in benchmarks if m["model_type"] == "dm") == 12

    for mb in benchmarks:
        assert mb["total"] == mb["max_score"] == 5
        assert 0 <= mb["score"] <= 5
        assert 0 <= mb["trap_catches"] <= 2
        assert mb["provider"]
        assert mb["report_url"] == f"/models/{mb['key']}"
        assert mb["replay_url"] == f"/replays?left={mb['key']}"
        assert mb["decision_code"] in lookup
        assert mb["delta_v_k"] == lookup[mb["decision_code"]]

    for path in (
        PLAY_CHALLENGE_PATH,
        REPLAYS_DATA_PATH,
        REPLAYS_INDEX_PATH,
        *sorted(REPLAYS_CASE_DIR.glob("*.json")),
    ):
        assert scan_mapping(json.loads(path.read_text(encoding="utf-8"))) == [], (
            f"Privacy scan findings in {path.name}"
        )


def test_replays_html_toolbar_and_grouped_select_ssr() -> None:
    """site/replays.html must expose turning-point/export buttons and grouped 22-model SSR selects."""
    html = REPLAYS_HTML.read_text(encoding="utf-8")
    for elem_id, i18n_key in (
        ("btn-jump-prev", "rep.jumpPrev"),
        ("btn-jump-next", "rep.jumpNext"),
        ("btn-export-replay", "rep.exportJson"),
    ):
        assert f'id="{elem_id}"' in html, f"Missing #{elem_id} in site/replays.html"
        assert f'data-i18n="{i18n_key}"' in html, (
            f"Missing {i18n_key} in site/replays.html"
        )
    assert '<optgroup label="Tool-Calling LLMs (10)">' in html
    assert '<optgroup label="Decision Models (12)">' in html
    assert "All 22 models" in html


def test_build_site_data_write_split_replays_is_non_mutating(tmp_path: Path) -> None:
    """write_split_replays must emit matching artifacts without mutating the input replays list."""
    mod = _load_build_module()
    full_data = json.loads(REPLAYS_DATA_PATH.read_text(encoding="utf-8"))
    replays_copy = copy.deepcopy(full_data["replays"])
    replays_before = copy.deepcopy(replays_copy)

    index_path, case_paths = mod.write_split_replays(
        tmp_path, replays_copy, version=full_data["version"]
    )

    assert replays_copy == replays_before, (
        "write_split_replays must not mutate input replays"
    )
    assert index_path.read_text(encoding="utf-8") == REPLAYS_INDEX_PATH.read_text(
        encoding="utf-8"
    )
    assert len(case_paths) == len(replays_copy)
    for cp in case_paths:
        assert cp.read_text(encoding="utf-8") == (REPLAYS_CASE_DIR / cp.name).read_text(
            encoding="utf-8"
        )


@pytest.mark.skipif(
    shutil.which("node") is None, reason="Node.js runtime not available"
)
def test_replays_js_lazy_loading_deeplinks_caching_and_race_safety() -> None:
    """Verify replays.js fetches index + active case, supports parallel item_id deep links, caches tabs, and ignores stale responses."""
    driver = r"""
const fs = require("fs");
const path = require("path");
const vm = require("vm");

const commonSource = fs.readFileSync(process.argv[1], "utf8");
const replaysSource = fs.readFileSync(process.argv[2], "utf8");
const dataDir = process.argv[3];

function makeEl(id, tag = "DIV") {
  let html = "";
  let text = "";
  const classes = new Set();
  const attrs = {};
  const listeners = {};
  const children = [];
  return {
    id,
    tagName: tag.toUpperCase(),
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
    classList: {
      add(...cs) { cs.forEach((c) => c && classes.add(c)); },
      remove(...cs) { cs.forEach((c) => classes.delete(c)); },
      contains(c) { return classes.has(c); },
      toggle(c, f) {
        const on = f === undefined ? !classes.has(c) : Boolean(f);
        if (on) classes.add(c); else classes.delete(c);
        return on;
      },
      toString() { return Array.from(classes).join(" "); },
    },
    get className() { return Array.from(classes).join(" "); },
    set className(v) {
      classes.clear();
      String(v || "").split(/\s+/).filter(Boolean).forEach((c) => classes.add(c));
    },
    get innerHTML() { return html; },
    set innerHTML(v) {
      html = String(v);
      children.length = 0;
      if (this.tagName === "SELECT") {
        const matches = Array.from(html.matchAll(/<option value="([^"]*)">/g));
        this.options = matches.map((m) => ({ value: m[1] }));
      }
    },
    get textContent() { return text; },
    set textContent(v) { text = String(v); },
    setAttribute(k, v) { attrs[k] = String(v); },
    getAttribute(k) { return Object.prototype.hasOwnProperty.call(attrs, k) ? attrs[k] : null; },
    removeAttribute(k) { delete attrs[k]; },
    appendChild(child) { children.push(child); return child; },
    append(...nodes) { nodes.forEach((n) => children.push(n)); },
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
    addEventListener(evt, fn) {
      listeners[evt] = listeners[evt] || [];
      listeners[evt].push(fn);
    },
    click() {
      (listeners.click || []).forEach((fn) => fn({ target: this, preventDefault() {} }));
    },
  };
}

async function runScenario({ search = "", hash = "", delayMap = {} }) {
  const fetchLog = [];
  const inFlightAtFetch = [];
  let activeFetches = 0;
  const elements = {
    "case-selector": makeEl("case-selector"),
    "case-briefing": makeEl("case-briefing"),
    "replay-kline-chart": makeEl("replay-kline-chart"),
    "replay-kline-tooltip": makeEl("replay-kline-tooltip"),
    "sel-left": makeEl("sel-left", "SELECT"),
    "sel-right": makeEl("sel-right", "SELECT"),
    "period-pills": makeEl("period-pills"),
    "dual-pane": makeEl("dual-pane"),
    "btn-prev": makeEl("btn-prev", "BUTTON"),
    "btn-next": makeEl("btn-next", "BUTTON"),
    "btn-play": makeEl("btn-play", "BUTTON"),
    "btn-share-moment": makeEl("btn-share-moment", "BUTTON"),
  };
  const docListeners = {};
  const locationObj = {
    search,
    hash,
    href: `https://spof-bench.uairi.org/replays.html${search}${hash}`,
    pathname: "/replays.html",
  };
  let lastUrl = locationObj.pathname + locationObj.search;

  const bodyEl = makeEl("body", "BODY");
  const sandbox = {
    window: {
      addEventListener() {},
      SPOF_I18N: { getLang: () => "en", t: (_k, fb) => fb },
    },
    document: {
      body: bodyEl,
      activeElement: bodyEl,
      createElement(tag) { return makeEl("", tag); },
      getElementById(id) { return elements[id] || null; },
      querySelector(sel) { return sel.startsWith("#") ? (elements[sel.slice(1)] || null) : null; },
      querySelectorAll() { return []; },
      addEventListener(evt, fn) {
        docListeners[evt] = docListeners[evt] || [];
        docListeners[evt].push(fn);
      },
    },
    location: locationObj,
    history: {
      replaceState(_s, _t, u) { lastUrl = u; },
      pushState(_s, _t, u) { lastUrl = u; },
    },
    URL,
    URLSearchParams,
    AbortController,
    setTimeout,
    clearTimeout,
    setInterval,
    clearInterval,
    console: { error() {}, log() {} },
    fetch(url) {
      fetchLog.push(url);
      activeFetches += 1;
      inFlightAtFetch.push({ url, concurrent: activeFetches });
      const delay = delayMap[url] || 0;
      const rel = url.replace(/^data\//, "");
      const diskPath = path.join(dataDir, rel);
      return new Promise((resolve) => {
        setTimeout(() => {
          activeFetches -= 1;
          if (!fs.existsSync(diskPath)) {
            resolve({ ok: false, status: 404, async json() { return {}; } });
            return;
          }
          const raw = fs.readFileSync(diskPath, "utf8");
          resolve({
            ok: true,
            status: 200,
            async json() { return JSON.parse(raw); },
          });
        }, delay);
      });
    },
  };
  sandbox.globalThis = sandbox;
  sandbox.window.location = locationObj;
  sandbox.window.history = sandbox.history;

  vm.runInNewContext(commonSource, sandbox);
  vm.runInNewContext(replaysSource, sandbox);

  for (const fn of docListeners["DOMContentLoaded"] || []) {
    fn();
  }
  await new Promise((r) => setTimeout(r, 40));

  return { elements, fetchLog, inFlightAtFetch, getLastUrl: () => lastUrl };
}

(async () => {
  // 1. Default load
  const s1 = await runScenario({});
  const defaultFetches = [...s1.fetchLog];
  const defaultHasCase0 = s1.elements["case-briefing"].innerHTML.includes("CORE_V07_004_D2_BASE");
  const defaultDualPane = s1.elements["dual-pane"].innerHTML;

  // Switch to tab 1, then back to tab 0
  s1.elements["case-selector"].querySelectorAll(".case-tab")[1].click();
  await new Promise((r) => setTimeout(r, 30));
  const afterTab1Fetches = [...s1.fetchLog];
  const tab1Rendered = s1.elements["case-briefing"].innerHTML.includes("CORE_V07_038_D3_BASE");

  s1.elements["case-selector"].querySelectorAll(".case-tab")[0].click();
  await new Promise((r) => setTimeout(r, 20));
  const afterReturnTab0Fetches = [...s1.fetchLog];
  const returnedToTab0 = s1.elements["case-briefing"].innerHTML.includes("CORE_V07_004_D2_BASE");

  // 2. Parallel item_id deep link
  const s2 = await runScenario({
    search: "?case=CORE_V07_038_D3_BASE&round=15&left=qwen4-max&right=glm-5.4",
    delayMap: {
      "data/replays_index.json": 15,
      "data/replays/CORE_V07_038_D3_BASE.json": 15,
    },
  });

  // 3. Slug deep link
  const s3 = await runScenario({ search: "?case=same-diagnosis-different-decisions" });

  // 4. Invalid / path traversal deep link
  const s4 = await runScenario({ search: "?case=../../etc/passwd" });

  // 5. Out-of-order rapid tab clicks
  const s5 = await runScenario({
    delayMap: {
      "data/replays/CORE_V07_038_D3_BASE.json": 45,
      "data/replays/CORE_V07_051_D3_BASE.json": 5,
    },
  });
  const tabs5 = s5.elements["case-selector"].querySelectorAll(".case-tab");
  tabs5[1].click(); // slow: CORE_V07_038_D3_BASE
  tabs5[2].click(); // fast: CORE_V07_051_D3_BASE
  await new Promise((r) => setTimeout(r, 80));
  const raceWinnerHtml = s5.elements["case-briefing"].innerHTML;

  process.stdout.write(JSON.stringify({
    defaultFetches,
    defaultHasCase0,
    defaultHasImpactMetric: defaultDualPane.includes("3. Impact"),
    defaultPortfolioHasNumericCash: defaultDualPane.includes("$1,579k") && defaultDualPane.includes("$1,500k"),
    defaultPortfolioHasNumericActive: defaultDualPane.includes("19 deals") && defaultDualPane.includes("24 deals"),
    defaultPortfolioHasNumericRep: defaultDualPane.includes("0.78") && defaultDualPane.includes("0.45"),
    defaultPortfolioHasDeltaTag: defaultDualPane.includes("pm-delta"),
    defaultNoNaNOrUndefined: !defaultDualPane.includes("NaN") && !defaultDualPane.includes("undefined"),
    afterTab1Fetches,
    tab1Rendered,
    afterReturnTab0Fetches,
    returnedToTab0,
    s2Fetches: s2.fetchLog,
    s2InFlight: s2.inFlightAtFetch,
    s2Left: s2.elements["sel-left"].value,
    s2Right: s2.elements["sel-right"].value,
    s2Url: s2.getLastUrl(),
    s3Fetches: s3.fetchLog,
    s3HasCase1: s3.elements["case-briefing"].innerHTML.includes("CORE_V07_038_D3_BASE"),
    s4Fetches: s4.fetchLog,
    s4HasCase0: s4.elements["case-briefing"].innerHTML.includes("CORE_V07_004_D2_BASE"),
    raceWinnerIsTab2: raceWinnerHtml.includes("CORE_V07_051_D3_BASE"),
    raceWinnerNotTab1: !raceWinnerHtml.includes("CORE_V07_038_D3_BASE"),
  }));
})();
"""
    proc = subprocess.run(
        ["node", "-e", driver, str(COMMON_JS), str(REPLAYS_JS), str(DATA_DIR)],
        check=True,
        capture_output=True,
        text=True,
    )
    out = json.loads(proc.stdout)

    # 1. Default load & tab cache
    assert out["defaultFetches"] == [
        "data/replays_index.json",
        "data/replays/CORE_V07_004_D2_BASE.json",
    ]
    assert out["defaultHasCase0"] is True
    assert out["defaultHasImpactMetric"] is True
    assert out["defaultPortfolioHasNumericCash"] is True
    assert out["defaultPortfolioHasNumericActive"] is True
    assert out["defaultPortfolioHasNumericRep"] is True
    assert out["defaultPortfolioHasDeltaTag"] is True
    assert out["defaultNoNaNOrUndefined"] is True
    assert out["afterTab1Fetches"] == [
        "data/replays_index.json",
        "data/replays/CORE_V07_004_D2_BASE.json",
        "data/replays/CORE_V07_038_D3_BASE.json",
    ]
    assert out["tab1Rendered"] is True
    assert out["afterReturnTab0Fetches"] == out["afterTab1Fetches"], (
        "Returning to cached tab must make 0 requests"
    )
    assert out["returnedToTab0"] is True

    # 2. Parallel item_id deep link
    assert out["s2Fetches"] == [
        "data/replays_index.json",
        "data/replays/CORE_V07_038_D3_BASE.json",
    ]
    assert max(item["concurrent"] for item in out["s2InFlight"]) == 2, (
        "item_id deep link must fetch index and case in parallel"
    )
    assert out["s2Left"] == "qwen4-max"
    assert out["s2Right"] == "glm-5.4"
    assert "case=CORE_V07_038_D3_BASE" in out["s2Url"]
    assert "round=15" in out["s2Url"]

    # 3. Slug deep link
    assert out["s3Fetches"] == [
        "data/replays_index.json",
        "data/replays/CORE_V07_038_D3_BASE.json",
    ]
    assert out["s3HasCase1"] is True

    # 4. Invalid / path traversal deep link
    assert out["s4Fetches"] == [
        "data/replays_index.json",
        "data/replays/CORE_V07_004_D2_BASE.json",
    ]
    assert out["s4HasCase0"] is True

    # 5. Rapid out-of-order tab clicks
    assert out["raceWinnerIsTab2"] is True
    assert out["raceWinnerNotTab1"] is True


I18N_JS = SITE_DIR / "assets" / "i18n.js"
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


def test_replays_parallel_default_prefetch_and_a11y_markup(tmp_path: Path) -> None:
    """Verify default load prefetches index + default case in parallel, slug skips prefetch, and K-Line/CoT a11y markup."""
    runtime = _find_js_runtime()
    if runtime is None:
        pytest.skip("Neither Node.js nor JavaScriptCore runtime is available")
    _kind, binary = runtime

    common_src = COMMON_JS.read_text(encoding="utf-8")
    i18n_src = I18N_JS.read_text(encoding="utf-8")
    replays_src = REPLAYS_JS.read_text(encoding="utf-8")
    index_json = REPLAYS_INDEX_PATH.read_text(encoding="utf-8")
    case0_json = (REPLAYS_CASE_DIR / "CORE_V07_004_D2_BASE.json").read_text(
        encoding="utf-8"
    )
    case1_json = (REPLAYS_CASE_DIR / "CORE_V07_038_D3_BASE.json").read_text(
        encoding="utf-8"
    )
    bundle_json = json.dumps(common_src + "\n" + i18n_src + "\n" + replays_src)

    driver = f"""
const __emit = typeof print === "function" ? print : console.log;
if (typeof globalThis.console === "undefined") {{
  globalThis.console = {{ log: __emit, error: __emit, warn: __emit }};
}}
if (typeof globalThis.clearTimeout === "undefined") globalThis.clearTimeout = () => {{}};
if (typeof globalThis.setTimeout === "undefined") {{
  globalThis.setTimeout = (fn) => {{ Promise.resolve().then(fn); return 0; }};
}}
if (typeof globalThis.clearInterval === "undefined") globalThis.clearInterval = () => {{}};
if (typeof globalThis.setInterval === "undefined") globalThis.setInterval = () => 0;
if (typeof globalThis.URLSearchParams === "undefined") {{
  globalThis.URLSearchParams = class URLSearchParams {{
    constructor(search = "") {{
      this._map = new Map();
      const s = String(search || "").replace(/^\\?/, "");
      if (s) {{
        for (const part of s.split("&")) {{
          if (!part) continue;
          const [k, v = ""] = part.split("=");
          this._map.set(decodeURIComponent(k), decodeURIComponent(v));
        }}
      }}
    }}
    has(k) {{ return this._map.has(k); }}
    get(k) {{ return this._map.has(k) ? this._map.get(k) : null; }}
    set(k, v) {{ this._map.set(String(k), String(v)); }}
    delete(k) {{ this._map.delete(String(k)); }}
    toString() {{
      return [...this._map.entries()]
        .map(([k, v]) => `${{encodeURIComponent(k)}}=${{encodeURIComponent(v)}}`)
        .join("&");
    }}
  }};
}}
if (typeof globalThis.URL === "undefined") {{
  globalThis.URL = class URL {{
    constructor(href) {{
      const str = String(href || "https://spof-bench.uairi.org/replays.html");
      const qIdx = str.indexOf("?");
      const hIdx = str.indexOf("#");
      this.href = str;
      this.search = qIdx >= 0 ? str.slice(qIdx, hIdx >= 0 && hIdx > qIdx ? hIdx : undefined) : "";
      this.hash = hIdx >= 0 ? str.slice(hIdx) : "";
      this.pathname = "/replays.html";
      this.searchParams = new URLSearchParams(this.search);
    }}
  }};
}}
if (typeof globalThis.CustomEvent === "undefined") {{
  globalThis.CustomEvent = class CustomEvent {{
    constructor(type, init) {{ this.type = type; this.detail = init && init.detail; }}
  }};
}}

const fixtures = {{
  "data/replays_index.json": {index_json},
  "data/replays/CORE_V07_004_D2_BASE.json": {case0_json},
  "data/replays/CORE_V07_038_D3_BASE.json": {case1_json},
}};

function makeEl(id, tag = "DIV", initialAttrs = {{}}) {{
  let html = "";
  let text = "";
  const classes = new Set();
  const attrs = {{ ...initialAttrs }};
  const listeners = {{}};
  const children = [];
  return {{
    id,
    tagName: tag.toUpperCase(),
    value: "",
    title: "",
    hidden: false,
    disabled: false,
    dataset: {{}},
    style: {{}},
    children,
    options: [],
    classList: {{
      add(...cs) {{ cs.forEach((c) => c && classes.add(c)); }},
      remove(...cs) {{ cs.forEach((c) => classes.delete(c)); }},
      contains(c) {{ return classes.has(c); }},
      toggle(c, f) {{
        const on = f === undefined ? !classes.has(c) : Boolean(f);
        if (on) classes.add(c); else classes.delete(c);
        return on;
      }},
    }},
    get innerHTML() {{ return html; }},
    set innerHTML(v) {{
      html = String(v);
      children.length = 0;
      if (this.tagName === "SELECT") {{
        this.options = Array.from(html.matchAll(/<option value="([^"]*)">/g)).map((m) => ({{ value: m[1] }}));
      }}
    }},
    get textContent() {{ return text; }},
    set textContent(v) {{ text = String(v); }},
    setAttribute(k, v) {{ attrs[k] = String(v); }},
    getAttribute(k) {{ return Object.prototype.hasOwnProperty.call(attrs, k) ? attrs[k] : null; }},
    removeAttribute(k) {{ delete attrs[k]; }},
    appendChild(child) {{ children.push(child); return child; }},
    append(...nodes) {{ nodes.forEach((n) => children.push(n)); }},
    querySelector() {{ return null; }},
    querySelectorAll() {{ return []; }},
    addEventListener(evt, fn) {{ (listeners[evt] = listeners[evt] || []).push(fn); }},
  }};
}}

async function runCase({{ search = "", defaultCaseAttr = "CORE_V07_004_D2_BASE", clearExcerpts = false }}) {{
  const fetchLog = [];
  const inFlight = [];
  let active = 0;
  const elements = {{
    "case-selector": makeEl("case-selector", "DIV", defaultCaseAttr ? {{ "data-default-case": defaultCaseAttr }} : {{}}),
    "case-briefing": makeEl("case-briefing"),
    "replay-kline-chart": makeEl("replay-kline-chart"),
    "replay-kline-tooltip": makeEl("replay-kline-tooltip"),
    "sel-left": makeEl("sel-left", "SELECT"),
    "sel-right": makeEl("sel-right", "SELECT"),
    "period-pills": makeEl("period-pills"),
    "dual-pane": makeEl("dual-pane"),
    "btn-prev": makeEl("btn-prev", "BUTTON"),
    "btn-next": makeEl("btn-next", "BUTTON"),
    "btn-play": makeEl("btn-play", "BUTTON"),
    "btn-share-moment": makeEl("btn-share-moment", "BUTTON"),
    "replays-live-status": makeEl("replays-live-status", "DIV", {{ role: "status", "aria-live": "polite" }}),
  }};
  const docListeners = {{}};
  const winListeners = {{}};
  const bodyEl = makeEl("body", "BODY");
  const loc = {{
    search,
    hash: "",
    href: "https://spof-bench.uairi.org/replays.html" + search,
    pathname: "/replays.html",
  }};
  globalThis.document = {{
    documentElement: {{ lang: "en" }},
    body: bodyEl,
    title: "",
    activeElement: bodyEl,
    createElement(tag) {{ return makeEl("", tag); }},
    getElementById(id) {{ return elements[id] || null; }},
    querySelector(sel) {{ return sel.startsWith("#") ? (elements[sel.slice(1)] || null) : null; }},
    querySelectorAll() {{ return []; }},
    addEventListener(evt, fn) {{ (docListeners[evt] = docListeners[evt] || []).push(fn); }},
  }};
  globalThis.location = loc;
  globalThis.history = {{ replaceState() {{}}, pushState() {{}} }};
  globalThis.window = {{
    document: globalThis.document,
    location: loc,
    history: globalThis.history,
    localStorage: {{ getItem() {{ return null; }}, setItem() {{}} }},
    addEventListener(evt, fn) {{ (winListeners[evt] = winListeners[evt] || []).push(fn); }},
    dispatchEvent(evt) {{ for (const fn of winListeners[evt.type] || []) fn(evt); }},
  }};
  globalThis.localStorage = globalThis.window.localStorage;
  globalThis.fetch = (url) => {{
    fetchLog.push(url);
    active += 1;
    inFlight.push({{ url, concurrent: active }});
    return new Promise((resolve) => {{
      Promise.resolve().then(() => Promise.resolve()).then(() => {{
        active -= 1;
        const payload = fixtures[url] ? JSON.parse(JSON.stringify(fixtures[url])) : null;
        if (payload && clearExcerpts && payload.models) {{
          for (const m of Object.values(payload.models)) {{
            for (const p of m.periods || []) {{
              p.notebook_excerpt = "";
              p.cot_excerpt = "";
            }}
          }}
        }}
        resolve({{
          ok: Boolean(payload),
          status: payload ? 200 : 404,
          async json() {{ return payload || {{}}; }},
        }});
      }});
    }});
  }};

  const runCode = new Function({bundle_json});
  runCode();
  for (const fn of docListeners.DOMContentLoaded || []) fn();
  for (let i = 0; i < 20; i += 1) await Promise.resolve();

  const enKlineHtml = elements["replay-kline-chart"].innerHTML;
  const enDualHtml = elements["dual-pane"].innerHTML;
  window.SPOF_I18N.setLang("zh");
  const zhKlineHtml = elements["replay-kline-chart"].innerHTML;
  const zhDualHtml = elements["dual-pane"].innerHTML;

  return {{
    fetchLog,
    maxConcurrent: Math.max(...inFlight.map((x) => x.concurrent), 0),
    enKlineHtml,
    zhKlineHtml,
    enDualHtml,
    zhDualHtml,
  }};
}}

(async () => {{
  const defRes = await runCase({{}});
  const slugRes = await runCase({{ search: "?case=same-diagnosis-different-decisions" }});
  const emptyCotRes = await runCase({{ clearExcerpts: true }});
  __emit(JSON.stringify({{ defRes, slugRes, emptyCotRes }}));
}})();
"""
    driver_path = tmp_path / "replays_driver.js"
    driver_path.write_text(driver, encoding="utf-8")
    proc = subprocess.run([binary, str(driver_path)], capture_output=True, text=True)
    assert proc.returncode == 0, f"Driver failed:\n{proc.stderr}\n{proc.stdout}"
    out = json.loads([line for line in proc.stdout.splitlines() if line.strip()][-1])

    # Default load fetches index + default case in parallel (maxConcurrent == 2)
    assert out["defRes"]["fetchLog"] == [
        "data/replays_index.json",
        "data/replays/CORE_V07_004_D2_BASE.json",
    ]
    assert out["defRes"]["maxConcurrent"] == 2

    # Slug deep link does NOT speculatively fetch default case
    assert out["slugRes"]["fetchLog"] == [
        "data/replays_index.json",
        "data/replays/CORE_V07_038_D3_BASE.json",
    ]

    # Localized K-Line SVG aria-label + keyboardable .kline-col-hit columns
    assert (
        'aria-label="Dual-model trajectory chart across periods"'
        in out["defRes"]["enKlineHtml"]
    )
    assert 'aria-label="双模型跨周期轨迹对比图"' in out["defRes"]["zhKlineHtml"]
    assert 'class="kline-col-hit"' in out["defRes"]["enKlineHtml"]
    assert 'tabindex="0" role="button" aria-label="' in out["defRes"]["enKlineHtml"]

    # .cot-box carries lang="en" ONLY when raw English excerpt is non-empty
    assert '<div class="cot-box" tabindex="0" lang="en"' in out["defRes"]["zhDualHtml"]
    assert (
        '<div class="cot-box" tabindex="0" lang="en"'
        not in out["emptyCotRes"]["zhDualHtml"]
    )
    assert '<div class="cot-box" tabindex="0"' in out["emptyCotRes"]["zhDualHtml"]
