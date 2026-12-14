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
BENCHMARK_DATA_JSON = SITE_DIR / "data" / "benchmark_data.json"


def test_index_html_has_pareto_legend_items_id() -> None:
    """Footer legend container in site/index.html must expose id='pareto-legend-items'."""
    html = INDEX_HTML.read_text(encoding="utf-8")
    assert re.search(r'<div[^>]*class="[^"]*legend-items[^"]*"[^>]*id="pareto-legend-items"', html) or re.search(
        r'<div[^>]*id="pareto-legend-items"[^>]*class="[^"]*legend-items[^"]*"', html
    )


def _run_node(script: str, *args: str) -> dict:
    proc = subprocess.run(
        ["node", "-e", script, *args],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise AssertionError(f"Node driver failed (rc={proc.returncode}):\n{proc.stderr}\n{proc.stdout}")
    return json.loads(proc.stdout)


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js runtime not available")
def test_nice_bounds_empty_and_non_finite_inputs() -> None:
    """niceBounds([]) must return finite bounds and non-empty finite ticks across clamp configs."""
    driver = r"""
const fs = require("fs");
const vm = require("vm");

const commonSrc = fs.readFileSync(process.argv[1], "utf8");
const lbSrc = fs.readFileSync(process.argv[2], "utf8");

const doc = {
  addEventListener() {},
  getElementById() { return null; },
  querySelectorAll() { return []; },
};
const ctx = {
  console,
  Math,
  Number,
  Array,
  Object,
  String,
  Boolean,
  Set,
  setTimeout,
  clearTimeout,
  document: doc,
  window: { addEventListener() {} },
};
ctx.window.document = doc;
vm.createContext(ctx);
vm.runInContext(commonSrc, ctx);
vm.runInContext(lbSrc, ctx);

const { niceBounds } = ctx.window.SPOF_LEADERBOARD_UTILS;
const results = {
  probeEmpty: niceBounds([], 0.12, 40, 0, 100),
  unclampedEmpty: niceBounds([], 0.18, 200),
  minClampedEmpty: niceBounds([], 0.1, 50, 0, undefined),
  maxClampedEmpty: niceBounds([], 0.1, 50, undefined, 100),
  nanOnly: niceBounds([NaN, Infinity, -Infinity, null], 0.12, 40, 0, 100),
};
console.log(JSON.stringify(results));
"""
    res = _run_node(driver, str(COMMON_JS), str(LEADERBOARD_JS))

    for name, bounds in res.items():
        assert isinstance(bounds["min"], (int, float)), f"{name}: min is not numeric"
        assert isinstance(bounds["max"], (int, float)), f"{name}: max is not numeric"
        assert bounds["max"] > bounds["min"], f"{name}: max must exceed min"
        ticks = bounds["ticks"]
        assert isinstance(ticks, list) and len(ticks) >= 2, f"{name}: ticks must be non-empty"
        assert all(isinstance(v, (int, float)) for v in ticks), f"{name}: all ticks must be finite"

    assert res["probeEmpty"]["min"] == 0
    assert res["probeEmpty"]["max"] == 100
    assert res["probeEmpty"]["ticks"] == [0, 20, 40, 60, 80, 100]
    assert res["nanOnly"]["ticks"] == [0, 20, 40, 60, 80, 100]


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js runtime not available")
def test_pareto_empty_state_legend_sync_lang_and_label_non_overlap() -> None:
    """Verify dm+probe empty state, action buttons, legend sync, EN/ZH updates, and non-overlapping labels."""
    driver = r"""
const fs = require("fs");
const vm = require("vm");

const commonSrc = fs.readFileSync(process.argv[1], "utf8");
const i18nSrc = fs.readFileSync(process.argv[2], "utf8");
const lbSrc = fs.readFileSync(process.argv[3], "utf8");
const rawData = JSON.parse(fs.readFileSync(process.argv[4], "utf8"));

function makeClassList(initial = []) {
  const set = new Set(initial);
  return {
    add(c) { set.add(c); },
    remove(c) { set.delete(c); },
    contains(c) { return set.has(c); },
    toggle(c, force) {
      if (force === undefined) {
        if (set.has(c)) { set.delete(c); return false; }
        set.add(c); return true;
      }
      if (force) set.add(c); else set.delete(c);
      return Boolean(force);
    },
  };
}

function makeButton(attrName, attrVal, active = false) {
  const listeners = {};
  const attrs = { [attrName]: attrVal, "aria-pressed": active ? "true" : "false" };
  return {
    classList: makeClassList(active ? ["tab-btn", "active"] : ["tab-btn"]),
    getAttribute(k) { return Object.prototype.hasOwnProperty.call(attrs, k) ? attrs[k] : null; },
    setAttribute(k, v) { attrs[k] = String(v); },
    addEventListener(evt, fn) { (listeners[evt] = listeners[evt] || []).push(fn); },
    click() { for (const fn of listeners.click || []) fn(); },
  };
}

function makeTabGroup(id, attrName, values, initialVal) {
  const btns = values.map((v) => makeButton(attrName, v, v === initialVal));
  return {
    id,
    buttons: btns,
    querySelectorAll() { return btns; },
    activeValue() {
      const b = btns.find((x) => x.classList.contains("active"));
      return b ? b.getAttribute(attrName) : null;
    },
    clickValue(val) {
      const b = btns.find((x) => x.getAttribute(attrName) === val);
      if (!b) throw new Error(`Button ${val} not found in ${id}`);
      b.click();
    },
  };
}

function makeHost() {
  let html = "";
  let actionButtons = {};
  return {
    get innerHTML() { return html; },
    set innerHTML(val) {
      html = String(val);
      actionButtons = {};
      const re = /data-empty-action="([^"]+)"/g;
      let m;
      while ((m = re.exec(html)) !== null) {
        const action = m[1];
        const listeners = {};
        actionButtons[action] = {
          addEventListener(evt, fn) { (listeners[evt] = listeners[evt] || []).push(fn); },
          click() { for (const fn of listeners.click || []) fn(); },
        };
      }
    },
    querySelector(sel) {
      const match = sel.match(/\[data-empty-action="([^"]+)"\]/);
      if (match) return actionButtons[match[1]] || null;
      return null;
    },
    querySelectorAll() { return []; },
  };
}

async function runSuite(dataOverride) {
  const xaxisGroup = makeTabGroup("xaxis-tabs", "data-xaxis", ["trapsel", "actrec", "probe", "d3"], "trapsel");
  const splitGroup = makeTabGroup("split-tabs", "data-split", ["all", "d2", "d3", "cold"], "all");
  const protocolGroup = makeTabGroup("protocol-tabs", "data-protocol", ["all", "llm", "dm"], "all");

  const paretoHost = makeHost();
  const legendHost = makeHost();
  const tooltipEl = { classList: makeClassList(["chart-tooltip"]), style: {}, innerHTML: "" };
  const theadEl = { innerHTML: "", querySelectorAll() { return []; }, querySelector() { return null; } };
  const tbodyEl = { innerHTML: "", querySelectorAll() { return []; } };
  const refStripEl = { innerHTML: "" };

  const byId = {
    "pareto-chart-container": paretoHost,
    "pareto-legend-items": legendHost,
    "pareto-tooltip": tooltipEl,
    "lb-thead": theadEl,
    "lb-tbody": tbodyEl,
    "lb-ref-strip": refStripEl,
    "xaxis-tabs": xaxisGroup,
    "split-tabs": splitGroup,
    "protocol-tabs": protocolGroup,
  };

  const docListeners = {};
  const winListeners = {};
  const doc = {
    documentElement: { lang: "en" },
    body: { getAttribute() { return null; } },
    title: "",
    activeElement: null,
    addEventListener(evt, fn) { (docListeners[evt] = docListeners[evt] || []).push(fn); },
    getElementById(id) { return byId[id] || null; },
    querySelector(sel) {
      if (sel.startsWith("#")) return byId[sel.slice(1)] || null;
      return null;
    },
    querySelectorAll() { return []; },
  };

  const win = {
    document: doc,
    location: { href: "http://localhost/", search: "" },
    history: { replaceState() {} },
    localStorage: { getItem() { return null; }, setItem() {} },
    addEventListener(evt, fn) { (winListeners[evt] = winListeners[evt] || []).push(fn); },
    dispatchEvent(evt) {
      for (const fn of winListeners[evt.type] || []) fn(evt);
    },
  };

  const ctx = {
    console,
    Math,
    Number,
    Array,
    Object,
    String,
    Boolean,
    Set,
    Promise,
    CustomEvent: function CustomEvent(type, init) { this.type = type; this.detail = init && init.detail; },
    URL,
    URLSearchParams,
    setTimeout,
    clearTimeout,
    document: doc,
    window: win,
    localStorage: win.localStorage,
    fetch: async () => ({ ok: true, status: 200, json: async () => dataOverride }),
  };

  vm.createContext(ctx);
  vm.runInContext(commonSrc, ctx);
  vm.runInContext(i18nSrc, ctx);
  vm.runInContext(lbSrc, ctx);

  for (const fn of docListeners.DOMContentLoaded || []) fn();
  await new Promise((r) => setTimeout(r, 20));

  return {
    ctx,
    xaxisGroup,
    splitGroup,
    protocolGroup,
    paretoHost,
    legendHost,
  };
}

function parseLabels(svgHtml, estimateLabelWidth) {
  const titles = [...svgHtml.matchAll(/<text class="pareto-label-title" data-key="([^"]+)" x="([^"]+)" y="([^"]+)" text-anchor="([^"]+)"[^>]*>([^<]*)<\/text>/g)];
  const subs = [...svgHtml.matchAll(/<text class="pareto-label-sub" data-key="([^"]+)" x="([^"]+)" y="([^"]+)" text-anchor="([^"]+)"[^>]*>([^<]*)<\/text>/g)];
  const subByKey = Object.fromEntries(subs.map((m) => [m[1], m[5]]));
  return titles.map((m) => {
    const key = m[1];
    const x = parseFloat(m[2]);
    const y = parseFloat(m[3]);
    const anchor = m[4];
    const title = m[5];
    const sub = subByKey[key] || "";
    const w = estimateLabelWidth(title, sub);
    const xMin = anchor === "start" ? x : x - w;
    const xMax = anchor === "start" ? x + w : x;
    return { key, x, y, anchor, title, sub, xMin, xMax };
  });
}

function findOverlaps(labels) {
  const overlaps = [];
  for (let i = 0; i < labels.length; i++) {
    for (let j = i + 1; j < labels.length; j++) {
      const a = labels[i];
      const b = labels[j];
      const xOverlap = a.xMin < b.xMax && a.xMax > b.xMin;
      const yOverlap = Math.abs(a.y - b.y) < 28;
      if (xOverlap && yOverlap) {
        overlaps.push([a.key, b.key, a.y, b.y]);
      }
    }
  }
  return overlaps;
}

(async () => {
  const env = await runSuite(rawData);
  const { estimateLabelWidth } = env.ctx.window.SPOF_LEADERBOARD_UTILS;

  // 1. Default All Protocols + trapsel: 11 legend items, 0 overlaps
  const defaultLegendCount = (env.legendHost.innerHTML.match(/class="legend-item"/g) || []).length;
  const defaultDiamondCount = (env.legendHost.innerHTML.match(/model-dot-diamond/g) || []).length;

  // 2. Check all protocol x axis x split combinations for label overlaps & bounds
  const overlapFailures = [];
  const boundFailures = [];
  for (const proto of ["all", "llm", "dm"]) {
    env.protocolGroup.clickValue(proto);
    for (const split of ["all", "d2", "d3", "cold"]) {
      env.splitGroup.clickValue(split);
      for (const axis of ["trapsel", "actrec", "probe", "d3"]) {
        env.xaxisGroup.clickValue(axis);
        const html = env.paretoHost.innerHTML;
        if (html.includes("Infinity") || html.includes("NaN")) {
          boundFailures.push(`${proto}/${split}/${axis}: contains Infinity or NaN`);
        }
        const labels = parseLabels(html, estimateLabelWidth);
        for (const lbl of labels) {
          if (lbl.y < 38 || lbl.y > 328) {
            boundFailures.push(`${proto}/${split}/${axis}/${lbl.key}: y=${lbl.y} out of [38, 328]`);
          }
        }
        const ov = findOverlaps(labels);
        if (ov.length > 0) {
          overlapFailures.push({ combo: `${proto}/${split}/${axis}`, ov });
        }
      }
    }
  }

  // 3. Test dm + probe empty state in EN & ZH
  env.splitGroup.clickValue("all");
  env.protocolGroup.clickValue("dm");
  env.xaxisGroup.clickValue("probe");
  const dmProbeEnHtml = env.paretoHost.innerHTML;
  const dmProbeEnLegend = env.legendHost.innerHTML;
  const dmProbeEnLegendItems = (dmProbeEnLegend.match(/class="legend-item"/g) || []).length;

  // Switch to ZH
  env.ctx.window.SPOF_I18N.setLang("zh");
  const dmProbeZhHtml = env.paretoHost.innerHTML;
  const dmProbeZhLegend = env.legendHost.innerHTML;

  // Switch back to EN and click "Switch to Backup selectivity"
  env.ctx.window.SPOF_I18N.setLang("en");
  env.paretoHost.querySelector('[data-empty-action="trapsel"]').click();
  const afterTrapselAxis = env.xaxisGroup.activeValue();
  const afterTrapselProto = env.protocolGroup.activeValue();
  const afterTrapselLegendItems = (env.legendHost.innerHTML.match(/class="legend-item"/g) || []).length;
  const afterTrapselDiamonds = (env.legendHost.innerHTML.match(/model-dot-diamond/g) || []).length;
  const afterTrapselHasEmpty = env.paretoHost.innerHTML.includes("pareto-empty-overlay");

  // Go back to dm + probe and click "Show All Protocols"
  env.xaxisGroup.clickValue("probe");
  env.paretoHost.querySelector('[data-empty-action="all"]').click();
  const afterAllAxis = env.xaxisGroup.activeValue();
  const afterAllProto = env.protocolGroup.activeValue();
  const afterAllLegendItems = (env.legendHost.innerHTML.match(/class="legend-item"/g) || []).length;
  const afterAllDiamonds = (env.legendHost.innerHTML.match(/model-dot-diamond/g) || []).length;
  const afterAllHasEmpty = env.paretoHost.innerHTML.includes("pareto-empty-overlay");

  // 4. Test generic empty state when All Protocols has 0 probe models
  const noProbeData = JSON.parse(JSON.stringify(rawData));
  for (const m of noProbeData.v07_models) {
    m.underlying_probe_pct = null;
    if (m.splits) {
      for (const s of Object.values(m.splits)) s.underlying_probe_pct = null;
    }
  }
  const envNoProbe = await runSuite(noProbeData);
  envNoProbe.xaxisGroup.clickValue("probe");
  const allNoProbeHtml = envNoProbe.paretoHost.innerHTML;
  const allNoProbeLegendItems = (envNoProbe.legendHost.innerHTML.match(/class="legend-item"/g) || []).length;

  console.log(JSON.stringify({
    defaultLegendCount,
    defaultDiamondCount,
    overlapFailures,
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
  }));
})();
"""
    res = _run_node(
        driver,
        str(COMMON_JS),
        str(I18N_JS),
        str(LEADERBOARD_JS),
        str(BENCHMARK_DATA_JSON),
    )

    # Default legend synced with all 12 models (5 diamond Decision Models)
    assert res["defaultLegendCount"] == 12
    assert res["defaultDiamondCount"] == 5

    # Zero Infinity/NaN and zero label overlaps across all 48 filter combinations
    assert res["boundFailures"] == [], f"Chart bound failures: {res['boundFailures']}"
    assert res["overlapFailures"] == [], f"Label overlap failures: {res['overlapFailures']}"

    # dm + probe empty state in EN
    assert "pareto-empty-overlay" in res["dmProbeEnHtml"]
    assert "Primary-doc % does not apply to Decision Models" in res["dmProbeEnHtml"]
    assert "0%" in res["dmProbeEnHtml"] and "100%" in res["dmProbeEnHtml"]
    assert res["dmProbeEnLegendItems"] == 0
    assert "No models plotted for Decision Models on Primary-doc %" in res["dmProbeEnLegend"]

    # spof:langchange updates empty state and legend to ZH
    assert "一手文档占比不适用于决策型模型" in res["dmProbeZhHtml"]
    assert "决策型模型在一手文档占比维度无可绘制模型" in res["dmProbeZhLegend"]

    # Clicking "Switch to Backup selectivity" activates trapsel and syncs 5 diamond legend items
    assert res["afterTrapselAxis"] == "trapsel"
    assert res["afterTrapselProto"] == "dm"
    assert res["afterTrapselHasEmpty"] is False
    assert res["afterTrapselLegendItems"] == 5
    assert res["afterTrapselDiamonds"] == 5

    # Clicking "Show All Protocols" activates all and syncs 7 LLM circle legend items on probe
    assert res["afterAllAxis"] == "probe"
    assert res["afterAllProto"] == "all"
    assert res["afterAllHasEmpty"] is False
    assert res["afterAllLegendItems"] == 7
    assert res["afterAllDiamonds"] == 0

    # Generic empty state on All Protocols when all models lack probe metrics
    assert res["allNoProbeHasEmpty"] is True
    assert res["allNoProbeHasTrapselBtn"] is True
    assert res["allNoProbeHasAllBtn"] is False
    assert res["allNoProbeLegendItems"] == 0
