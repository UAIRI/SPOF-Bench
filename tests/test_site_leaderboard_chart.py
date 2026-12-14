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


def test_index_html_has_pareto_legend_items_id() -> None:
    """Footer legend container in site/index.html must expose id='pareto-legend-items'."""
    html = INDEX_HTML.read_text(encoding="utf-8")
    assert re.search(
        r'<div[^>]*class="[^"]*legend-items[^"]*"[^>]*id="pareto-legend-items"', html
    ) or re.search(
        r'<div[^>]*id="pareto-legend-items"[^>]*class="[^"]*legend-items[^"]*"', html
    )


def _run_node(script: str, *args: str) -> dict:
    proc = subprocess.run(
        ["node", "-e", script, *args],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise AssertionError(
            f"Node driver failed (rc={proc.returncode}):\n{proc.stderr}\n{proc.stdout}"
        )
    return json.loads(proc.stdout)


@pytest.mark.skipif(
    shutil.which("node") is None, reason="Node.js runtime not available"
)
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


@pytest.mark.skipif(
    shutil.which("node") is None, reason="Node.js runtime not available"
)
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

  // 1. Default All Protocols + trapsel: 12 legend items, 0 overlaps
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
    assert res["overlapFailures"] == [], (
        f"Label overlap failures: {res['overlapFailures']}"
    )

    # dm + probe empty state in EN
    assert "pareto-empty-overlay" in res["dmProbeEnHtml"]
    assert "Primary-doc % does not apply to Decision Models" in res["dmProbeEnHtml"]
    assert "0%" in res["dmProbeEnHtml"] and "100%" in res["dmProbeEnHtml"]
    assert res["dmProbeEnLegendItems"] == 0
    assert (
        "No models plotted for Decision Models on Primary-doc %"
        in res["dmProbeEnLegend"]
    )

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

    for (const b of data.offline_baselines) {
      if (b.key === "do_nothing" || b.key === "overcautious_all_red") {
        const y = scale.mapY(scale.getBaselineDeltaV(b));
        if (!Number.isFinite(y) || y <= -2.0 || y >= 2.0) {
          failures.push(`${proto}/${split}/baseline:${b.key}: Y out of bounds (${y})`);
        }
      }
    }

    snapshots[`${proto}/${split}`] = mapped;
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

    # On d2, Clef 2 (+$548.88k) and Gemini 4 Neon (+$533.99k) must remain strictly distinct (unflattened)
    d2 = res["snapshots"]["all/d2"]
    assert d2["clef-2-dm"]["y"] > d2["gemini-4-neon"]["y"]
    assert d2["gemini-4-neon"]["x"] < 3.0

    # On cold split, Qwen-Max (-$421.13k) stays strictly above the -2.0 floor
    cold = res["snapshots"]["all/cold"]
    assert -2.0 < cold["qwen-max"]["y"] < 0

    # Synthetic extreme models above +60pp / +$512.79k remain strictly ordered and unclipped
    assert res["synOut"]["m2"]["x"] > res["synOut"]["m1"]["x"]
    assert res["synOut"]["m2"]["x"] < 3.0
    assert res["synOut"]["m2"]["y"] > res["synOut"]["m1"]["y"]
    assert res["synOut"]["m2"]["y"] < 2.0
    assert res["synOut"]["m2"]["z"] <= 2.9 + 1e-9

    # Empty fallback is finite and anchored at y=0
    assert res["emptyOut"]["y"] == 0
    assert all(isinstance(v, (int, float)) for v in res["emptyOut"].values())


@pytest.mark.skipif(
    shutil.which("node") is None, reason="Node.js runtime not available"
)
def test_drawer_replay_links_pass_left_param_and_match_replay_data() -> None:
    """Every Tool-Calling LLM row drawer must link to replays.html?left=<key> with valid replay keys."""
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

let rowListeners = {};
const tbodyEl = {
  _html: "",
  get innerHTML() { return this._html; },
  set innerHTML(val) {
    this._html = String(val);
    rowListeners = {};
  },
  querySelectorAll(sel) {
    if (sel === "tr[data-model-row]") {
      const matches = [...this._html.matchAll(/data-model-row="([^"]+)"/g)];
      return matches.map((m) => {
        const key = m[1];
        return {
          getAttribute(a) { return a === "data-model-row" ? key : null; },
          addEventListener(evt, fn) { rowListeners[key] = fn; },
        };
      });
    }
    return [];
  },
};

const theadEl = { innerHTML: "", querySelectorAll() { return []; }, querySelector() { return null; } };
const paretoHost = { innerHTML: "", querySelector() { return null; }, querySelectorAll() { return []; } };
const legendHost = { innerHTML: "" };
const tooltipEl = { classList: makeClassList(["chart-tooltip"]), style: {}, innerHTML: "" };
const refStripEl = { innerHTML: "" };

const byId = {
  "pareto-chart-container": paretoHost,
  "pareto-legend-items": legendHost,
  "pareto-tooltip": tooltipEl,
  "lb-thead": theadEl,
  "lb-tbody": tbodyEl,
  "lb-ref-strip": refStripEl,
};

const docListeners = {};
const doc = {
  documentElement: { lang: "en" },
  body: { getAttribute() { return null; } },
  title: "",
  activeElement: null,
  addEventListener(evt, fn) { (docListeners[evt] = docListeners[evt] || []).push(fn); },
  getElementById(id) { return byId[id] || null; },
  querySelector(sel) { return sel.startsWith("#") ? byId[sel.slice(1)] || null : null; },
  querySelectorAll() { return []; },
};

const win = {
  document: doc,
  location: { href: "http://localhost/", search: "" },
  history: { replaceState() {} },
  localStorage: { getItem() { return null; }, setItem() {} },
  addEventListener() {},
  dispatchEvent() {},
};

const ctx = {
  console, Math, Number, Array, Object, String, Boolean, Set, Promise,
  URL, URLSearchParams, encodeURIComponent, setTimeout, clearTimeout,
  document: doc, window: win, localStorage: win.localStorage,
  fetch: async () => ({ ok: true, status: 200, json: async () => rawData }),
};

vm.createContext(ctx);
vm.runInContext(commonSrc, ctx);
vm.runInContext(i18nSrc, ctx);
vm.runInContext(lbSrc, ctx);

(async () => {
  for (const fn of docListeners.DOMContentLoaded || []) fn();
  await new Promise((r) => setTimeout(r, 20));

  const links = {};
  for (const m of rawData.v07_models) {
    if (!rowListeners[m.key]) throw new Error(`Missing row listener for ${m.key}`);
    rowListeners[m.key]();
    const hrefMatch = tbodyEl.innerHTML.match(/<a class="btn btn-sm btn-primary" href="([^"]+)">/);
    links[m.key] = {
      is_decision_model: Boolean(m.is_decision_model),
      href: hrefMatch ? hrefMatch[1] : null,
    };
  }
  console.log(JSON.stringify(links));
})();
"""
    links = _run_node(
        driver,
        str(COMMON_JS),
        str(I18N_JS),
        str(LEADERBOARD_JS),
        str(BENCHMARK_DATA_JSON),
    )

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

    for key, info in links.items():
        if info["is_decision_model"]:
            assert info["href"] == "submit.html#decision-model", (
                f"{key}: unexpected DM href {info['href']}"
            )
        else:
            expected_href = f"replays.html?left={key}"
            assert info["href"] == expected_href, (
                f"{key}: expected {expected_href}, got {info['href']}"
            )
            for cid, model_keys in zip(case_ids, per_case_model_keys, strict=True):
                assert key in model_keys, f"{key} missing from split replay case {cid}"
            for idx, model_keys in enumerate(monolithic_model_keys):
                assert key in model_keys, (
                    f"{key} missing from replays_data.json case[{idx}]"
                )
