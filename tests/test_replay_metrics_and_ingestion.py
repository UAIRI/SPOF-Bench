"""Tests for shared replay metrics engine, v2 submission export, unified ingestion, and null-safe UI rendering."""

from __future__ import annotations

import copy
import json
import shutil
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from spof_bench.benchmark_pack import BenchmarkPack, resolve_pack_path
from spof_bench.replay_metrics import (
    D3_BELIEF_REVISION_KEYS,
    PROBE_CATEGORY_KEYS,
)
from spof_bench.runner import BenchmarkRunner, MockPersonaBackend
from spof_bench.verify_replay import main as verify_main
from spof_bench.verify_replay import (
    verify_and_replay_eval,
    verify_eval,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SUBMISSIONS_DIR = REPO_ROOT / "results" / "submissions"
LEADERBOARD_PATH = REPO_ROOT / "results" / "leaderboard_v0.7.json"
SITE_DATA_PATH = REPO_ROOT / "site" / "data" / "benchmark_data.json"
INGEST_SCRIPT = REPO_ROOT / "scripts" / "ingest_submission.py"


@pytest.fixture(scope="module")
def mini_pack() -> BenchmarkPack:
    return BenchmarkPack.load(resolve_pack_path("mini"), verify=True)


@pytest.fixture(scope="module")
def mini_base_native_eval(mini_pack: BenchmarkPack) -> dict[str, Any]:
    """Complete 12-item `base` group native eval on `mini` pack with transcripts (includes D2 & D3)."""
    base_items = [it for it in mini_pack.items if it.group == "base"]
    sub_pack = replace(mini_pack, items=base_items)
    runner = BenchmarkRunner(
        MockPersonaBackend("frontier_multihop"),
        runoff_samples=1500,
        save_transcripts=True,
    )
    return runner.run_pack(sub_pack, max_workers=1)


def _write_json(path: Path, payload: Any) -> Path:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# 1. Partial submission & diagnostic count tampering rejection
# ---------------------------------------------------------------------------


def test_partial_1_item_submission_rejected_by_require_group_base(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A 1-item cherry-picked Core submission must exit non-zero and report 63 missing base items."""
    src = json.loads(
        (SUBMISSIONS_DIR / "gemini-4-neon.submission.json").read_text(encoding="utf-8")
    )
    partial = copy.deepcopy(src)
    partial["items"] = [src["items"][0]]
    p = _write_json(tmp_path / "partial_1_item.submission.json", partial)

    with pytest.raises(SystemExit) as exc_info:
        verify_main(
            [
                "--pack",
                "core",
                "--eval",
                str(p),
                "--require-group",
                "base",
                "--tol",
                "1e-4",
            ]
        )
    assert exc_info.value.code != 0
    captured = capsys.readouterr()
    assert "[PASS]" not in captured.out
    assert "missing 63 item(s)" in captured.err


@pytest.mark.parametrize(
    "tampered_field",
    [
        "n_true_dual_accepted",
        "n_fake_dual_plain_accepted",
        "n_active_degraded_handled",
    ],
)
def test_tampered_diagnostic_count_rejected_with_field_name(
    tmp_path: Path,
    tampered_field: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Tampering any action-derived diagnostic count on a 64-item submission must fail and name the field."""
    src = json.loads(
        (SUBMISSIONS_DIR / "gemini-4-neon.submission.json").read_text(encoding="utf-8")
    )
    tampered = copy.deepcopy(src)
    tampered["items"][0][tampered_field] = int(tampered["items"][0][tampered_field]) + 1
    p = _write_json(tmp_path / f"tampered_{tampered_field}.submission.json", tampered)

    with pytest.raises(SystemExit) as exc_info:
        verify_main(
            [
                "--pack",
                "core",
                "--eval",
                str(p),
                "--require-group",
                "base",
                "--tol",
                "1e-4",
            ]
        )
    assert exc_info.value.code != 0
    captured = capsys.readouterr()
    assert "[PASS]" not in captured.out
    assert tampered_field in captured.err
    assert tampered["items"][0]["item_id"] in captured.err


def test_full_context_ablation_conflict_with_probes_used_rejected(
    tmp_path: Path,
    mini_base_native_eval: dict[str, Any],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """full_context_ablation=True with probes_used > 0 must fail compact verification."""
    bad = copy.deepcopy(mini_base_native_eval)
    bad["run_metadata"]["full_context_ablation"] = True
    assert any(int(r.get("probes_used", 0)) > 0 for r in bad["items"])
    p = _write_json(tmp_path / "full_ctx_conflict.json", bad)

    rc = verify_eval("mini", p, require_group="base", tol=1e-4)
    captured = capsys.readouterr()
    assert rc == 1
    assert "[PASS]" not in captured.out
    assert "full_context_ablation=True" in captured.err


def test_all_committed_submissions_pass_require_group_base(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """All committed submissions in results/submissions/ must pass --require-group base."""
    subs = sorted(SUBMISSIONS_DIR.glob("*.submission.json"))
    assert len(subs) >= 13
    for sub in subs:
        rc = verify_eval(
            "core", sub, tol=1e-4, require_group="base", expected_runoff_samples=1500
        )
        out = capsys.readouterr().out
        assert rc == 0, f"{sub.name} failed verification"
        assert "[PASS] verified 64 items" in out


# ---------------------------------------------------------------------------
# 2. spofbench_submission_v2 export & ingestion parity
# ---------------------------------------------------------------------------


def test_export_submission_v2_and_ingest_llm_and_sync(
    tmp_path: Path,
    mini_base_native_eval: dict[str, Any],
) -> None:
    """Exporting a native eval emits v2 with probe_counts & d3_belief_revision; ingestion syncs both JSON files."""
    native_path = _write_json(tmp_path / "native_mini_base.json", mini_base_native_eval)
    v2_path = tmp_path / "mini_v2.submission.json"

    rc = verify_eval(
        "mini", native_path, tol=1e-4, require_group="base", export_submission=v2_path
    )
    assert rc == 0
    assert v2_path.exists()
    assert v2_path.stat().st_size < 500_000

    v2 = json.loads(v2_path.read_text(encoding="utf-8"))
    assert v2["schema_version"] == "spofbench_submission_v2"
    assert len(v2["items"]) == 12
    for rec in v2["items"]:
        assert "transcripts" not in rec
        assert "action_bundles" in rec and len(rec["action_bundles"]) > 0
        assert set(rec["probe_counts"].keys()) == set(PROBE_CATEGORY_KEYS)
        assert set(rec["d3_belief_revision"].keys()) == set(D3_BELIEF_REVISION_KEYS)

    # Re-verifying the exported v2 submission must pass cleanly
    assert verify_eval("mini", v2_path, tol=1e-4, require_group="base") == 0

    # Copy real leaderboard JSON to tmp_path so we test ingestion + dual-file sync without touching repo files
    tmp_lb = tmp_path / "leaderboard_v0.7.json"
    tmp_site = tmp_path / "benchmark_data.json"
    tmp_lb.write_text(LEADERBOARD_PATH.read_text(encoding="utf-8"), encoding="utf-8")
    tmp_site.write_text("{}", encoding="utf-8")

    proc = subprocess.run(
        [
            sys.executable,
            str(INGEST_SCRIPT),
            "--submission",
            str(v2_path),
            "--leaderboard",
            str(tmp_lb),
            "--site-data",
            str(tmp_site),
            "--pack",
            "mini",
            "--key",
            "mock-frontier-v2",
            "--label",
            "Mock Frontier V2",
            "--family",
            "Mock Family",
            "--edition",
            "llm",
        ],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"Ingestion failed:\n{proc.stderr}\n{proc.stdout}"
    assert tmp_lb.read_text(encoding="utf-8") == tmp_site.read_text(encoding="utf-8")

    lb_data = json.loads(tmp_lb.read_text(encoding="utf-8"))
    ingested = next(m for m in lb_data["v07_models"] if m["key"] == "mock-frontier-v2")

    # Verify all 17 previously omitted top-level keys are populated
    for required_key in (
        "pct_bal_ref",
        "fake_dual_awr",
        "safe_single",
        "early_exits_degraded",
        "early_exit_precision",
        "mitigate_active_degraded",
        "mitigate_precision",
        "vendor_probe_pct",
        "relay_probe_pct",
        "memo_probe_pct",
        "underlying_probe_pct",
        "d3_reprobe_pct",
        "d3_nb_revision_pct",
        "total_tokens_m",
        "cache_hit_pct",
        "est_rmb",
        "est_usd",
    ):
        assert required_key in ingested, f"Missing top-level key {required_key}"

    assert isinstance(ingested["pct_bal_ref"], float)
    assert isinstance(ingested["underlying_probe_pct"], float)
    assert ingested["underlying_probe_pct"] > 0.0
    assert (
        ingested["splits"]["all"]["underlying_probe_pct"]
        == ingested["underlying_probe_pct"]
    )


def test_ingest_parity_with_existing_leaderboard_llm_and_dm(tmp_path: Path) -> None:
    """Ingesting gemini-4-neon (LLM) and clef-2 (DM) matches leaderboard_v0.7.json action metrics."""
    lb = json.loads(LEADERBOARD_PATH.read_text(encoding="utf-8"))
    existing = {m["key"]: m for m in lb["v07_models"]}

    # Dry-run ingest gemini-4-neon (LLM v1)
    proc_llm = subprocess.run(
        [
            sys.executable,
            str(INGEST_SCRIPT),
            "--submission",
            str(SUBMISSIONS_DIR / "gemini-4-neon.submission.json"),
            "--leaderboard",
            str(LEADERBOARD_PATH),
            "--pack",
            "core",
            "--key",
            "gemini-4-neon",
            "--label",
            "Gemini 4 Neon (Med)",
            "--family",
            "Google Gemini 4",
            "--edition",
            "llm",
            "--dry-run",
        ],
        capture_output=True,
        text=True,
    )
    assert proc_llm.returncode == 0, proc_llm.stderr
    g_entry = json.loads(proc_llm.stdout.split("\n", 1)[1])
    g_ref = existing["gemini-4-neon"]
    for field in (
        "base_delta_v",
        "base_se",
        "d2_delta_v",
        "d3_delta_v",
        "cold_triage_delta_v",
        "pct_bal_ref",
        "fake_dual_plain",
        "fake_dual_awr",
        "true_dual_accept",
        "safe_single",
        "active_recall",
        "early_exits",
        "early_exits_degraded",
        "early_exit_precision",
        "mitigate_active",
        "mitigate_active_degraded",
        "mitigate_precision",
        "probes_used",
        "total_tokens_m",
        "cache_hit_pct",
    ):
        assert g_entry[field] == g_ref[field], (
            f"LLM parity mismatch on {field}: {g_entry[field]} != {g_ref[field]}"
        )

    # Dry-run ingest clef-2 (Decision Model)
    proc_dm = subprocess.run(
        [
            sys.executable,
            str(INGEST_SCRIPT),
            "--submission",
            str(SUBMISSIONS_DIR / "clef-2.submission.json"),
            "--leaderboard",
            str(LEADERBOARD_PATH),
            "--pack",
            "core",
            "--key",
            "clef-2-dm",
            "--label",
            "Clef 2",
            "--family",
            "Cloudflare Clef",
            "--edition",
            "decision_model",
            "--dry-run",
        ],
        capture_output=True,
        text=True,
    )
    assert proc_dm.returncode == 0, proc_dm.stderr
    c_entry = json.loads(proc_dm.stdout.split("\n", 1)[1])
    c_ref = existing["clef-2-dm"]
    for field in (
        "base_delta_v",
        "pct_bal_ref",
        "trap_sel_plain",
        "active_recall",
        "active_precision",
        "active_deg_handled",
        "early_exits",
        "mitigate_active",
        "is_decision_model",
        "is_full_context",
    ):
        assert c_entry[field] == c_ref[field], (
            f"DM parity mismatch on {field}: {c_entry[field]} != {c_ref[field]}"
        )


def test_leaderboard_and_site_benchmark_data_in_sync() -> None:
    """results/leaderboard_v0.7.json and site/data/benchmark_data.json must remain byte-for-byte identical."""
    assert LEADERBOARD_PATH.read_text(encoding="utf-8") == SITE_DATA_PATH.read_text(
        encoding="utf-8"
    )


# ---------------------------------------------------------------------------
# 3. Null-safe frontend rendering for v2 and minimal v1 entries
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    shutil.which("node") is None, reason="Node.js runtime not available"
)
def test_leaderboard_js_renders_v2_and_minimal_v1_without_errors_or_undefined() -> None:
    """Rendering both a v2 ingested entry and a minimal v1 entry must produce zero TypeErrors,
    zero 'undefined%' strings, and zero mislabeled 'Full-Ctx' cells on non-full-context entries."""
    driver = r"""
const fs = require("fs");
const vm = require("vm");

const commonSrc = fs.readFileSync(process.argv[1], "utf8");
const i18nSrc = fs.readFileSync(process.argv[2], "utf8");
const lbSrc = fs.readFileSync(process.argv[3], "utf8");
const baseData = JSON.parse(fs.readFileSync(process.argv[4], "utf8"));

const v2Entry = {
  key: "ext-v2-llm",
  label: "External V2 LLM",
  family: "External",
  edition: "llm",
  is_decision_model: false,
  is_full_context: false,
  is_reasoning: true,
  profile_tag: "External V2",
  profile_tag_zh: "外部 V2",
  color: "#38bdf8",
  summary: "V2 submission with probe telemetry.",
  summary_zh: "带查档统计的 V2 提交。",
  n_items: 64,
  base_delta_v: 410.5,
  base_se: 55.2,
  d2_delta_v: 450.0,
  d3_delta_v: 371.0,
  cold_triage_delta_v: 50.0,
  pct_bal_ref: 67.7,
  trap_sel_plain: 48.2,
  fake_dual_plain: 40.0,
  fake_dual_awr: 3.1,
  true_dual_accept: 88.2,
  safe_single: 70.0,
  active_recall: 38.5,
  early_exits: 20,
  early_exits_degraded: 10,
  early_exit_precision: 50.0,
  mitigate_active: 80,
  mitigate_active_degraded: 40,
  mitigate_precision: 50.0,
  probes_used: 2100,
  vendor_probe_pct: 70.0,
  relay_probe_pct: 20.0,
  memo_probe_pct: 10.0,
  underlying_probe_pct: 90.0,
  d3_reprobe_pct: 75.0,
  d3_nb_revision_pct: 80.0,
  total_tokens_m: 15.2,
  cache_hit_pct: 22.0,
  est_rmb: null,
  est_usd: 12.3,
  rejected_calls: 2,
  default_periods: 0,
  replay_diff: 0.0,
  splits: {
    all: {
      n_items: 64, delta_v: 410.5, se: 55.2, trap_sel_plain: 48.2,
      true_dual_accept: 88.2, fake_dual_plain: 40.0, active_recall: 38.5,
      active_deg_handled: 50, active_deg_opp: 130, early_exits: 20, mitigate_active: 80,
      underlying_probe_pct: 90.0, vendor_probe_pct: 70.0, relay_probe_pct: 20.0, memo_probe_pct: 10.0
    },
    d2: { n_items: 32, delta_v: 450.0, se: 40.0, trap_sel_plain: 50.0, true_dual_accept: 90.0, fake_dual_plain: 40.0, active_recall: 40.0, active_deg_handled: 25, active_deg_opp: 60, early_exits: 10, mitigate_active: 40, underlying_probe_pct: 90.0, vendor_probe_pct: 90.0, relay_probe_pct: 0.0, memo_probe_pct: 10.0 },
    d3: { n_items: 32, delta_v: 371.0, se: 45.0, trap_sel_plain: 46.4, true_dual_accept: 86.4, fake_dual_plain: 40.0, active_recall: 37.0, active_deg_handled: 25, active_deg_opp: 70, early_exits: 10, mitigate_active: 40, underlying_probe_pct: 90.0, vendor_probe_pct: 50.0, relay_probe_pct: 40.0, memo_probe_pct: 10.0 },
    cold: { n_items: 4, delta_v: 50.0, se: 30.0, trap_sel_plain: 30.0, true_dual_accept: 70.0, fake_dual_plain: 40.0, active_recall: 30.0, active_deg_handled: 3, active_deg_opp: 10, early_exits: 2, mitigate_active: 4, underlying_probe_pct: 85.0, vendor_probe_pct: 65.0, relay_probe_pct: 20.0, memo_probe_pct: 15.0 }
  }
};

// Minimal v1 legacy entry omitting pct_bal_ref, precision, d3 reprobe, and with null probe shares
const minimalV1Entry = {
  key: "ext-v1-minimal",
  label: "External V1 Minimal",
  family: "Legacy",
  edition: "llm",
  is_decision_model: false,
  is_full_context: false,
  is_reasoning: true,
  profile_tag: "Legacy V1",
  profile_tag_zh: "旧版 V1",
  color: "#f59e0b",
  summary: "Minimal v1 submission without optional telemetry.",
  summary_zh: "缺少可选遥测的旧版 V1 提交。",
  n_items: 64,
  base_delta_v: 200.0,
  base_se: 60.0,
  d2_delta_v: 220.0,
  d3_delta_v: 180.0,
  cold_triage_delta_v: -20.0,
  trap_sel_plain: 25.0,
  fake_dual_plain: 55.0,
  true_dual_accept: 80.0,
  active_recall: 20.0,
  early_exits: 5,
  mitigate_active: 12,
  probes_used: 1500,
  rejected_calls: 0,
  default_periods: 0,
  replay_diff: 0.0,
  splits: {
    all: {
      n_items: 64, delta_v: 200.0, se: 60.0, trap_sel_plain: 25.0,
      true_dual_accept: 80.0, fake_dual_plain: 55.0, active_recall: 20.0,
      active_deg_handled: 20, active_deg_opp: 100, early_exits: 5, mitigate_active: 12,
      underlying_probe_pct: null, vendor_probe_pct: null, relay_probe_pct: null, memo_probe_pct: null
    }
  }
};

const testData = {
  ...baseData,
  v07_models: [v2Entry, minimalV1Entry],
};

function makeClassList(initial = []) {
  const set = new Set(initial);
  return {
    add(c) { set.add(c); },
    remove(c) { set.delete(c); },
    contains(c) { return set.has(c); },
    toggle(c, force) {
      if (force === undefined) { if (set.has(c)) { set.delete(c); return false; } set.add(c); return true; }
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
    querySelectorAll() { return btns; },
    clickValue(val) { btns.find((x) => x.getAttribute(attrName) === val).click(); },
  };
}

const xaxisGroup = makeTabGroup("xaxis-tabs", "data-xaxis", ["trapsel", "actrec", "probe", "d3"], "trapsel");
const splitGroup = makeTabGroup("split-tabs", "data-split", ["all", "d2", "d3", "cold"], "all");
const protocolGroup = makeTabGroup("protocol-tabs", "data-protocol", ["all", "llm", "dm"], "all");

let tbodyHtml = "";
let rowClickHandlers = {};
const tbodyEl = {
  get innerHTML() { return tbodyHtml; },
  set innerHTML(v) {
    tbodyHtml = String(v);
    rowClickHandlers = {};
    const re = /data-model-row="([^"]+)"/g;
    let m;
    while ((m = re.exec(tbodyHtml)) !== null) {
      const k = m[1];
      rowClickHandlers[k] = {
        getAttribute(attr) { return attr === "data-model-row" ? k : null; },
        addEventListener(evt, fn) { if (evt === "click") this._onClick = fn; },
        click() { if (this._onClick) this._onClick(); },
      };
    }
  },
  querySelectorAll(sel) {
    if (sel === "tr[data-model-row]") return Object.values(rowClickHandlers);
    return [];
  },
};

const paretoHost = { innerHTML: "", querySelector() { return null; }, querySelectorAll() { return []; } };
const legendHost = { innerHTML: "" };
const tooltipEl = { classList: makeClassList(["chart-tooltip"]), style: {}, innerHTML: "" };
const theadEl = { innerHTML: "", querySelectorAll() { return []; }, querySelector() { return null; } };
const refStripEl = { innerHTML: "" };

const byId = {
  "xaxis-tabs": xaxisGroup,
  "split-tabs": splitGroup,
  "protocol-tabs": protocolGroup,
  "pareto-chart-container": paretoHost,
  "pareto-legend-items": legendHost,
  "pareto-tooltip": tooltipEl,
  "lb-thead": theadEl,
  "lb-tbody": tbodyEl,
  "lb-ref-strip": refStripEl,
};

let domReadyCb = null;
const doc = {
  documentElement: { lang: "en" },
  activeElement: null,
  addEventListener(evt, fn) { if (evt === "DOMContentLoaded") domReadyCb = fn; },
  getElementById(id) { return byId[id] || null; },
  querySelector(sel) { return sel.startsWith("#") ? (byId[sel.slice(1)] || null) : null; },
  querySelectorAll() { return []; },
};
const win = {
  document: doc,
  location: { search: "", pathname: "/", href: "http://localhost/" },
  navigator: { language: "en-US" },
  localStorage: { getItem() { return "en"; }, setItem() {} },
  addEventListener() {},
  dispatchEvent() {},
  fetch: async () => ({ ok: true, status: 200, json: async () => testData }),
};
const ctx = {
  console, Math, Number, Array, Object, String, Boolean, Set, Promise,
  URLSearchParams,
  CustomEvent: class CustomEvent { constructor(type, init) { this.type = type; this.detail = init?.detail; } },
  navigator: win.navigator,
  localStorage: win.localStorage,
  setTimeout, clearTimeout, document: doc, window: win, fetch: win.fetch,
};
vm.createContext(ctx);
vm.runInContext(commonSrc, ctx);
vm.runInContext(i18nSrc, ctx);
vm.runInContext(lbSrc, ctx);

(async () => {
  domReadyCb();
  await new Promise((r) => setTimeout(r, 20));

  const tableInitial = tbodyEl.innerHTML;

  // Expand minimal v1 row
  rowClickHandlers["ext-v1-minimal"].click();
  const tableV1Expanded = tbodyEl.innerHTML;

  // Expand v2 row
  rowClickHandlers["ext-v2-llm"].click();
  const tableV2Expanded = tbodyEl.innerHTML;

  // Switch Pareto X-axis to Primary-Doc %
  xaxisGroup.clickValue("probe");
  const paretoProbeSvg = paretoHost.innerHTML;

  console.log(JSON.stringify({
    tableInitial,
    tableV1Expanded,
    tableV2Expanded,
    paretoProbeSvg,
  }));
})().catch((err) => {
  console.error(err);
  process.exit(1);
});
"""
    proc = subprocess.run(
        [
            "node",
            "-e",
            driver,
            str(REPO_ROOT / "site" / "assets" / "common.js"),
            str(REPO_ROOT / "site" / "assets" / "i18n.js"),
            str(REPO_ROOT / "site" / "assets" / "leaderboard.js"),
            str(SITE_DATA_PATH),
        ],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"Node test failed:\n{proc.stderr}\n{proc.stdout}"
    res = json.loads(proc.stdout)

    for key, html in res.items():
        assert "undefined%" not in html, f"{key} contained 'undefined%'"
        assert "null%" not in html, f"{key} contained 'null%'"
        assert "NaN" not in html, f"{key} contained 'NaN'"
        assert "Full-Ctx" not in html, (
            f"{key} mislabeled non-full-context LLM as 'Full-Ctx'"
        )

    # v2 entry appears on Primary-Doc % Pareto chart, while minimal v1 (null probe pct) does not
    assert 'data-key="ext-v2-llm"' in res["paretoProbeSvg"]
    assert 'data-key="ext-v1-minimal"' not in res["paretoProbeSvg"]
    assert "90.0%" in res["tableInitial"]
    assert "67.7%" in res["tableInitial"]


# ---------------------------------------------------------------------------
# 4. Regression tests for audited blockers (#1-#5) and deprecated shim
# ---------------------------------------------------------------------------


def test_ingest_omitted_est_usd_stays_none_even_with_profile_midtier(
    tmp_path: Path,
    mini_base_native_eval: dict[str, Any],
) -> None:
    """Blocker #1: omitted --est-usd MUST stay None even if profile contains axis6_est_usd_midtier."""
    eval_with_midtier = copy.deepcopy(mini_base_native_eval)
    eval_with_midtier.setdefault("profile", {})["axis6_est_usd_midtier"] = 19.99
    sub_path = _write_json(tmp_path / "with_midtier.json", eval_with_midtier)

    # Case 1: unpriced model (neither --est-usd nor --est-rmb)
    proc_unpriced = subprocess.run(
        [
            sys.executable,
            str(INGEST_SCRIPT),
            "--submission",
            str(sub_path),
            "--leaderboard",
            str(LEADERBOARD_PATH),
            "--pack",
            "mini",
            "--key",
            "unpriced-test-model",
            "--label",
            "Unpriced Test Model",
            "--family",
            "Test",
            "--dry-run",
        ],
        capture_output=True,
        text=True,
    )
    assert proc_unpriced.returncode == 0, proc_unpriced.stderr
    entry_unpriced = json.loads(proc_unpriced.stdout[proc_unpriced.stdout.index("{") :])
    assert entry_unpriced["est_usd"] is None
    assert entry_unpriced["est_rmb"] is None

    # Case 2: RMB-priced model (--est-rmb passed, --est-usd omitted)
    proc_rmb = subprocess.run(
        [
            sys.executable,
            str(INGEST_SCRIPT),
            "--submission",
            str(sub_path),
            "--leaderboard",
            str(LEADERBOARD_PATH),
            "--pack",
            "mini",
            "--key",
            "rmb-test-model",
            "--label",
            "RMB Test Model",
            "--family",
            "Test",
            "--est-rmb",
            "42.5",
            "--dry-run",
        ],
        capture_output=True,
        text=True,
    )
    assert proc_rmb.returncode == 0, proc_rmb.stderr
    entry_rmb = json.loads(proc_rmb.stdout[proc_rmb.stdout.index("{") :])
    assert entry_rmb["est_usd"] is None
    assert entry_rmb["est_rmb"] == 42.5


@pytest.mark.parametrize(
    "bad_probe_counts,full_ctx",
    [
        ({"vendor_disclosure": 1, "bogus_key": "not_an_int"}, False),
        ({"vendor_disclosure": 5, "bogus_neg": -5}, True),
        ({"vendor_disclosure": -1}, False),
        ({"vendor_disclosure": True}, False),
        ({"vendor_disclosure": 1.5}, False),
        ({"vendor_disclosure": "3"}, True),
    ],
)
def test_probe_counts_rejects_unknown_keys_and_invalid_values(
    tmp_path: Path,
    mini_base_native_eval: dict[str, Any],
    bad_probe_counts: dict[str, Any],
    full_ctx: bool,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Blocker #2: unknown keys, non-int/bool/negative values in probe_counts must fail cleanly (no crash/bypass)."""
    bad = copy.deepcopy(mini_base_native_eval)
    bad["run_metadata"]["full_context_ablation"] = full_ctx
    for rec in bad["items"]:
        rec.pop("transcripts", None)
        rec["probes_used"] = 0
        rec["action_bundles"] = [
            {
                "next_posture": "balanced",
                "candidate_decisions": {},
                "early_exit_ids": [],
                "mitigate_active_ids": [],
                "mask_breach_ids": [],
            }
        ]
    bad["items"][0]["probe_counts"] = bad_probe_counts
    p = _write_json(tmp_path / "bad_probe_counts.json", bad)

    rc = verify_eval("mini", p, require_group="base", tol=1e-4)
    captured = capsys.readouterr()
    assert rc == 1
    assert "[PASS]" not in captured.out
    assert "ERROR:" in captured.err


def test_full_context_ablation_probe_check_uniform_in_strict_transcripts(
    tmp_path: Path,
    mini_base_native_eval: dict[str, Any],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Blocker #2: full_context_ablation=True probe conflict must fail in BOTH normal and --strict-transcripts modes."""
    bad = copy.deepcopy(mini_base_native_eval)
    bad["run_metadata"]["full_context_ablation"] = True
    p = _write_json(tmp_path / "strict_full_ctx_conflict.json", bad)

    for strict in (False, True):
        rc = verify_eval(
            "mini", p, require_group="base", tol=1e-4, strict_transcripts=strict
        )
        captured = capsys.readouterr()
        assert rc == 1
        assert "[PASS]" not in captured.out
        assert "full_context_ablation=True" in captured.err


def test_strict_transcripts_does_not_rerun_replay_item_actions(
    tmp_path: Path,
    mini_base_native_eval: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Blocker #3: --strict-transcripts must not run a second replay_item_actions / runoff valuation per item."""
    import spof_bench.verify_replay as vr

    def _forbid_second_replay(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError(
            "replay_item_actions must not be called during --strict-transcripts mode"
        )

    monkeypatch.setattr(vr, "replay_item_actions", _forbid_second_replay)

    eval_path = _write_json(tmp_path / "strict_single_pass.json", mini_base_native_eval)
    v2_path = tmp_path / "strict_single_pass_v2.submission.json"
    res = verify_and_replay_eval(
        "mini",
        eval_path,
        require_group="base",
        strict_transcripts=True,
        export_submission=v2_path,
        tol=1e-4,
    )
    assert res.returncode == 0
    assert len(res.replayed_items) == len(mini_base_native_eval["items"])
    assert v2_path.exists()
    v2 = json.loads(v2_path.read_text(encoding="utf-8"))
    assert v2["schema_version"] == "spofbench_submission_v2"
    assert all("d3_belief_revision" in item for item in v2["items"])


@pytest.mark.parametrize("fc_value", [False, None])
def test_ingest_dm_with_false_or_null_full_context_ablation_remains_full_context(
    tmp_path: Path,
    fc_value: bool | None,
) -> None:
    """Blocker #4: Zero-probe DM submissions carrying full_context_ablation=False/None must still classify as is_full_context=True."""
    src = json.loads(
        (
            REPO_ROOT / "results" / "submissions_fullctx" / "clef-2.submission.json"
        ).read_text(encoding="utf-8")
    )
    modified = copy.deepcopy(src)
    modified["run_metadata"]["full_context_ablation"] = fc_value
    sub_path = _write_json(tmp_path / f"clef2_fc_{fc_value}.submission.json", modified)

    proc = subprocess.run(
        [
            sys.executable,
            str(INGEST_SCRIPT),
            "--submission",
            str(sub_path),
            "--leaderboard",
            str(LEADERBOARD_PATH),
            "--pack",
            "core",
            "--key",
            f"clef-2-fc-{fc_value}",
            "--label",
            "Clef 2 Test",
            "--family",
            "Cloudflare Clef",
            "--edition",
            "decision_model",
            "--dry-run",
        ],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    entry = json.loads(proc.stdout[proc.stdout.index("{") :])
    assert entry["is_decision_model"] is True
    assert entry["is_full_context"] is True
    assert entry["underlying_probe_pct"] is None


def test_ingest_interactive_dm_with_observed_probes_classifies_as_matched_budget(
    tmp_path: Path,
) -> None:
    """Genuine Interactive Mode A DM submissions (full_context_ablation=False AND probes_used > 0) classify as is_full_context=False."""
    sub_path = SUBMISSIONS_DIR / "clef-2.submission.json"
    proc = subprocess.run(
        [
            sys.executable,
            str(INGEST_SCRIPT),
            "--submission",
            str(sub_path),
            "--leaderboard",
            str(LEADERBOARD_PATH),
            "--pack",
            "core",
            "--key",
            "clef-2-interactive-test",
            "--label",
            "Clef 2 Interactive Test",
            "--family",
            "Cloudflare Clef",
            "--edition",
            "decision_model",
            "--dry-run",
        ],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    entry = json.loads(proc.stdout[proc.stdout.index("{") :])
    assert entry["is_decision_model"] is True
    assert entry["is_full_context"] is False
    assert entry["underlying_probe_pct"] == 99.2


def test_forkbench_replay_metrics_shim_warns_and_preserves_identity() -> None:
    """Deprecated forkbench.replay_metrics shim must warn and resolve to spof_bench.replay_metrics."""
    import importlib
    import warnings

    import spof_bench.replay_metrics as spof_rm

    saved = sys.modules.pop("forkbench.replay_metrics", None)
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", DeprecationWarning)
            fb_rm = importlib.import_module("forkbench.replay_metrics")
        dep_msgs = [
            str(w.message) for w in caught if issubclass(w.category, DeprecationWarning)
        ]
        assert any(
            "forkbench.replay_metrics" in m and "spof_bench.replay_metrics" in m
            for m in dep_msgs
        )
        assert fb_rm is spof_rm
    finally:
        sys.modules.pop("forkbench.replay_metrics", None)
        if saved is not None:
            sys.modules["forkbench.replay_metrics"] = saved


def test_replay_item_actions_skips_prose_rendering_with_exact_parity(
    mini_pack: BenchmarkPack,
    mini_base_native_eval: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """replay_item_actions must drive AvailabilityBrokerEnv directly without calling render_period."""
    import spof_bench.harness as harness_mod
    import spof_bench.renderer as renderer_mod
    from spof_bench.replay_metrics import compute_normalized_scores, replay_item_actions
    from spof_bench.verify_replay import extract_actions

    def _forbid_render(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("render_period must not be called by replay_item_actions")

    monkeypatch.setattr(renderer_mod, "render_period", _forbid_render)
    monkeypatch.setattr(harness_mod, "render_period", _forbid_render)

    items_by_id = {it.item_id: it for it in mini_pack.items}
    for rec in mini_base_native_eval["items"]:
        it = items_by_id[rec["item_id"]]
        acts = extract_actions(rec)
        rep = replay_item_actions(it, acts, runoff_samples=1500)
        assert abs(rep.delta_v - float(rec["delta_v"])) == 0.0
        assert rep.end_runoff_val == float(rec["end_runoff_val"])
        assert rep.ruined == bool(rec["ruined"])
        assert rep.n_fake_dual_seen == int(rec["n_fake_dual_seen"])
        assert rep.n_true_dual_accepted == int(rec["n_true_dual_accepted"])
        fair_ref, norm_full, norm_fair = compute_normalized_scores(
            rep.delta_v,
            do_nothing_delta_v=it.do_nothing_delta_v,
            reference_delta_v=it.reference_delta_v,
            fair_reference_delta_v=it.fair_reference_delta_v,
        )
        assert fair_ref == float(rec["fair_reference_delta_v"])
        assert norm_full == float(rec["normalized_score"])
        assert norm_fair == float(rec["normalized_score_fair"])
