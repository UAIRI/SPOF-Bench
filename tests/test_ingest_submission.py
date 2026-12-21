"""Regression tests for scripts/ingest_submission.py, probe_counts export, and leaderboard.js hardening."""

from __future__ import annotations

import dataclasses
import importlib.util
import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest

from spof_bench.benchmark_pack import BenchmarkPack, resolve_pack_path
from spof_bench.runner import BenchmarkRunner, MockPersonaBackend
from spof_bench.verify_replay import extract_probe_counts, verify_eval

REPO_ROOT = Path(__file__).resolve().parents[1]
INGEST_SCRIPT = REPO_ROOT / "scripts" / "ingest_submission.py"
LEADERBOARD_JSON = REPO_ROOT / "results" / "leaderboard_v0.7.json"
GEMINI_SUBMISSION = (
    REPO_ROOT / "results" / "submissions" / "gemini-4-neon.submission.json"
)
CLEF2_SUBMISSION = REPO_ROOT / "results" / "submissions" / "clef-2.submission.json"
CLEF2_FULLCTX_SUBMISSION = (
    REPO_ROOT / "results" / "submissions_fullctx" / "clef-2.submission.json"
)
COMMON_JS = REPO_ROOT / "site" / "assets" / "common.js"
LEADERBOARD_JS = REPO_ROOT / "site" / "assets" / "leaderboard.js"


def _load_ingest_module():
    spec = importlib.util.spec_from_file_location("ingest_submission", INGEST_SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _run_ingest_dry(
    submission: Path, *, extra_args: list[str] | None = None
) -> dict[str, Any]:
    mod = _load_ingest_module()
    argv = [
        "--submission",
        str(submission),
        "--leaderboard",
        str(LEADERBOARD_JSON),
        "--key",
        "test-ingested-model",
        "--label",
        "Test Ingested Model",
        "--family",
        "Test Family",
        "--dry-run",
    ]
    if extra_args:
        argv.extend(extra_args)

    import io
    from contextlib import redirect_stdout

    buf = io.StringIO()
    with redirect_stdout(buf):
        mod.main(argv)
    out = buf.getvalue()
    # verify_eval prints a [PASS] line before JSON output
    json_start = out.index("{")
    return json.loads(out[json_start:])


REQUIRED_FRONTEND_KEYS = {
    "key",
    "label",
    "family",
    "edition",
    "is_decision_model",
    "is_full_context",
    "is_reasoning",
    "profile_tag",
    "profile_tag_zh",
    "color",
    "summary",
    "summary_zh",
    "n_items",
    "base_delta_v",
    "base_se",
    "d2_delta_v",
    "d3_delta_v",
    "cold_triage_delta_v",
    "pct_bal_ref",
    "trap_sel_plain",
    "fake_dual_plain",
    "true_dual_accept",
    "active_recall",
    "early_exits",
    "early_exits_degraded",
    "early_exit_precision",
    "mitigate_active",
    "mitigate_active_degraded",
    "mitigate_precision",
    "probes_used",
    "vendor_probe_pct",
    "relay_probe_pct",
    "memo_probe_pct",
    "underlying_probe_pct",
    "d3_reprobe_pct",
    "d3_nb_revision_pct",
    "rejected_calls",
    "default_periods",
    "replay_diff",
    "splits",
}


def test_ingest_compact_llm_submission_schema_and_pct_bal_ref(tmp_path: Path) -> None:
    """Ingesting gemini-4-neon.submission.json emits full schema, exact pct_bal_ref, and null probe shares."""
    entry = _run_ingest_dry(GEMINI_SUBMISSION, extra_args=["--color", "#f472b6"])

    missing = REQUIRED_FRONTEND_KEYS - set(entry.keys())
    assert not missing, f"Missing required frontend keys: {sorted(missing)}"

    lb = json.loads(LEADERBOARD_JSON.read_text(encoding="utf-8"))
    canonical = next(m for m in lb["v07_models"] if m["key"] == "gemini-4-neon")

    assert entry["base_delta_v"] == canonical["base_delta_v"]
    assert entry["pct_bal_ref"] == canonical["pct_bal_ref"] == 79.4
    assert entry["is_decision_model"] is False
    assert entry["is_full_context"] is False

    # Compact submission without transcripts/probe_counts must emit None (not 0.0) for probe shares
    for k in (
        "underlying_probe_pct",
        "vendor_probe_pct",
        "relay_probe_pct",
        "memo_probe_pct",
    ):
        assert entry[k] is None
        for sp_name in ("all", "d2", "d3", "cold"):
            assert entry["splits"][sp_name][k] is None

    # Unavailable transcript-only diagnostics are explicitly None (present as keys, never omitted)
    assert entry["d3_reprobe_pct"] is None
    assert entry["d3_nb_revision_pct"] is None
    # Action-derived exit/mitigation precision is deterministically recomputed via replay
    assert entry["early_exits_degraded"] == canonical["early_exits_degraded"]
    assert entry["early_exit_precision"] == canonical["early_exit_precision"]
    assert entry["mitigate_active_degraded"] == canonical["mitigate_active_degraded"]
    assert entry["mitigate_precision"] == canonical["mitigate_precision"]

    # Also verify non-dry-run upsert into a temporary leaderboard copy
    tmp_lb = tmp_path / "leaderboard.json"
    shutil.copy2(LEADERBOARD_JSON, tmp_lb)
    mod = _load_ingest_module()
    mod.main(
        [
            "--submission",
            str(GEMINI_SUBMISSION),
            "--leaderboard",
            str(tmp_lb),
            "--key",
            "gemini-4-neon-reingested",
            "--label",
            "Gemini 4 Neon Reingested",
            "--family",
            "Google Gemini 4",
            "--color",
            "#f472b6",
        ]
    )
    updated = json.loads(tmp_lb.read_text(encoding="utf-8"))
    ingested = next(
        m for m in updated["v07_models"] if m["key"] == "gemini-4-neon-reingested"
    )
    assert ingested["pct_bal_ref"] == 79.4


def test_ingest_decision_model_submission_parity(tmp_path: Path) -> None:
    """Decision model ingestion enforces --full-context isolation for Full-Context Mode A ablations."""
    import sys

    # 1. Primary Interactive Mode A submission (probes_used > 0)
    entry = _run_ingest_dry(
        CLEF2_SUBMISSION,
        extra_args=["--edition", "decision_model", "--color", "#06b6d4"],
    )

    missing = REQUIRED_FRONTEND_KEYS - set(entry.keys())
    assert not missing, f"Missing required frontend keys: {sorted(missing)}"

    lb = json.loads(LEADERBOARD_JSON.read_text(encoding="utf-8"))
    canonical = next(m for m in lb["v07_models"] if m["key"] == "clef-2-dm")

    assert entry["is_decision_model"] is True
    assert entry["is_full_context"] is False
    assert entry["edition_badge"] == "Decision Model"
    assert entry["edition_badge_zh"] == "决策型模型"
    assert entry["pct_bal_ref"] == canonical["pct_bal_ref"]
    assert entry["active_precision"] == canonical["active_precision"]
    assert entry["active_deg_handled"] == canonical["active_deg_handled"]
    assert entry["underlying_probe_pct"] == canonical["underlying_probe_pct"] == 99.2
    assert entry["vendor_probe_pct"] > 0.0
    assert entry["relay_probe_pct"] > 0.0

    # 2(a). Default invocation (without --full-context) MUST reject Full-Context Mode A submission
    proc_reject = subprocess.run(
        [
            sys.executable,
            str(INGEST_SCRIPT),
            "--submission",
            str(CLEF2_FULLCTX_SUBMISSION),
            "--leaderboard",
            str(LEADERBOARD_JSON),
            "--key",
            "clef-2-dm",
            "--label",
            "Clef 2",
            "--family",
            "Cloudflare Clef",
            "--edition",
            "decision_model",
            "--color",
            "#06b6d4",
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_reject.returncode != 0
    assert "{" not in proc_reject.stdout
    assert (
        "full-context" in proc_reject.stderr.lower()
        or "full_context" in proc_reject.stderr.lower()
    )

    # 2(b). --full-context --dry-run succeeds with exact Full-Context Mode A metrics
    fc_entry = _run_ingest_dry(
        CLEF2_FULLCTX_SUBMISSION,
        extra_args=[
            "--edition",
            "decision_model",
            "--color",
            "#06b6d4",
            "--full-context",
        ],
    )
    fc_canonical = next(
        m for m in lb["v07_fullctx_models"] if m["key"] == "clef-2-dm-fc"
    )
    assert fc_entry["is_decision_model"] is True
    assert fc_entry["is_full_context"] is True
    assert fc_entry["pct_bal_ref"] == fc_canonical["pct_bal_ref"] == 64.8
    assert fc_entry["active_precision"] == fc_canonical["active_precision"] == 76.9
    assert fc_entry["active_deg_handled"] == fc_canonical["active_deg_handled"] == 90
    assert fc_entry["underlying_probe_pct"] is None
    assert fc_entry["vendor_probe_pct"] == 0.0
    assert fc_entry["relay_probe_pct"] == 0.0
    assert fc_entry["memo_probe_pct"] == 0.0

    # 2(c). Non-dry-run --full-context routes ONLY to v07_fullctx_models without touching v07_models or pairwise_choice_a
    reg_src = REPO_ROOT / "results" / "model_registry.json"
    tmp_lb = tmp_path / "leaderboard_fc.json"
    tmp_site = tmp_path / "benchmark_fc.json"
    tmp_reg = tmp_path / "model_registry_fc.json"
    shutil.copy2(LEADERBOARD_JSON, tmp_lb)
    shutil.copy2(LEADERBOARD_JSON, tmp_site)
    shutil.copy2(reg_src, tmp_reg)

    orig_lb = json.loads(tmp_lb.read_text(encoding="utf-8"))
    orig_reg = json.loads(tmp_reg.read_text(encoding="utf-8"))

    mod = _load_ingest_module()
    # Paired existing DM key updates clef-2-dm-fc in v07_fullctx_models and fullctx_* fields on registry["models"]["clef-2-dm"]
    mod.main(
        [
            "--submission",
            str(CLEF2_FULLCTX_SUBMISSION),
            "--leaderboard",
            str(tmp_lb),
            "--site-data",
            str(tmp_site),
            "--registry",
            str(tmp_reg),
            "--key",
            "clef-2-dm",
            "--label",
            "Clef 2",
            "--family",
            "Cloudflare Clef",
            "--edition",
            "decision_model",
            "--full-context",
            "--color",
            "#06b6d4",
            "--tag",
            "Updated FC Tag",
            "--tag-zh",
            "更新全量标签",
            "--summary",
            "Updated FC Summary",
            "--summary-zh",
            "更新全量摘要",
        ]
    )
    after_paired_lb = json.loads(tmp_lb.read_text(encoding="utf-8"))
    assert tmp_lb.read_text(encoding="utf-8") == tmp_site.read_text(encoding="utf-8")
    assert after_paired_lb["v07_models"] == orig_lb["v07_models"]
    assert after_paired_lb["pairwise_choice_a"] == orig_lb["pairwise_choice_a"]
    assert len(after_paired_lb["v07_fullctx_models"]) == len(
        orig_lb["v07_fullctx_models"]
    )
    updated_fc = next(
        m for m in after_paired_lb["v07_fullctx_models"] if m["key"] == "clef-2-dm-fc"
    )
    assert updated_fc["profile_tag"] == "Updated FC Tag"
    assert updated_fc["info_rent_dv"] == fc_canonical["info_rent_dv"]
    assert updated_fc["est_usd"] == fc_canonical["est_usd"]

    after_paired_reg = json.loads(tmp_reg.read_text(encoding="utf-8"))
    assert set(after_paired_reg["models"].keys()) == set(orig_reg["models"].keys())
    assert "clef-2-dm-fc" not in after_paired_reg["models"]
    assert (
        after_paired_reg["models"]["clef-2-dm"]["profile_tag"]
        == orig_reg["models"]["clef-2-dm"]["profile_tag"]
    )
    assert (
        after_paired_reg["models"]["clef-2-dm"]["fullctx_profile_tag"]
        == "Updated FC Tag"
    )

    # Standalone full-context model adds ONLY to v07_fullctx_models and registry["fullctx_models"]
    mod.main(
        [
            "--submission",
            str(CLEF2_FULLCTX_SUBMISSION),
            "--leaderboard",
            str(tmp_lb),
            "--site-data",
            str(tmp_site),
            "--registry",
            str(tmp_reg),
            "--key",
            "standalone-fc-dm",
            "--label",
            "Standalone FC DM",
            "--family",
            "Test",
            "--edition",
            "decision_model",
            "--full-context",
            "--color",
            "#06b6d4",
        ]
    )
    after_standalone_lb = json.loads(tmp_lb.read_text(encoding="utf-8"))
    assert after_standalone_lb["v07_models"] == orig_lb["v07_models"]
    assert after_standalone_lb["pairwise_choice_a"] == orig_lb["pairwise_choice_a"]
    assert (
        len(after_standalone_lb["v07_fullctx_models"])
        == len(orig_lb["v07_fullctx_models"]) + 1
    )
    assert any(
        m["key"] == "standalone-fc-dm-fc"
        for m in after_standalone_lb["v07_fullctx_models"]
    )
    assert not any(
        "standalone-fc-dm" in m["key"] for m in after_standalone_lb["v07_models"]
    )
    after_standalone_reg = json.loads(tmp_reg.read_text(encoding="utf-8"))
    assert set(after_standalone_reg["models"].keys()) == set(orig_reg["models"].keys())
    assert "standalone-fc-dm-fc" in after_standalone_reg["fullctx_models"]
    assert (
        after_standalone_reg["fullctx_models"]["standalone-fc-dm-fc"]["is_full_context"]
        is True
    )

    # Rebuilding via build_benchmark_data_from_submissions keeps standalone-fc-dm-fc isolated to v07_fullctx_models
    bsd_spec = importlib.util.spec_from_file_location(
        "build_site_data_fc_roundtrip", REPO_ROOT / "scripts" / "build_site_data.py"
    )
    assert bsd_spec is not None and bsd_spec.loader is not None
    bsd_mod = importlib.util.module_from_spec(bsd_spec)
    bsd_spec.loader.exec_module(bsd_mod)
    rebuilt_fc = bsd_mod.build_benchmark_data_from_submissions(
        registry_path=tmp_reg,
        repo_root=REPO_ROOT,
    )
    assert len(rebuilt_fc["v07_models"]) == len(orig_lb["v07_models"])
    assert not any("standalone-fc-dm" in m["key"] for m in rebuilt_fc["v07_models"])
    assert any(
        m["key"] == "standalone-fc-dm-fc" for m in rebuilt_fc["v07_fullctx_models"]
    )


def test_probe_counts_preserved_on_export_and_split_metrics_parity(
    tmp_path: Path,
) -> None:
    """Exporting a transcript-backed eval preserves probe_counts and yields identical probe shares."""
    mod = _load_ingest_module()
    pack_path = resolve_pack_path("mini")
    pack = BenchmarkPack.load(pack_path, verify=True)

    # Run 2 real items with MockPersonaBackend to generate genuine transcripts
    runner = BenchmarkRunner(
        MockPersonaBackend(persona="frontier_multihop"),
        runoff_samples=20,
        save_transcripts=True,
    )
    results = [runner.run_item(it) for it in pack.items[:2]]
    eval_payload = {
        "pack_name": pack.pack_name,
        "pack_hash": pack.pack_hash,
        "run_metadata": {
            "runoff_samples": 20,
            "full_context_ablation": False,
        },
        "items": [dataclasses.asdict(r) for r in results],
    }
    eval_path = tmp_path / "eval_with_transcripts.json"
    eval_path.write_text(json.dumps(eval_payload), encoding="utf-8")

    exported_path = tmp_path / "compact.submission.json"
    rc = verify_eval("mini", eval_path, tol=1e-4, export_submission=exported_path)
    assert rc == 0

    exported = json.loads(exported_path.read_text(encoding="utf-8"))
    for raw_item, compact_item in zip(
        eval_payload["items"], exported["items"], strict=True
    ):
        assert "transcripts" not in compact_item
        assert "probe_counts" in compact_item
        assert compact_item["probe_counts"] == extract_probe_counts(raw_item)

    m_from_transcripts = mod._split_metrics(
        eval_payload["items"], is_full_context=False
    )
    m_from_compact = mod._split_metrics(exported["items"], is_full_context=False)
    for k in (
        "underlying_probe_pct",
        "vendor_probe_pct",
        "relay_probe_pct",
        "memo_probe_pct",
    ):
        assert m_from_compact[k] == m_from_transcripts[k]
        assert m_from_compact[k] is not None


def test_split_metrics_exact_probe_share_math() -> None:
    """Verify _split_metrics computes exact probe shares from transcripts and compact probe_counts."""
    mod = _load_ingest_module()
    transcript_item = {
        "delta_v": 100.0,
        "transcripts": [
            {
                "period": 0,
                "messages": [
                    {
                        "role": "assistant",
                        "tool_calls": [
                            {
                                "function": {
                                    "name": "probe_document",
                                    "arguments": json.dumps(
                                        {"doc_id": "vendor_disclosure:V1"}
                                    ),
                                }
                            },
                            {
                                "function": {
                                    "name": "probe_document",
                                    "arguments": json.dumps(
                                        {"entity_name": "AcmeCorp"}
                                    ),
                                }
                            },
                            {
                                "function": {
                                    "name": "probe_document",
                                    "arguments": json.dumps(
                                        {"doc_id": "relay_spec:R1"}
                                    ),
                                }
                            },
                            {
                                "function": {
                                    "name": "probe_document",
                                    "arguments": json.dumps(
                                        {"doc_id": "reviewer_memo:C1"}
                                    ),
                                }
                            },
                            {
                                "function": {
                                    "name": "probe_document",
                                    "arguments": json.dumps(
                                        {"doc_id": "compliance_handbook:G01"}
                                    ),
                                }
                            },
                        ],
                    }
                ],
            }
        ],
    }
    m_tr = mod._split_metrics([transcript_item], is_full_context=False)
    assert m_tr["vendor_probe_pct"] == 40.0
    assert m_tr["relay_probe_pct"] == 20.0
    assert m_tr["memo_probe_pct"] == 20.0
    assert m_tr["underlying_probe_pct"] == 60.0

    compact_item = {
        "delta_v": 100.0,
        "probe_counts": extract_probe_counts(transcript_item),
    }
    m_cp = mod._split_metrics([compact_item], is_full_context=False)
    assert m_cp["vendor_probe_pct"] == 40.0
    assert m_cp["relay_probe_pct"] == 20.0
    assert m_cp["memo_probe_pct"] == 20.0
    assert m_cp["underlying_probe_pct"] == 60.0


def test_extract_probe_counts_ignores_non_finite_bool_and_negative_values() -> None:
    """extract_probe_counts must ignore bool, NaN, +/-Inf, negative, and non-numeric values."""
    counts = extract_probe_counts(
        {
            "probe_counts": {
                "vendor_disclosure": 3,
                "entity_name": True,
                "relay_spec": float("nan"),
                "reviewer_memo": float("inf"),
                "other": float("-inf"),
                "extra_neg": -5,
                "extra_str": "7",
                "extra_valid": 2.0,
            }
        }
    )
    assert counts == {
        "vendor_disclosure": 3,
        "entity_name": 0,
        "relay_spec": 0,
        "reviewer_memo": 0,
        "other": 2,
    }


@pytest.mark.parametrize(
    "bad_color",
    [
        "red",
        "#fff",
        "#12345g",
        "38bdf8",
        "#38bdf800",
        '#000000" onclick="alert(1)',
        "javascript:alert(1)",
    ],
)
def test_ingest_rejects_invalid_hex_color(bad_color: str) -> None:
    """--color must strictly match ^#[0-9a-fA-F]{6}$."""
    mod = _load_ingest_module()
    with pytest.raises(SystemExit) as exc_info:
        mod.main(
            [
                "--submission",
                str(GEMINI_SUBMISSION),
                "--key",
                "bad-color-model",
                "--label",
                "Bad Color",
                "--family",
                "Test",
                "--color",
                bad_color,
                "--dry-run",
            ]
        )
    assert exc_info.value.code != 0


@pytest.mark.skipif(
    shutil.which("node") is None, reason="Node.js runtime not available"
)
def test_leaderboard_js_renders_ingested_entries_safely() -> None:
    """Node runtime check: renderTable() and renderPareto() render ingested entries without throwing or printing undefined."""
    ingested_llm = _run_ingest_dry(GEMINI_SUBMISSION, extra_args=["--color", "#f472b6"])
    ingested_dm = _run_ingest_dry(
        CLEF2_SUBMISSION,
        extra_args=["--edition", "decision_model", "--color", "#06b6d4"],
    )
    ingested_dm["key"] = "ingested-dm"
    ingested_dm["label"] = "Ingested Clef 2"

    ingested_dm_fc = _run_ingest_dry(
        CLEF2_FULLCTX_SUBMISSION,
        extra_args=[
            "--edition",
            "decision_model",
            "--color",
            "#06b6d4",
            "--full-context",
        ],
    )
    ingested_dm_fc["key"] = "ingested-dm-fc"
    ingested_dm_fc["label"] = "Ingested Clef 2 (Full-Ctx)"

    # Also test a defensive edge case: missing pct_bal_ref + untrusted color & label
    untrusted_entry = dict(ingested_llm)
    untrusted_entry["key"] = "untrusted-edge"
    untrusted_entry["label"] = '<img src=x onerror="alert(1)">'
    untrusted_entry["color"] = 'red" onmouseover="alert(1)'
    del untrusted_entry["pct_bal_ref"]

    lb = json.loads(LEADERBOARD_JSON.read_text(encoding="utf-8"))
    test_data = {
        "offline_baselines": lb["offline_baselines"],
        "v07_models": [ingested_llm, ingested_dm, ingested_dm_fc, untrusted_entry],
    }

    driver = r"""
const fs = require("fs");
const vm = require("vm");

const commonSrc = fs.readFileSync(process.argv[1], "utf8");
const lbSrc = fs.readFileSync(process.argv[2], "utf8");
const data = JSON.parse(process.argv[3]);

function makeEl(id = "") {
  const listeners = {};
  const attrs = {};
  const classes = new Set();
  let htmlVal = "";
  let cachedRows = [];
  return {
    id,
    get innerHTML() { return htmlVal; },
    set innerHTML(v) {
      htmlVal = String(v);
      cachedRows = [];
      const re = /data-model-row="([^"]+)"/g;
      let m;
      while ((m = re.exec(htmlVal)) !== null) {
        const rowKey = m[1];
        const rowListeners = {};
        cachedRows.push({
          getAttribute(k) { return k === "data-model-row" ? rowKey : null; },
          addEventListener(evt, fn) { (rowListeners[evt] = rowListeners[evt] || []).push(fn); },
          click() { for (const fn of rowListeners.click || []) fn(); },
        });
      }
    },
    textContent: "",
    checked: true,
    dataset: {},
    style: {},
    classList: {
      add(c) { classes.add(c); },
      remove(c) { classes.delete(c); },
      toggle(c, f) { if (f) classes.add(c); else classes.delete(c); },
      contains(c) { return classes.has(c); },
    },
    setAttribute(k, v) { attrs[k] = String(v); },
    getAttribute(k) { return Object.prototype.hasOwnProperty.call(attrs, k) ? attrs[k] : null; },
    addEventListener(evt, fn) { (listeners[evt] = listeners[evt] || []).push(fn); },
    querySelector() { return null; },
    querySelectorAll(sel) {
      if (sel === "tr[data-model-row]") return cachedRows;
      return [];
    },
    closest() { return null; },
    matches() { return false; },
    getBoundingClientRect() { return { left: 0, top: 0, width: 900, height: 400 }; },
  };
}

const elements = {
  "pareto-chart-container": makeEl("pareto-chart-container"),
  "pareto-tooltip": makeEl("pareto-tooltip"),
  "lb-thead": makeEl("lb-thead"),
  "lb-tbody": makeEl("lb-tbody"),
  "lb-ref-strip": makeEl("lb-ref-strip"),
  "show-advanced": makeEl("show-advanced"),
};

const domListeners = {};
const winListeners = {};

const documentMock = {
  activeElement: null,
  getElementById(id) { return elements[id] || null; },
  querySelector() { return null; },
  querySelectorAll() { return []; },
  addEventListener(evt, fn) { (domListeners[evt] = domListeners[evt] || []).push(fn); },
};

const windowMock = {
  addEventListener(evt, fn) { (winListeners[evt] = winListeners[evt] || []).push(fn); },
};

const sandbox = {
  window: windowMock,
  document: documentMock,
  console,
  setTimeout: () => 1,
  clearTimeout: () => {},
  fetch: async () => ({ ok: true, status: 200, json: async () => data }),
};
sandbox.globalThis = sandbox;

vm.runInNewContext(commonSrc, sandbox);
vm.runInNewContext(lbSrc, sandbox);

(async () => {
  const errors = [];
  sandbox.console = {
    ...console,
    error: (...args) => errors.push(args.map(String).join(" ")),
  };

  for (const fn of domListeners.DOMContentLoaded || []) fn();
  await new Promise((r) => setTimeout(r, 30));

  const collapsedTbody = elements["lb-tbody"].innerHTML;
  const collapsedPareto = elements["pareto-chart-container"].innerHTML;

  // Click the ingested compact LLM row to expand it
  const rows = elements["lb-tbody"].querySelectorAll("tr[data-model-row]");
  const llmRow = rows.find((r) => r.getAttribute("data-model-row") === "test-ingested-model");
  if (!llmRow) throw new Error("Ingested LLM row not found in rendered table");
  llmRow.click();

  const expandedTbody = elements["lb-tbody"].innerHTML;

  process.stdout.write(JSON.stringify({
    errors,
    collapsedTbody,
    collapsedPareto,
    expandedTbody,
  }));
})();
"""

    proc = subprocess.run(
        [
            "node",
            "-e",
            driver,
            str(COMMON_JS),
            str(LEADERBOARD_JS),
            json.dumps(test_data),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    out = json.loads(proc.stdout)
    assert out["errors"] == [], f"Console errors during render: {out['errors']}"

    for label, html in [
        ("collapsedTbody", out["collapsedTbody"]),
        ("collapsedPareto", out["collapsedPareto"]),
        ("expandedTbody", out["expandedTbody"]),
    ]:
        assert "undefined" not in html, f"Found 'undefined' in {label}"
        assert "NaN" not in html, f"Found 'NaN' in {label}"

    # Compact LLM row must NOT show "other 100%" when expanded
    assert "other 100%" not in out["expandedTbody"]
    assert "unavailable for this compact submission" in out["expandedTbody"]
    # Compact LLM row should show fallback dash for unavailable probe share & diagnostics
    assert "79.4%" in out["collapsedTbody"]
    assert "Re-Checked: —" in out["expandedTbody"]
    assert "Notes Updated: —" in out["expandedTbody"]

    # Interactive Decision Model row shows real Primary-Doc % (99.2%); Full-Ctx DM row shows Full-Ctx
    assert "99.2%" in out["collapsedTbody"]
    assert "Full-Ctx" in out["collapsedTbody"]
    assert "Decision Model" in out["collapsedTbody"]

    # Pareto chart must not mislabel compact LLM as Decision Model
    assert "Prim —" in out["collapsedPareto"]

    # Untrusted label escaped and untrusted color replaced by safe fallback
    assert "&lt;img src=x onerror=&quot;alert(1)&quot;&gt;" in out["collapsedTbody"]
    assert 'onmouseover="alert(1)"' not in out["collapsedTbody"]
    assert "#60a5fa" in out["collapsedTbody"]


def test_ingest_dry_run_rejects_forged_governance_and_out_of_bounds_telemetry(
    tmp_path: Path,
) -> None:
    """scripts/ingest_submission.py --dry-run must exit non-zero and print no entry when
    governance counts, ruin state, usage cache ratio, or telemetry bounds are forged."""
    import sys

    forged = json.loads(GEMINI_SUBMISSION.read_text(encoding="utf-8"))
    item0 = forged["items"][0]
    item0["ruined"] = not bool(item0.get("ruined", False))
    item0["masked_actions_count"] = int(item0.get("masked_actions_count", 0)) + 2
    item0["usage"] = {
        "prompt_tokens": 1000,
        "cached_prompt_tokens": 5000,  # Would forge 500.0% cache hit rate
        "cache_creation_tokens": 0,
        "completion_tokens": 100,
        "reasoning_tokens": 0,
    }
    item0["probes_used"] = 9999
    forged_path = tmp_path / "forged_gemini.submission.json"
    forged_path.write_text(json.dumps(forged), encoding="utf-8")

    proc = subprocess.run(
        [
            sys.executable,
            str(INGEST_SCRIPT),
            "--submission",
            str(forged_path),
            "--leaderboard",
            str(LEADERBOARD_JSON),
            "--key",
            "forged-model",
            "--label",
            "Forged Model",
            "--family",
            "Forged",
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode != 0
    assert "{" not in proc.stdout
    for field in (
        "ruined",
        "masked_actions_count",
        "probes_used",
        "cached_prompt_tokens",
    ):
        assert field in proc.stderr, f"Expected {field!r} in stderr:\n{proc.stderr}"


def test_build_leaderboard_entry_rejects_unchecked_raw_telemetry() -> None:
    """build_leaderboard_entry itself must reject invalid usage/telemetry/governance even if called directly."""
    from spof_bench.replay_metrics import ReplayedItemMetrics

    mod = _load_ingest_module()
    pack = BenchmarkPack.load(resolve_pack_path("mini"), verify=True)
    lb = json.loads(LEADERBOARD_JSON.read_text(encoding="utf-8"))
    it = pack.items[0]

    replayed = ReplayedItemMetrics(
        item_id=it.item_id,
        group=it.group,
        tier=it.tier,
        cold_triage=it.cold_triage,
        delta_v=100.0,
        end_runoff_val=500.0,
        ruined=False,
        executed_bundles=[{"next_posture": "balanced"}],
        masked_actions_count=0,
        audit_discoveries_count=0,
    )
    bad_raw = {
        "item_id": it.item_id,
        "ruined": False,
        "masked_actions_count": 0,
        "audit_discoveries_count": 0,
        "probes_used": 0,
        "rejected_tool_calls": 0,
        "default_action_periods": 0,
        "usage": {
            "prompt_tokens": 100,
            "cached_prompt_tokens": 500,
            "cache_creation_tokens": 0,
            "completion_tokens": 10,
            "reasoning_tokens": 0,
        },
    }
    with pytest.raises(
        ValueError, match="cached_prompt_tokens=500 > prompt_tokens=100"
    ):
        mod.build_leaderboard_entry(
            replayed_items=[replayed],
            raw_items=[bad_raw],
            pack=pack,
            run_meta={},
            profile=None,
            max_diff=0.0,
            offline_baselines=lb["offline_baselines"],
            key="direct-forged",
            label="Direct Forged",
            family="Test",
            edition="llm",
            color="#38bdf8",
            tag="Test",
            tag_zh="测试",
            summary="Test",
            summary_zh="测试",
        )


@pytest.mark.parametrize("bad_runoff_samples", [1, 100000])
def test_ingest_rejects_non_canonical_runoff_samples(
    tmp_path: Path, bad_runoff_samples: int
) -> None:
    """scripts/ingest_submission.py must enforce runoff_samples=1500 under strict_submission."""
    import sys

    sub_data = json.loads(GEMINI_SUBMISSION.read_text(encoding="utf-8"))
    sub_data["run_metadata"]["runoff_samples"] = bad_runoff_samples
    if bad_runoff_samples == 100000:
        # Keep replay fast while still verifying strict runoff_samples rejection
        sub_data["items"] = sub_data["items"][:1]
    bad_path = tmp_path / f"runoff_{bad_runoff_samples}.submission.json"
    bad_path.write_text(json.dumps(sub_data), encoding="utf-8")

    proc = subprocess.run(
        [
            sys.executable,
            str(INGEST_SCRIPT),
            "--submission",
            str(bad_path),
            "--leaderboard",
            str(LEADERBOARD_JSON),
            "--pack",
            "core",
            "--key",
            f"canary-runoff-{bad_runoff_samples}",
            "--label",
            "Canary",
            "--family",
            "Canary",
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode != 0
    assert "{" not in proc.stdout
    assert "runoff_samples mismatch" in proc.stderr
    assert f"(eval={bad_runoff_samples} != expected=1500)" in proc.stderr


def test_ingest_rejects_missing_profile_and_missing_model_metadata(
    tmp_path: Path,
) -> None:
    """scripts/ingest_submission.py must reject null/missing profile and missing model metadata."""
    import sys

    base_sub = json.loads(GEMINI_SUBMISSION.read_text(encoding="utf-8"))

    # 1. Null profile
    no_profile = json.loads(json.dumps(base_sub))
    no_profile["profile"] = None
    no_profile_path = tmp_path / "no_profile.submission.json"
    no_profile_path.write_text(json.dumps(no_profile), encoding="utf-8")

    proc_profile = subprocess.run(
        [
            sys.executable,
            str(INGEST_SCRIPT),
            "--submission",
            str(no_profile_path),
            "--leaderboard",
            str(LEADERBOARD_JSON),
            "--pack",
            "core",
            "--key",
            "no-profile-model",
            "--label",
            "No Profile",
            "--family",
            "Test",
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_profile.returncode != 0
    assert "{" not in proc_profile.stdout
    assert "profile is null or missing" in proc_profile.stderr

    # 2. Missing model metadata
    no_model_meta = json.loads(json.dumps(base_sub))
    no_model_meta["run_metadata"].pop("model", None)
    no_model_meta["run_metadata"].pop("backend", None)
    no_model_path = tmp_path / "no_model_meta.submission.json"
    no_model_path.write_text(json.dumps(no_model_meta), encoding="utf-8")

    proc_meta = subprocess.run(
        [
            sys.executable,
            str(INGEST_SCRIPT),
            "--submission",
            str(no_model_path),
            "--leaderboard",
            str(LEADERBOARD_JSON),
            "--pack",
            "core",
            "--key",
            "no-model-meta",
            "--label",
            "No Model Meta",
            "--family",
            "Test",
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_meta.returncode != 0
    assert "{" not in proc_meta.stdout
    assert "non-empty run_metadata with model identifier required" in proc_meta.stderr


def test_ingest_non_reasoning_llm_and_rebuilds_pairwise_choice_a(
    tmp_path: Path,
) -> None:
    """Ingesting an additional model with --edition llm --non-reasoning sets is_reasoning=False and
    updates pairwise_choice_a from N*(N-1)/2 to (N+1)*N/2 rows identically in leaderboard and site JSONs."""
    qwen_sub = REPO_ROOT / "results" / "submissions" / "qwen-max.submission.json"
    reg_src = REPO_ROOT / "results" / "model_registry.json"
    tmp_lb = tmp_path / "leaderboard_v0.7.json"
    tmp_site = tmp_path / "benchmark_data.json"
    tmp_reg = tmp_path / "model_registry.json"
    tmp_llms = tmp_path / "llms.txt"
    shutil.copy2(LEADERBOARD_JSON, tmp_lb)
    shutil.copy2(LEADERBOARD_JSON, tmp_site)
    shutil.copy2(reg_src, tmp_reg)

    initial_lb = json.loads(tmp_lb.read_text(encoding="utf-8"))
    n_before = len(initial_lb["v07_models"])
    assert n_before >= 19
    assert len(initial_lb["pairwise_choice_a"]) == n_before * (n_before - 1) // 2

    mod = _load_ingest_module()
    mod.main(
        [
            "--submission",
            str(qwen_sub),
            "--leaderboard",
            str(tmp_lb),
            "--site-data",
            str(tmp_site),
            "--registry",
            str(tmp_reg),
            "--llms-txt",
            str(tmp_llms),
            "--key",
            "qwen-max-ext",
            "--label",
            "Qwen-Max External (non-R)",
            "--family",
            "Alibaba Qwen",
            "--edition",
            "llm",
            "--non-reasoning",
            "--color",
            "#a78bfa",
        ]
    )

    lb_text = tmp_lb.read_text(encoding="utf-8")
    site_text = tmp_site.read_text(encoding="utf-8")
    assert lb_text == site_text, (
        "Leaderboard and site JSON must remain byte-for-byte identical"
    )

    updated = json.loads(lb_text)
    n_after = n_before + 1
    expected_pairs = n_after * (n_after - 1) // 2
    assert len(updated["v07_models"]) == n_after
    ingested = next(m for m in updated["v07_models"] if m["key"] == "qwen-max-ext")
    qwen_canonical = next(m for m in updated["v07_models"] if m["key"] == "qwen-max")
    assert ingested["is_decision_model"] is False
    assert ingested["is_reasoning"] is False
    assert ingested["is_reasoning"] == qwen_canonical["is_reasoning"]

    updated_reg = json.loads(tmp_reg.read_text(encoding="utf-8"))
    assert updated_reg["models"]["qwen-max-ext"]["is_reasoning"] is False
    assert "Qwen-Max External (non-R)" in tmp_llms.read_text(encoding="utf-8")

    rows = updated["pairwise_choice_a"]
    assert len(rows) == expected_pairs, (
        f"Expected {n_after}*{n_before}/2={expected_pairs} pairwise rows, got {len(rows)}"
    )
    ext_pairs = [r for r in rows if "qwen-max-ext" in r["pair_key"].split("__vs__")]
    assert len(ext_pairs) == n_before
    for row in rows:
        assert 0.0 <= row["dv_p"] <= 1.0
        assert 0.0 <= row["trapsel_p"] <= 1.0
        assert row["dv_p"] - 1e-5 <= row["dv_p_holm_all_pairs"] <= 1.0
        assert row["dv_p"] - 1e-5 <= row["dv_p_holm_family"] <= 1.0
        assert row["trapsel_p"] - 1e-5 <= row["trapsel_p_holm_all_pairs"] <= 1.0
        assert row["trapsel_p"] - 1e-5 <= row["trapsel_p_holm_family"] <= 1.0


def test_ingest_path_traversal_d3_bounds_and_profile_token_validation(
    tmp_path: Path,
) -> None:
    """L1 #1, #5, #7: reject unsafe --key/registry traversal, forged D3 belief revision counts/pcts, and non-monotonic profile tokens."""
    import argparse
    import copy

    import pytest

    mod = _load_ingest_module()
    lb = json.loads(LEADERBOARD_JSON.read_text(encoding="utf-8"))

    # 1. L1 #1: unsafe --key rejected
    for bad_key in ("../evil", "foo/bar", ".hidden", "has space", "a..b"):
        with pytest.raises(argparse.ArgumentTypeError):
            mod._validate_model_key(bad_key)

    # 2. L1 #1: traversal submission_file / fullctx_submission_file in registry rejected
    with pytest.raises(ValueError, match="escapes base directory|Unsafe"):
        mod._resolve_submission_items_for_pairwise(
            [{"key": "gemini-4-neon"}],
            ingested_key="dummy",
            ingested_items=[],
            registry_models={
                "gemini-4-neon": {"submission_file": "../../etc/passwd"},
            },
            submissions_dir=REPO_ROOT / "results" / "submissions",
        )
    with pytest.raises(ValueError, match="escapes base directory|Unsafe"):
        mod._resolve_fullctx_submission_path(
            "gemini-4-neon",
            existing_registry_entry={"fullctx_submission_file": "../../etc/passwd"},
            submissions_fullctx_dir=REPO_ROOT / "results" / "submissions_fullctx",
        )

    # 3. L1 #5: validate_leaderboard_entry bounds d3_reprobe_pct / d3_nb_revision_pct to [0, 100]
    base_entry = copy.deepcopy(lb["v07_models"][0])
    for field, bad_val in (
        ("d3_reprobe_pct", 105.0),
        ("d3_reprobe_pct", -1.0),
        ("d3_nb_revision_pct", 120.0),
        ("d3_nb_revision_pct", -0.5),
    ):
        forged_entry = copy.deepcopy(base_entry)
        forged_entry[field] = bad_val
        with pytest.raises(ValueError, match=field):
            mod.validate_leaderboard_entry(forged_entry)

    # 4. L1 #5 & #7: forged d3_belief_revision counts and profile token totals rejected in build_leaderboard_entry & build_site_data
    sub_src = REPO_ROOT / "results" / "submissions" / "qwen-max.submission.json"
    sub_base = json.loads(sub_src.read_text(encoding="utf-8"))
    meta_map = json.loads(
        (REPO_ROOT / "results" / "model_registry.json").read_text(encoding="utf-8")
    )["models"]["qwen-max"]

    # Load build_site_data to test its L1 #7 profile token check directly
    bsd_spec = importlib.util.spec_from_file_location(
        "build_site_data_l1_7_test", REPO_ROOT / "scripts" / "build_site_data.py"
    )
    assert bsd_spec is not None and bsd_spec.loader is not None
    bsd_mod = importlib.util.module_from_spec(bsd_spec)
    bsd_spec.loader.exec_module(bsd_mod)

    for bad_profile_tokens in (
        {
            "axis6_prompt_tokens": 1000,
            "axis6_cached_prompt_tokens": 200,
            "axis6_total_tokens": 0,
        },
        {
            "axis6_prompt_tokens": 1000,
            "axis6_cached_prompt_tokens": 1500,
            "axis6_total_tokens": 2000,
        },
        {
            "axis6_prompt_tokens": -5,
            "axis6_cached_prompt_tokens": 0,
            "axis6_total_tokens": 100,
        },
    ):
        forged_sub = copy.deepcopy(sub_base)
        for it in forged_sub["items"]:
            it.pop("usage", None)
        forged_sub["profile"].update(bad_profile_tokens)
        with pytest.raises(ValueError, match="token|axis6_"):
            bsd_mod._build_entry_from_submission(
                entry_key="qwen-max",
                meta=meta_map,
                sub=forged_sub,
                is_full_ctx=False,
                dn_v=-250.7,
                bal_v=726.3,
            )

    # Verify build_leaderboard_entry rejects done > opp on D3 item and forged profile tokens
    from spof_bench.benchmark_pack import BenchmarkPack
    from spof_bench.verify_replay import verify_and_replay_eval

    pack = BenchmarkPack.load(
        REPO_ROOT / "artifacts" / "forkbench_core_v0.7.json", verify=True
    )
    summary = verify_and_replay_eval("core", sub_src, strict_submission=True)
    forged_d3_sub = copy.deepcopy(sub_base)
    d3_item = next(it for it in forged_d3_sub["items"] if it.get("tier") == "D3")
    d3_item["d3_belief_revision"] = {
        "d3_reprobe_opp": 1,
        "d3_reprobe_done": 5,
        "d3_nb_revision_opp": 1,
        "d3_nb_revision_done": 0,
    }
    with pytest.raises(ValueError, match="d3_reprobe|d3_belief_revision"):
        mod.build_leaderboard_entry(
            replayed_items=summary.replayed_items,
            raw_items=forged_d3_sub["items"],
            pack=pack,
            run_meta=forged_d3_sub["run_metadata"],
            profile=forged_d3_sub["profile"],
            max_diff=summary.max_diff,
            offline_baselines=lb["offline_baselines"],
            key="qwen-max-forged",
            label="Forged",
            family="Test",
            edition="llm",
            color="#60a5fa",
            tag="",
            tag_zh="",
            summary="",
            summary_zh="",
            non_reasoning=True,
        )

    forged_tok_sub = copy.deepcopy(sub_base)
    for it in forged_tok_sub["items"]:
        it.pop("usage", None)
    forged_tok_sub["profile"]["axis6_prompt_tokens"] = 1000
    forged_tok_sub["profile"]["axis6_cached_prompt_tokens"] = 0
    forged_tok_sub["profile"]["axis6_total_tokens"] = 0
    with pytest.raises(ValueError, match="token|axis6_"):
        mod.build_leaderboard_entry(
            replayed_items=summary.replayed_items,
            raw_items=forged_tok_sub["items"],
            pack=pack,
            run_meta=forged_tok_sub["run_metadata"],
            profile=forged_tok_sub["profile"],
            max_diff=summary.max_diff,
            offline_baselines=lb["offline_baselines"],
            key="qwen-max-forged-tok",
            label="Forged Tok",
            family="Test",
            edition="llm",
            color="#60a5fa",
            tag="",
            tag_zh="",
            summary="",
            summary_zh="",
            non_reasoning=True,
        )


def test_ingest_full_context_mismatch_spoof_rejection_and_verify_contract(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """L1 #4: fail fast on --full-context mismatch, reject zero-probe spoofs without --full-context, and pass allow_full_context=True when supported."""
    import copy
    import io
    import sys
    from contextlib import redirect_stdout

    # 1. Passing --full-context for matched-budget LLM or interactive DM must fail fast
    for sub_path, edition in (
        (GEMINI_SUBMISSION, "llm"),
        (CLEF2_SUBMISSION, "decision_model"),
    ):
        proc = subprocess.run(
            [
                sys.executable,
                str(INGEST_SCRIPT),
                "--submission",
                str(sub_path),
                "--leaderboard",
                str(LEADERBOARD_JSON),
                "--key",
                "mismatch-fc-test",
                "--label",
                "Mismatch FC",
                "--family",
                "Test",
                "--edition",
                edition,
                "--full-context",
                "--dry-run",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode != 0
        assert "{" not in proc.stdout
        assert "--full-context" in proc.stderr

    # 2. Zero-probe spoof with full_context_ablation=False must be rejected without --full-context
    spoof = copy.deepcopy(
        json.loads(CLEF2_FULLCTX_SUBMISSION.read_text(encoding="utf-8"))
    )
    spoof["run_metadata"]["full_context_ablation"] = False
    spoof_path = tmp_path / "spoof_zero_probe.submission.json"
    spoof_path.write_text(json.dumps(spoof), encoding="utf-8")

    proc_spoof_reject = subprocess.run(
        [
            sys.executable,
            str(INGEST_SCRIPT),
            "--submission",
            str(spoof_path),
            "--leaderboard",
            str(LEADERBOARD_JSON),
            "--key",
            "spoof-dm",
            "--label",
            "Spoof DM",
            "--family",
            "Test",
            "--edition",
            "decision_model",
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_spoof_reject.returncode != 0
    assert "{" not in proc_spoof_reject.stdout
    assert (
        "full-context" in proc_spoof_reject.stderr.lower()
        or "full_context" in proc_spoof_reject.stderr.lower()
    )

    # 3. Verify allow_full_context=True contract with verify_and_replay_eval when supported
    # and verify ingest_submission.py's own full-context guard rejects even if verifier passes
    mod = _load_ingest_module()
    real_verify = mod.verify_and_replay_eval
    recorded_calls: list[dict[str, Any]] = []

    def _stub_verify(
        pack_spec: str | Path,
        eval_path: str | Path,
        *,
        tol: float = 1e-4,
        require_group: str | None = None,
        strict_submission: bool = False,
        skip_privacy_scan: bool = False,
        allow_full_context: bool = False,
    ) -> Any:
        recorded_calls.append({"allow_full_context": allow_full_context})
        verify_kwargs: dict[str, Any] = {
            "tol": tol,
            "require_group": require_group,
            "strict_submission": strict_submission,
            "skip_privacy_scan": skip_privacy_scan,
        }
        import inspect

        if "allow_full_context" in inspect.signature(real_verify).parameters:
            verify_kwargs["allow_full_context"] = True
        return real_verify(pack_spec, eval_path, **verify_kwargs)

    monkeypatch.setattr(mod, "verify_and_replay_eval", _stub_verify)

    # Even if verifier allows a full-context run, ingest_submission.py itself must reject without --full-context
    from contextlib import redirect_stderr

    err_buf = io.StringIO()
    with redirect_stderr(err_buf), pytest.raises(SystemExit) as fc_exc:
        mod.main(
            [
                "--submission",
                str(spoof_path),
                "--leaderboard",
                str(LEADERBOARD_JSON),
                "--key",
                "spoof-dm",
                "--label",
                "Spoof DM",
                "--family",
                "Test",
                "--edition",
                "decision_model",
                "--dry-run",
            ]
        )
    assert fc_exc.value.code != 0
    assert "v07_fullctx_models" in err_buf.getvalue()
    assert "--full-context" in err_buf.getvalue()
    assert recorded_calls[-1]["allow_full_context"] is False

    buf = io.StringIO()
    with redirect_stdout(buf):
        mod.main(
            [
                "--submission",
                str(CLEF2_FULLCTX_SUBMISSION),
                "--leaderboard",
                str(LEADERBOARD_JSON),
                "--key",
                "clef-2-dm-fc",
                "--label",
                "Clef 2",
                "--family",
                "Cloudflare Clef",
                "--edition",
                "decision_model",
                "--full-context",
                "--dry-run",
            ]
        )
    assert recorded_calls[-1]["allow_full_context"] is True

    buf_int = io.StringIO()
    with redirect_stdout(buf_int):
        mod.main(
            [
                "--submission",
                str(CLEF2_SUBMISSION),
                "--leaderboard",
                str(LEADERBOARD_JSON),
                "--key",
                "clef-2-dm",
                "--label",
                "Clef 2",
                "--family",
                "Cloudflare Clef",
                "--edition",
                "decision_model",
                "--dry-run",
            ]
        )
    assert recorded_calls[-1]["allow_full_context"] is False


def test_shared_leaderboard_metrics_parity_price_out_and_validation() -> None:
    """L5 #3(a): shared scripts/leaderboard_metrics.py matches results/leaderboard_v0.7.json on all 34 submissions and supports price_out_per_m."""
    import copy

    lm_spec = importlib.util.spec_from_file_location(
        "leaderboard_metrics_test", REPO_ROOT / "scripts" / "leaderboard_metrics.py"
    )
    assert lm_spec is not None and lm_spec.loader is not None
    lm = importlib.util.module_from_spec(lm_spec)
    lm_spec.loader.exec_module(lm)

    lb = json.loads(LEADERBOARD_JSON.read_text(encoding="utf-8"))
    reg = json.loads(
        (REPO_ROOT / "results" / "model_registry.json").read_text(encoding="utf-8")
    )
    pack_aud = json.loads(
        (REPO_ROOT / "artifacts" / "v07_pack_audit.json").read_text(encoding="utf-8")
    )
    lad = pack_aud["core_base64_sanity_ladder"]
    dn_v = float(lad["do_nothing"]["base_delta_v_mean"])
    bal_v = float(lad["balanced_ref"]["base_delta_v_mean"])

    primary_ref = {m["key"]: m for m in lb["v07_models"]}
    fullctx_ref = {m["key"]: m for m in lb["v07_fullctx_models"]}

    for key, meta in reg["models"].items():
        sub = json.loads(
            (REPO_ROOT / meta["submission_file"]).read_text(encoding="utf-8")
        )
        entry = lm.build_entry_from_submission(
            entry_key=key,
            meta=meta,
            sub=sub,
            is_full_ctx=False,
            dn_v=dn_v,
            bal_v=bal_v,
        )
        fc_rel = meta.get("fullctx_submission_file")
        if fc_rel:
            fc_sub = json.loads((REPO_ROOT / fc_rel).read_text(encoding="utf-8"))
            fc_key = f"{key}-fc"
            fc_entry = lm.build_entry_from_submission(
                entry_key=fc_key,
                meta=meta,
                sub=fc_sub,
                is_full_ctx=True,
                dn_v=dn_v,
                bal_v=bal_v,
            )
            rent = lm.compute_paired_info_rent(
                interactive_items=sub["items"],
                fullctx_items=fc_sub["items"],
                interactive_base_delta_v=float(entry["base_delta_v"]),
                fullctx_entry=fc_entry,
            )
            assert rent is not None
            entry.update(rent)
            fc_entry.update(rent)
            assert fc_entry == fullctx_ref[fc_key], f"Mismatch for {fc_key}"
        assert entry == primary_ref[key], f"Mismatch for {key}"

    # Verify ingest_submission.py dry-run preserves canonical Option (a) metrics on gemini-4-neon
    gem_dry = _run_ingest_dry(GEMINI_SUBMISSION, extra_args=["--color", "#f472b6"])
    assert (
        gem_dry["trap_sel_plain"]
        == primary_ref["gemini-4-neon"]["trap_sel_plain"]
        == 58.0
    )

    # Verify optional price_out_per_m works cleanly when present and leaves existing entries unchanged
    clef_meta = copy.deepcopy(reg["models"]["clef-2-dm"])
    clef_sub = json.loads(CLEF2_SUBMISSION.read_text(encoding="utf-8"))
    base_entry = lm.build_entry_from_submission(
        entry_key="clef-2-dm",
        meta=clef_meta,
        sub=clef_sub,
        is_full_ctx=False,
        dn_v=dn_v,
        bal_v=bal_v,
    )
    assert base_entry["est_usd"] == primary_ref["clef-2-dm"]["est_usd"]

    tot_prompt = sum(int(it["usage"]["prompt_tokens"]) for it in clef_sub["items"])
    tot_comp = sum(int(it["usage"]["completion_tokens"]) for it in clef_sub["items"])
    clef_meta_with_out = copy.deepcopy(clef_meta)
    clef_meta_with_out["price_out_per_m"] = 2.0
    out_entry = lm.build_entry_from_submission(
        entry_key="clef-2-dm",
        meta=clef_meta_with_out,
        sub=clef_sub,
        is_full_ctx=False,
        dn_v=dn_v,
        bal_v=bal_v,
    )
    expected_usd = round(
        tot_prompt * float(clef_meta_with_out["price_in_per_m"]) / 1e6
        + tot_comp * 2.0 / 1e6,
        2,
    )
    assert out_entry["est_usd"] == expected_usd

    # Verify shared validation rejects forged D3 counts even on submission-only path
    bad_d3_sub = copy.deepcopy(
        json.loads(
            (
                REPO_ROOT
                / "results"
                / "submissions"
                / "deepseek-v4.1-flash-1214.submission.json"
            ).read_text(encoding="utf-8")
        )
    )
    d3_it = next(it for it in bad_d3_sub["items"] if it.get("tier") == "D3")
    d3_it["d3_belief_revision"] = {
        "d3_reprobe_opp": 1,
        "d3_reprobe_done": 3,
        "d3_nb_revision_opp": 1,
        "d3_nb_revision_done": 0,
    }
    with pytest.raises(ValueError, match="d3_reprobe_done"):
        lm.build_entry_from_submission(
            entry_key="deepseek-v4.1-flash-1214",
            meta=reg["models"]["deepseek-v4.1-flash-1214"],
            sub=bad_d3_sub,
            is_full_ctx=False,
            dn_v=dn_v,
            bal_v=bal_v,
        )


def test_build_site_data_rebuild_replays_forbids_overwriting_benchmark_data(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """L5 #8: --rebuild-replays must never overwrite benchmark_data.json and dead legacy assembly is removed."""
    import copy

    bsd_path = REPO_ROOT / "scripts" / "build_site_data.py"
    bsd_spec = importlib.util.spec_from_file_location("build_site_data_l5_8", bsd_path)
    assert bsd_spec is not None and bsd_spec.loader is not None
    bsd_mod = importlib.util.module_from_spec(bsd_spec)
    bsd_spec.loader.exec_module(bsd_mod)

    # Dead duplicated legacy metric/assembly helpers must be gone
    import ast
    import inspect

    assert not hasattr(bsd_mod, "_compute_split_metrics")
    assert not hasattr(bsd_mod, "_compute_split_metrics_from_submission")
    rebuild_ast = ast.parse(
        inspect.getsource(bsd_mod._rebuild_replays_from_raw_artifacts)
    )
    fn_node = rebuild_ast.body[0]
    assert isinstance(fn_node, ast.FunctionDef)
    # Exclude the leading docstring node and inspect all executable string constants
    exec_body = (
        fn_node.body[1:] if isinstance(fn_node.body[0], ast.Expr) else fn_node.body
    )
    exec_strs = [
        node.value
        for stmt in exec_body
        for node in ast.walk(stmt)
        if isinstance(node, ast.Constant) and isinstance(node.value, str)
    ]
    assert not any(
        "benchmark_data.json" in s or "leaderboard_v0.7.json" in s for s in exec_strs
    )

    # Sentinel benchmark_data.json must remain untouched when --rebuild-replays runs
    out_dir = tmp_path / "site_data"
    out_dir.mkdir()
    sentinel_bench = out_dir / "benchmark_data.json"
    sentinel_payload = '{"sentinel": "authoritative_from_submissions"}\n'
    sentinel_bench.write_text(sentinel_payload, encoding="utf-8")

    def _stub_rebuild(
        *,
        out_dir: Path,
        registry_path: Path = Path("results/model_registry.json"),
        core_pack_path: Path = Path("artifacts/forkbench_core_v0.7.json"),
        artifacts_dir: Path = Path("artifacts"),
    ) -> tuple[Path, Path, list[Path], Path]:
        rep_p = out_dir / "replays_data.json"
        idx_p = out_dir / "replays_index.json"
        case_p = out_dir / "replays" / "CASE_001.json"
        play_p = out_dir / "play_challenge.json"
        case_p.parent.mkdir(parents=True, exist_ok=True)
        for p in (rep_p, idx_p, case_p, play_p):
            p.write_text("{}", encoding="utf-8")
        return rep_p, idx_p, [case_p], play_p

    monkeypatch.setattr(bsd_mod, "_rebuild_replays_from_raw_artifacts", _stub_rebuild)
    bsd_mod.main(["--rebuild-replays", "--out-dir", str(out_dir)])
    assert sentinel_bench.read_text(encoding="utf-8") == sentinel_payload
    assert (out_dir / "replays_data.json").is_file()
    assert (out_dir / "replays_index.json").is_file()
    assert (out_dir / "play_challenge.json").is_file()

    # Also verify build_benchmark_data_from_submissions rejects full-context models in primary registry['models']
    reg_data = copy.deepcopy(
        json.loads(
            (REPO_ROOT / "results" / "model_registry.json").read_text(encoding="utf-8")
        )
    )
    reg_data["models"]["clef-2-dm"]["is_full_context"] = True
    bad_reg_path = tmp_path / "bad_fc_reg.json"
    bad_reg_path.write_text(json.dumps(reg_data), encoding="utf-8")
    with pytest.raises(ValueError, match="Full-context model"):
        bsd_mod.build_benchmark_data_from_submissions(
            registry_path=bad_reg_path,
            repo_root=REPO_ROOT,
        )


def test_l8_3_ingest_outside_repo_submission_never_leaks_local_paths_into_registry(
    tmp_path: Path,
) -> None:
    """L8 #3: ingesting a submission outside CWD/repo root must never serialize raw local paths into model_registry.json."""
    from spof_bench.privacy import scan_json_file

    mod = _load_ingest_module()
    ext_sub = tmp_path / "external-clean.submission.json"
    shutil.copy2(GEMINI_SUBMISSION, ext_sub)

    tmp_lb = tmp_path / "leaderboard_v0.7.json"
    tmp_site = tmp_path / "benchmark_data.json"
    tmp_reg = tmp_path / "model_registry.json"
    shutil.copy2(LEADERBOARD_JSON, tmp_lb)
    shutil.copy2(REPO_ROOT / "results" / "model_registry.json", tmp_reg)

    mod.main(
        [
            "--submission",
            str(ext_sub),
            "--leaderboard",
            str(tmp_lb),
            "--site-data",
            str(tmp_site),
            "--registry",
            str(tmp_reg),
            "--key",
            "ext-path-safe-model",
            "--label",
            "External Path Safe Model",
            "--family",
            "Test Org",
            "--color",
            "#38bdf8",
        ]
    )

    reg = json.loads(tmp_reg.read_text(encoding="utf-8"))
    sub_file_entry = reg["models"]["ext-path-safe-model"]["submission_file"]
    assert sub_file_entry == "external-clean.submission.json"
    assert not Path(sub_file_entry).is_absolute()
    assert str(tmp_path) not in sub_file_entry
    assert "/Users/" not in sub_file_entry
    assert "/private/" not in sub_file_entry
    assert "/var/folders/" not in sub_file_entry
    assert scan_json_file(tmp_reg) == []

    # Direct helper checks: in-repo path stays repo-relative; unsafe/PII outside-repo name falls back to target_key
    in_repo_norm = mod._normalize_registry_submission_path(
        GEMINI_SUBMISSION, target_key="gemini-4-neon"
    )
    assert in_repo_norm == "results/submissions/gemini-4-neon.submission.json"

    pii_outside = mod._normalize_registry_submission_path(
        Path("/Users/alice/Downloads/alice@example.com.json"),
        target_key="safe-fallback-key",
    )
    assert pii_outside == "safe-fallback-key.submission.json"


def test_l9_5b_ingest_uses_replayed_items_closing_minimal_submission_trapsel_spoofing(
    tmp_path: Path,
) -> None:
    """L9 #5b: omitting standard action-count fields or drifting delta_v within tol=1e-4 in raw_items
    must NOT alter pairwise_choice_a TrapSel or paired info-rent metrics during ingestion."""
    import copy

    from spof_bench.replay_metrics import STANDARD_ITEM_ACTION_COUNT_FIELDS
    from spof_bench.verify_replay import verify_and_replay_eval

    mod = _load_ingest_module()

    # 1. Construct a minimal submission from gemini-4-neon by stripping ALL standard action-count fields
    #    and perturbing delta_v by +0.00004 (within tol=1e-4) so raw_items would zero-out TrapSel if used!
    raw_full = json.loads(GEMINI_SUBMISSION.read_text(encoding="utf-8"))
    minimal_sub = copy.deepcopy(raw_full)
    for item in minimal_sub["items"]:
        for field_name in STANDARD_ITEM_ACTION_COUNT_FIELDS:
            item.pop(field_name, None)
        item["delta_v"] = float(item["delta_v"]) + 0.00004
    minimal_path = tmp_path / "minimal_gemini.submission.json"
    minimal_path.write_text(json.dumps(minimal_sub), encoding="utf-8")

    # Confirm the minimal submission passes strict replay verification (the L9 #5b precondition)
    vres = verify_and_replay_eval("core", minimal_path, strict_submission=True)
    assert vres.returncode == 0
    assert all("n_true_dual_accepted" not in r for r in vres.raw_items)

    # Ingest both the full canonical submission and the minimal stripped submission under the same key
    lb_full = tmp_path / "lb_full.json"
    lb_min = tmp_path / "lb_min.json"
    shutil.copy2(LEADERBOARD_JSON, lb_full)
    shutil.copy2(LEADERBOARD_JSON, lb_min)

    common_flags = [
        "--key",
        "gemini-4-neon-minimal-check",
        "--label",
        "Gemini Minimal Check",
        "--family",
        "Google Gemini 4",
        "--color",
        "#f472b6",
    ]
    mod.main(
        [
            "--submission",
            str(GEMINI_SUBMISSION),
            "--leaderboard",
            str(lb_full),
            *common_flags,
        ]
    )
    mod.main(
        [
            "--submission",
            str(minimal_path),
            "--leaderboard",
            str(lb_min),
            *common_flags,
        ]
    )

    full_data = json.loads(lb_full.read_text(encoding="utf-8"))
    min_data = json.loads(lb_min.read_text(encoding="utf-8"))
    assert min_data["pairwise_choice_a"] == full_data["pairwise_choice_a"]

    # Confirm pairwise TrapSel diffs against peers are non-trivial and unspoofed (identical to gemini-4-neon)
    min_vs_qwen = next(
        r
        for r in min_data["pairwise_choice_a"]
        if set(r["pair_key"].split("__vs__"))
        == {"gemini-4-neon-minimal-check", "qwen-max"}
    )
    canon_vs_qwen = next(
        r
        for r in min_data["pairwise_choice_a"]
        if set(r["pair_key"].split("__vs__")) == {"gemini-4-neon", "qwen-max"}
    )
    assert abs(min_vs_qwen["trapsel_diff_pp"]) == abs(canon_vs_qwen["trapsel_diff_pp"])
    assert abs(min_vs_qwen["trapsel_diff_pp"]) > 10.0

    # 2. Paired DM info-rent also uses exact replayed delta_v rather than perturbed raw_items delta_v
    raw_clef = json.loads(CLEF2_SUBMISSION.read_text(encoding="utf-8"))
    perturbed_clef = copy.deepcopy(raw_clef)
    for item in perturbed_clef["items"]:
        for field_name in STANDARD_ITEM_ACTION_COUNT_FIELDS:
            item.pop(field_name, None)
        item["delta_v"] = float(item["delta_v"]) + 0.00004
    perturbed_clef_path = tmp_path / "perturbed_clef2.submission.json"
    perturbed_clef_path.write_text(json.dumps(perturbed_clef), encoding="utf-8")

    lb_dm = tmp_path / "lb_dm.json"
    shutil.copy2(LEADERBOARD_JSON, lb_dm)
    mod.main(
        [
            "--submission",
            str(perturbed_clef_path),
            "--leaderboard",
            str(lb_dm),
            "--key",
            "clef-2-dm",
            "--label",
            "Clef 2",
            "--family",
            "Cloudflare Clef",
            "--edition",
            "decision_model",
            "--color",
            "#06b6d4",
        ]
    )
    orig_lb = json.loads(LEADERBOARD_JSON.read_text(encoding="utf-8"))
    updated_dm_lb = json.loads(lb_dm.read_text(encoding="utf-8"))
    canon_clef = next(m for m in orig_lb["v07_models"] if m["key"] == "clef-2-dm")
    reingested_clef = next(
        m for m in updated_dm_lb["v07_models"] if m["key"] == "clef-2-dm"
    )
    for k in ("info_rent_dv", "info_rent_se", "info_rent_p"):
        assert reingested_clef[k] == canon_clef[k]
    assert updated_dm_lb["pairwise_choice_a"] == orig_lb["pairwise_choice_a"]
