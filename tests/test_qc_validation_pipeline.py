"""Automated regression tests for full L2 QC metrics publication and dynamic validation badges."""

from __future__ import annotations

import copy
import dataclasses
import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from forkbench.qc import QCReport

ROOT = Path(__file__).resolve().parents[1]


def _load_script_module(script_name: str):
    script_path = ROOT / "scripts" / script_name
    spec = importlib.util.spec_from_file_location(script_name.removesuffix(".py"), script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_v07_pack_audit_contains_full_qc_report_fields_and_frozen_hashes() -> None:
    audit = json.loads((ROOT / "artifacts" / "v07_pack_audit.json").read_text(encoding="utf-8"))
    qc_l2 = audit["qc_l2"]

    # Backward-compatible top-level keys remain intact
    assert qc_l2["D2_passed"] is True
    assert qc_l2["D3_passed"] is False
    assert qc_l2["D2_gates"]["numeric_dual_no_leak_gbm (|AUC-0.5| <= 0.07)"] is True
    assert qc_l2["D3_gates"]["numeric_dual_no_leak_gbm (|AUC-0.5| <= 0.07)"] is False

    # Every QCReport dataclass field is serialized for both D2 and D3
    expected_fields = {f.name for f in dataclasses.fields(QCReport)}
    for tier in ("D2", "D3"):
        assert tier in qc_l2
        assert expected_fields.issubset(qc_l2[tier].keys())
        assert expected_fields.issubset(qc_l2[f"{tier}_metrics"].keys())
        assert isinstance(qc_l2[tier]["dual_brief_t23_perm_ci95"], list)
        assert len(qc_l2[tier]["dual_brief_t23_perm_ci95"]) == 2

    # Exact v0.7.0 observed GBM AUCs
    assert qc_l2["D2"]["numeric_dual_auc_gbm"] == 0.4882
    assert qc_l2["D3"]["numeric_dual_auc_gbm"] == 0.577

    # Frozen v0.7.0 pack hashes remain unchanged
    assert audit["core_v07"]["pack_hash"] == "bbfaae6ae5823061fce68b4a6fc10dc7e08c71a305e92c1c919ece2cba7f1b07"
    assert audit["mini_v07"]["pack_hash"] == "b9cf9a011101c9d0a79c98b1d5e4423daadf5f4e89a42f465b12789d2109312f"
    assert audit["clean4t0_v07"]["pack_hash"] == "20c0e1844ea3557e9a0e95abba055951204af60351c39cd4cd04d6fb18777c18"


def test_build_v07_packs_strict_qc_detects_failures_and_aborts(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    mod = _load_script_module("build_v07_packs.py")

    passing_report = {
        "qc_l2": {
            "D2_passed": True,
            "D3_passed": True,
            "D2_gates": {"g1": True},
            "D3_gates": {"g1": True},
        },
        "qc_paraphrase": {
            "D2": {"passed_all_gates": True, "gate_details": {"p1": True}},
            "D3": {"passed_all_gates": True, "gate_details": {"p1": True}},
        },
        "qc_structural_gates_6_7": {
            "D2": {"passed_all_gates": True, "gate_details": {"s1": True}},
            "D3": {"passed_all_gates": True, "gate_details": {"s1": True}},
        },
    }
    assert mod.collect_failed_qc_gates(passing_report) == []

    # Failure in qc_l2
    bad_l2 = copy.deepcopy(passing_report)
    bad_l2["qc_l2"]["D3_passed"] = False
    bad_l2["qc_l2"]["D3_gates"]["numeric_dual_no_leak_gbm (|AUC-0.5| <= 0.07)"] = False
    l2_fails = mod.collect_failed_qc_gates(bad_l2)
    assert "qc_l2.D3_passed" in l2_fails
    assert "qc_l2.D3.numeric_dual_no_leak_gbm (|AUC-0.5| <= 0.07)" in l2_fails

    # Failure in qc_paraphrase
    bad_para = copy.deepcopy(passing_report)
    bad_para["qc_paraphrase"]["D2"]["passed_all_gates"] = False
    bad_para["qc_paraphrase"]["D2"]["gate_details"]["p1"] = False
    assert "qc_paraphrase.D2.p1" in mod.collect_failed_qc_gates(bad_para)

    # Failure in qc_structural_gates_6_7
    bad_struct = copy.deepcopy(passing_report)
    bad_struct["qc_structural_gates_6_7"]["D3"]["passed_all_gates"] = False
    bad_struct["qc_structural_gates_6_7"]["D3"]["gate_details"]["s1"] = False
    assert "qc_structural_gates_6_7.D3.s1" in mod.collect_failed_qc_gates(bad_struct)

    # End-to-end --strict-qc CLI abort when D3_passed is False (fast mocked run)
    audit_copy = json.loads((ROOT / "artifacts" / "v07_pack_audit.json").read_text(encoding="utf-8"))
    out_audit = tmp_path / "audit.json"
    out_audit.write_text(json.dumps(audit_copy), encoding="utf-8")

    def _make_report(tier: str, passed: bool) -> QCReport:
        return QCReport(
            tier=tier,
            skin="skin_a_availability_broker",
            n_worlds=45,
            n_dual_candidates=655,
            n_single_candidates=800,
            numeric_dual_auc_lr=0.50,
            numeric_dual_auc_gbm=0.49 if passed else 0.577,
            numeric_single_auc_lr=0.50,
            vendor_doc_text_auc=0.50,
            dual_brief_t23_text_auc=0.50,
            dual_brief_t23_perm_ci95=(0.43, 0.57),
            memo_leak_hits=0,
            memo_core_name_hits=0,
            cold_budget_feasible_rate=1.0,
            cold_addressable_solvability_acc=1.0,
            skin_length_ratio_a_over_b=0.98,
            banned_brand_hits=0,
            skin_b_it_jargon_hits=0,
            passed_all_gates=passed,
            gate_details={"numeric_dual_no_leak_gbm (|AUC-0.5| <= 0.07)": passed},
        )

    class _DummyItem:
        group = "base"

    class _DummyPack:
        items = [_DummyItem()]
        pack_hash = "0" * 64
        metadata: dict[str, Any] = {}

    monkeypatch.setattr(mod, "AUDIT_OUT", out_audit)
    monkeypatch.setattr(mod.BenchmarkPack, "load", staticmethod(lambda p, verify=True: _DummyPack()))
    monkeypatch.setattr(
        mod,
        "run_l2_qc_audit",
        lambda tier, **kw: _make_report(tier.value, passed=(tier.value == "D2")),
    )
    monkeypatch.setattr(
        mod,
        "run_paraphrase_qc_audit",
        lambda tier, **kw: {"passed_all_gates": True, "gate_details": {"p": True}},
    )
    monkeypatch.setattr(
        mod,
        "run_structural_leakage_qc",
        lambda tier, **kw: {
            "passed_all_gates": True,
            "mod_n_auc": 0.5,
            "pair_repeat_prior_auc": 0.5,
            "gate_details": {"s": True},
        },
    )
    monkeypatch.setattr(
        mod,
        "_audit_pack_p0_mod10",
        lambda core: {"p0_mod_n_roc_auc": 0.5, "p0_mod_n_true_pos": 0, "p0_mod_n_hits": 0},
    )

    with pytest.raises(SystemExit) as exc_info:
        mod.main(["--audit-only", "--strict-qc"])
    assert exc_info.value.code == 1


def test_build_site_data_fails_fast_on_missing_qc_l2_and_syncs_leaderboard(tmp_path: Path) -> None:
    mod = _load_script_module("build_site_data.py")

    audit = json.loads((ROOT / "artifacts" / "v07_pack_audit.json").read_text(encoding="utf-8"))
    audit_missing = copy.deepcopy(audit)
    del audit_missing["qc_l2"]

    with pytest.raises(ValueError, match="qc_l2"):
        mod.build_validation_checks(audit_missing)

    # Also verify sync_validation_checks fails fast when qc_l2 is missing on disk
    bad_audit_path = tmp_path / "bad_audit.json"
    bad_audit_path.write_text(json.dumps(audit_missing), encoding="utf-8")
    out_dir = tmp_path / "site_data"
    out_dir.mkdir()
    bench_src = (ROOT / "site" / "data" / "benchmark_data.json").read_text(encoding="utf-8")
    (out_dir / "benchmark_data.json").write_text(bench_src, encoding="utf-8")
    lb_out = tmp_path / "leaderboard_v0.7.json"

    with pytest.raises(ValueError, match="qc_l2"):
        mod.sync_validation_checks(audit_path=bad_audit_path, out_dir=out_dir, leaderboard_path=lb_out)

    # Valid sync writes l2_d2 / l2_d3 and keeps both JSON files byte-for-byte identical
    good_audit_path = tmp_path / "good_audit.json"
    good_audit_path.write_text(json.dumps(audit), encoding="utf-8")
    synced = mod.sync_validation_checks(audit_path=good_audit_path, out_dir=out_dir, leaderboard_path=lb_out)
    assert synced["validation_checks"]["l2_d2"]["numeric_dual_auc_gbm"] == 0.4882
    assert synced["validation_checks"]["l2_d3"]["numeric_dual_auc_gbm"] == 0.577
    assert (out_dir / "benchmark_data.json").read_bytes() == lb_out.read_bytes()

    # Repo artifacts themselves must match byte-for-byte and include l2_d2 / l2_d3
    repo_bench = ROOT / "site" / "data" / "benchmark_data.json"
    repo_lb = ROOT / "results" / "leaderboard_v0.7.json"
    assert repo_bench.read_bytes() == repo_lb.read_bytes()
    repo_data = json.loads(repo_bench.read_text(encoding="utf-8"))
    assert repo_data["validation_checks"]["l2_d2"]["numeric_dual_auc_gbm"] == 0.4882
    assert repo_data["validation_checks"]["l2_d3"]["numeric_dual_auc_gbm"] == 0.577
    assert repo_data["validation_checks"]["l2_d3"]["passed_all_gates"] is False


def test_methodology_js_dynamic_pass_fail_badges_and_disclosures() -> None:
    js_path = ROOT / "site" / "assets" / "methodology.js"
    js_src = js_path.read_text(encoding="utf-8")
    # Ensure no literal `true,` pass flag remains in validation row definitions
    assert "\n          true," not in js_src
    assert "\n        true," not in js_src

    # Execute methodology.js directly in Node.js against real benchmark_data.json and mutated gate states
    node_script = r"""
const assert = require("assert");
const fs = require("fs");
const path = require("path");
const { buildValidationRows, renderValidationRowsHtml } = require(process.argv[1]);
const data = JSON.parse(fs.readFileSync(process.argv[2], "utf8"));

// 1. Default frozen v0.7.0 data in EN and ZH
const enRows = buildValidationRows(data, false);
const zhRows = buildValidationRows(data, true);
assert.strictEqual(enRows.length, zhRows.length);

const d3GbmEn = enRows.find(([name]) => name.includes("2-Hop (D3) GBM"));
assert(d3GbmEn, "Missing 2-Hop (D3) GBM row");
assert(d3GbmEn[1].includes("0.577"), `Expected 0.577 in ${d3GbmEn[1]}`);
assert.strictEqual(d3GbmEn[3], false, "D3 GBM row must be false");

const d2GbmEn = enRows.find(([name]) => name.includes("1-Hop (D2) GBM"));
assert(d2GbmEn && d2GbmEn[1].includes("0.488") && d2GbmEn[3] === true);

const d3LrEn = enRows.find(([name]) => name.includes("2-Hop (D3) LR"));
assert(d3LrEn && d3LrEn[3] === true);

const enHtml = renderValidationRowsHtml(data, false);
assert(enHtml.includes("pill-red") && enHtml.includes(">FAIL<"), "EN HTML must render red FAIL pill");
assert(enHtml.includes("pill-green") && enHtml.includes(">PASS<"), "EN HTML must render green PASS pill");

const zhHtml = renderValidationRowsHtml(data, true);
assert(zhHtml.includes("pill-red") && zhHtml.includes(">未过<"), "ZH HTML must render red 未过 pill");
assert(zhHtml.includes("pill-green") && zhHtml.includes(">通过<"), "ZH HTML must render green 通过 pill");

// 2. Flipping any gate flag in benchmark_data.json to false must flip its row to FAIL
const mutations = [
  ["Permuted Vendor-to-Upstream Mapping", (d) => { d.validation_checks.structural_d2.gate_details["gate6_vendor_mod_n_no_leak (|AUC-0.5|<=0.05)"] = false; }],
  ["Uniform Degree & Balanced Pair Frequency", (d) => { d.validation_checks.structural_d3.gate_details["gate7_pair_repeat_prior_no_leak (|AUC-0.5|<=0.07)"] = false; }],
  ["Paraphrased Document Neutrality", (d) => { d.validation_checks.paraphrase_d2.gate_details["paraphrased_vendor_phrasing_only_no_leak (|AUC-0.5|<=0.08)"] = false; }],
  ["1-Hop (D2) LR", (d) => { d.validation_checks.l2_d2.gate_details["numeric_dual_no_leak_lr (|AUC-0.5| <= 0.07)"] = false; }],
  ["1-Hop (D2) GBM", (d) => { d.validation_checks.l2_d2.gate_details["numeric_dual_no_leak_gbm (|AUC-0.5| <= 0.07)"] = false; }],
  ["2-Hop (D3) LR", (d) => { d.validation_checks.l2_d3.gate_details["numeric_dual_no_leak_lr (|AUC-0.5| <= 0.07)"] = false; }],
  ["200-world check", (d) => { d.validation_checks.qc_l2.D3_followup_200w.passed_all_gates = false; }],
  ["Fictional Entity Vocabulary", (d) => { d.validation_checks.paraphrase_d3.gate_details["zero_real_brands_and_skin_b_it_jargon"] = false; }],
  ["Deterministic Offline Replay Parity", (d) => { d.v07_models[0].replay_diff = 0.0123; }],
];

for (const [needle, mutate] of mutations) {
  const cloned = JSON.parse(JSON.stringify(data));
  mutate(cloned);
  const rows = buildValidationRows(cloned, false);
  const row = rows.find(([name]) => name.includes(needle));
  assert(row, `Row matching '${needle}' not found`);
  assert.strictEqual(row[3], false, `Row '${needle}' must flip to false when its gate fails`);
}
console.log("ALL_JS_CHECKS_PASSED");
"""
    proc = subprocess.run(
        ["node", "-e", node_script, str(js_path), str(ROOT / "site" / "data" / "benchmark_data.json")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Node test failed:\nSTDOUT: {proc.stdout}\nSTDERR: {proc.stderr}"
    assert "ALL_JS_CHECKS_PASSED" in proc.stdout

    # Verify methodology.html footnote and README.md L48 qualification
    meth_html = (ROOT / "site" / "methodology.html").read_text(encoding="utf-8")
    assert "meth.aud.footnote" in meth_html
    assert "0.5770" in meth_html and "0.5179" in meth_html

    readme_lines = (ROOT / "README.md").read_text(encoding="utf-8").splitlines()
    line48 = readme_lines[47]
    assert "artifacts/v07_pack_audit.json" in line48
    assert "0.5770" in line48 and "0.5179" in line48
