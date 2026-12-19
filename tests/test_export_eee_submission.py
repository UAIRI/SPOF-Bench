"""Regression tests for scripts/export_eee_submission.py (Every Eval Ever v0.3.0)."""

from __future__ import annotations

import importlib.util
import json
import re
import sys
from pathlib import Path
from types import ModuleType

REPO_ROOT = Path(__file__).resolve().parent.parent
UUID4_JSON_RE = re.compile(
    r"^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}\.json$"
)


def _load_exporter() -> ModuleType:
    mod_name = "export_eee_submission_under_test"
    spec = importlib.util.spec_from_file_location(
        mod_name, REPO_ROOT / "scripts" / "export_eee_submission.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = module
    spec.loader.exec_module(module)
    return module


def test_export_all_produces_valid_eee_v030_records(tmp_path: Path) -> None:
    mod = _load_exporter()
    out_data = tmp_path / "data"
    manifest = mod.export_all(
        repo_root=REPO_ROOT,
        registry_path=REPO_ROOT / "results" / "model_registry.json",
        leaderboard_path=REPO_ROOT / "results" / "leaderboard_v0.7.json",
        output_dir=out_data,
        source_ref="0123456789abcdef0123456789abcdef01234567",
        retrieved_timestamp="1797500000.000000",
        clean=True,
    )

    lb = json.loads(
        (REPO_ROOT / "results" / "leaderboard_v0.7.json").read_text(encoding="utf-8")
    )
    expected_primary = len(lb["v07_models"])
    expected_fullctx = len(lb["v07_fullctx_models"])
    expected_offline = len(lb["offline_baselines"])

    cov = manifest["coverage"]
    assert cov["primary_matched_budget_total"] == expected_primary
    assert cov["converted"] == expected_primary
    assert cov["failed"] == 0
    assert cov["excluded_full_context_ablations"] == expected_fullctx
    assert cov["excluded_non_llm_baselines"] == expected_offline

    json_files = sorted((out_data / "spof-bench").rglob("*.json"))
    assert len(json_files) == expected_primary

    # Ensure zero case-only directory collisions on case-insensitive filesystems.
    dev_dirs = [p.parent.parent.name for p in json_files]
    dev_by_lower: dict[str, set[str]] = {}
    for d in dev_dirs:
        dev_by_lower.setdefault(d.lower(), set()).add(d)
    assert all(len(spellings) == 1 for spellings in dev_by_lower.values()), dev_by_lower

    seen_eval_ids: set[str] = set()
    for path in json_files:
        assert UUID4_JSON_RE.fullmatch(path.name), path.name
        record = json.loads(path.read_text(encoding="utf-8"))
        assert record["schema_version"] == "0.3.0"
        assert record["evaluation_id"] not in seen_eval_ids
        seen_eval_ids.add(record["evaluation_id"])

        sm = record["source_metadata"]
        assert sm["source_type"] == "evaluation_run"
        assert sm["evaluator_relationship"] == "third_party"
        assert (
            sm["source_organization_name"]
            == "UAIRI (Universal Artificial Intelligence Research Institute, Inc.)"
        )
        assert sm["source_organization_url"] == "https://uairi.org/"
        assert (
            sm["source_organization_logo_url"]
            == "https://uairi.org/brand/uairi-lockup.png"
        )
        assert sm["additional_details"]["paper_doi"] == "10.5281/zenodo.25221039"
        assert (
            sm["additional_details"]["author"]
            == "Zidan Zhu (ORCID: 0009-0000-6891-574X)"
        )
        assert all(isinstance(v, str) for v in sm["additional_details"].values())

        mi = record["model_info"]
        mi_extra = mi["additional_details"]
        assert mi_extra["deployment_type"] == "externally_managed"
        assert mi_extra["model_availability"] in {"open_weights", "closed_weights"}
        assert all(isinstance(v, str) for v in mi_extra.values())
        expected_dev, expected_model = mi["id"].split("/", 1)
        assert path.parent.parent.name == expected_dev
        assert path.parent.name == expected_model

        results = record["evaluation_results"]
        assert len(results) == 7
        assert results[0]["metric_config"]["min_score"] == "-Infinity"
        assert results[0]["metric_config"]["max_score"] == "Infinity"
        assert results[0]["score_details"]["uncertainty"]["num_samples"] == 64
        ci = results[0]["score_details"]["uncertainty"]["confidence_interval"]
        assert ci["confidence_level"] == 0.95
        assert ci["lower"] < results[0]["score_details"]["score"] < ci["upper"]

        trapsel = results[1]
        assert trapsel["metric_config"]["min_score"] == -1.0
        assert trapsel["metric_config"]["max_score"] == 1.0
        assert -1.0 <= trapsel["score_details"]["score"] <= 1.0
        assert (
            trapsel["score_details"]["uncertainty"]["num_bootstrap_samples"] == 10_000
        )

        for rate_res in results[5:7]:
            assert rate_res["metric_config"]["min_score"] == 0.0
            assert rate_res["metric_config"]["max_score"] == 1.0
            assert 0.0 <= rate_res["score_details"]["score"] <= 1.0
