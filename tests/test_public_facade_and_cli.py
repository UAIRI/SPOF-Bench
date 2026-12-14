"""Regression tests for the expanded spof_bench facade, unified versioning, CLI help, and doc/site alignment."""

from __future__ import annotations

import argparse
import json
import re
import sys
import tomllib
import warnings
from pathlib import Path

import pytest

import forkbench
import spof_bench
from forkbench.benchmark_pack import BenchmarkPack, resolve_pack_path
from forkbench.cli import build_parser as build_spof_bench_parser
from forkbench.cli import main as spof_bench_main
from forkbench.decision_model import build_cli_parser as build_spof_bench_dm_parser
from forkbench.decision_model import cli_main as spof_bench_dm_main
from forkbench.runner import BenchmarkRunner, MockPersonaBackend
from forkbench.verify_replay import build_parser as build_spof_bench_verify_parser
from forkbench.verify_replay import main as spof_bench_verify_main

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_spof_bench_exports_full_public_sdk_surface() -> None:
    """spof_bench must re-export core types/env, runner/backends, decision models, packs, verifier, and Inspect helpers."""
    required_symbols = {
        "__version__",
        # Core environment & types
        "ActionBundle",
        "AvailabilityBrokerEnv",
        "CandidateApplication",
        "CandidateDecision",
        "Contract",
        "DifficultyTier",
        "MaskedAuditRecord",
        "MigrationEvent",
        "NodeArchetype",
        "PendingBreach",
        "PeriodLog",
        "PerturbationType",
        "Posture",
        "RelayService",
        "ReviewerTier",
        "RunoffResult",
        "Snapshot",
        "WorldConfig",
        "WorldState",
        "compute_state_hash",
        "compute_true_min_cut",
        "evaluate_runoff",
        # Benchmark packs
        "BenchmarkPack",
        "ForkItem",
        "resolve_pack_path",
        # Runner & LLM backends
        "AnthropicBackend",
        "BenchmarkRunner",
        "GeminiBackend",
        "ItemRunResult",
        "LLMBackend",
        "LLMResponse",
        "MockPersonaBackend",
        "OpenAICompatibleBackend",
        "TokenUsage",
        "ToolCallRequest",
        # Decision models
        "ChoiceAnswer",
        "DecisionBatchResponse",
        "DecisionClient",
        "DecisionModelBackend",
        "MockDecisionClient",
        "OpenRouterDecisionsClient",
        "TypeSafeJevClient",
        # Replay verifier
        "extract_actions",
        "load_eval_payload",
        "verify_eval",
        # Inspect AI helpers
        "DEFAULT_CORE_PACK",
        "DEFAULT_MINI_PACK",
        "HAS_INSPECT_AI",
        "build_sample_records",
        "compute_pooled_inspect_metrics",
        "fork_item_from_dict",
        "fork_item_to_dict",
        "run_fork_item_async",
        "score_result_payload",
    }

    missing_attrs = [
        name for name in sorted(required_symbols) if not hasattr(spof_bench, name)
    ]
    assert not missing_attrs, (
        f"Missing public attributes on spof_bench: {missing_attrs}"
    )

    exported = set(spof_bench.__all__)
    missing_all = sorted(required_symbols - exported)
    assert not missing_all, f"Missing symbols in spof_bench.__all__: {missing_all}"

    # Verify every core forkbench.__all__ symbol is also exported from spof_bench
    missing_core = sorted(set(forkbench.__all__) - exported)
    assert not missing_core, (
        f"forkbench.__all__ symbols missing from spof_bench.__all__: {missing_core}"
    )


def test_unified_version_matches_pyproject_and_run_metadata() -> None:
    """pyproject.toml version, spof_bench.__version__, forkbench.__version__, and run_metadata must all match."""
    pyproject = tomllib.loads(
        (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    )
    expected_version = pyproject["project"]["version"]

    assert forkbench.__version__ == expected_version
    assert spof_bench.__version__ == expected_version

    pack = BenchmarkPack.load(resolve_pack_path("mini"), verify=True)
    pack.items = [it for it in pack.items if it.group == "base"][:1]
    report = BenchmarkRunner(
        MockPersonaBackend("frontier_multihop"), runoff_samples=50
    ).run_pack(pack)
    assert report["run_metadata"]["forkbench_version"] == expected_version


@pytest.mark.parametrize(
    ("entry_fn", "expected_prog"),
    [
        (spof_bench_main, "spof-bench"),
        (spof_bench_dm_main, "spof-bench-dm"),
        (spof_bench_verify_main, "spof-bench-verify"),
    ],
)
def test_cli_version_flag_outputs_package_version(
    entry_fn,
    expected_prog: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Every CLI entry point must support --version and print the unified package version."""
    with pytest.raises(SystemExit) as exc_info:
        entry_fn(["--version"])
    assert exc_info.value.code == 0
    captured = capsys.readouterr()
    output = (captured.out + captured.err).strip()
    assert spof_bench.__version__ in output
    assert expected_prog in output


@pytest.mark.parametrize(
    ("name", "parser_builder"),
    [
        ("spof-bench", build_spof_bench_parser),
        ("spof-bench-dm", build_spof_bench_dm_parser),
        ("spof-bench-verify", build_spof_bench_verify_parser),
    ],
)
def test_all_cli_flags_define_non_empty_help_text(name: str, parser_builder) -> None:
    """100% of registered CLI flags must define non-empty help text."""
    parser = parser_builder()
    missing_help: list[str] = []
    for action in parser._actions:
        if action.help is argparse.SUPPRESS:
            continue
        if not isinstance(action.help, str) or not action.help.strip():
            missing_help.append("/".join(action.option_strings) or action.dest)
    assert not missing_help, f"{name} has CLI flags without help text: {missing_help}"


def test_forkbench_eval_emits_deprecation_warning(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Invoking the legacy `forkbench-eval` script name must emit a DeprecationWarning pointing to `spof-bench`."""
    monkeypatch.setattr(sys, "argv", ["/usr/local/bin/forkbench-eval", "--version"])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", DeprecationWarning)
        with pytest.raises(SystemExit) as exc_info:
            spof_bench_main()
    assert exc_info.value.code == 0
    capsys.readouterr()
    dep_msgs = [
        str(w.message) for w in caught if issubclass(w.category, DeprecationWarning)
    ]
    assert any("spof-bench" in msg and "forkbench-eval" in msg for msg in dep_msgs), (
        f"Expected DeprecationWarning for forkbench-eval, got: {dep_msgs}"
    )


def test_docs_and_submit_html_align_on_commands_api_keys_and_submission_rules() -> None:
    """Onboarding docs, PR template, and site/submit.html (body + JSON-LD) must agree on tasks, verify export, and API keys."""
    required_env_vars = (
        "OPENAI_API_KEY",
        "OPENROUTER_API_KEY",
        "ANTHROPIC_API_KEY",
        "GEMINI_API_KEY",
        "TYPESAFE_API_KEY",
    )
    doc_paths = [
        REPO_ROOT / "README.md",
        REPO_ROOT / "README.zh-CN.md",
        REPO_ROOT / "README.ja.md",
        REPO_ROOT / "README.fr.md",
        REPO_ROOT / "docs" / "submission_guide.md",
        REPO_ROOT / "CONTRIBUTING.md",
        REPO_ROOT / ".github" / "PULL_REQUEST_TEMPLATE.md",
        REPO_ROOT / "site" / "submit.html",
    ]

    for path in doc_paths:
        text = path.read_text(encoding="utf-8")
        assert "spof_bench/spofbench_core_v07" in text, (
            f"{path.name} must promote spof_bench/spofbench_core_v07"
        )
        assert "spof-bench-verify" in text, (
            f"{path.name} must instruct spof-bench-verify"
        )
        assert "--export-submission" in text, (
            f"{path.name} must require --export-submission"
        )
        for env_var in required_env_vars:
            assert env_var in text, f"{path.name} must document {env_var}"

    # Verify site/submit.html JSON-LD HowTo block specifically
    submit_html = (REPO_ROOT / "site" / "submit.html").read_text(encoding="utf-8")
    ld_match = re.search(
        r'<script\s+type="application/ld\+json">\s*(\{.*?\})\s*</script>',
        submit_html,
        flags=re.DOTALL,
    )
    assert ld_match is not None, "site/submit.html must contain a JSON-LD script block"
    ld_data = json.loads(ld_match.group(1))
    assert ld_data["@type"] == "HowTo"
    steps_text = " ".join(step["text"] for step in ld_data["step"])
    assert "spof_bench/spofbench_mini_v07" in steps_text
    assert "spof_bench/spofbench_core_v07" in steps_text
    assert "spof-bench-verify" in steps_text
    assert "--export-submission" in steps_text
    assert "do not commit raw transcripts" in steps_text.lower()
    assert "scripts/verify_replay.py" not in steps_text
    assert "python -m forkbench.cli" not in steps_text

    # Verify PR template no longer references scripts/verify_replay.py
    pr_template = (REPO_ROOT / ".github" / "PULL_REQUEST_TEMPLATE.md").read_text(
        encoding="utf-8"
    )
    assert "scripts/verify_replay.py" not in pr_template
    assert "raw transcripts" in pr_template.lower()

    # Verify site/llms-full.txt promotes spof_bench/* Inspect tasks
    llms_full = (REPO_ROOT / "site" / "llms-full.txt").read_text(encoding="utf-8")
    assert "inspect eval spof_bench/spofbench_mini_v07" in llms_full
    assert "inspect eval spof_bench/spofbench_core_v07" in llms_full
    assert "inspect eval forkbench/" not in llms_full


def test_runner_user_agent_uses_spof_bench_version() -> None:
    """OpenAICompatibleBackend User-Agent must report spof-bench/<__version__>."""
    backend = spof_bench.OpenAICompatibleBackend(
        model_name="test-model",
        api_key="test-key",
        base_url="https://api.openai.com/v1",
    )
    headers = backend._build_auth_headers()
    assert headers["User-Agent"] == f"spof-bench/{spof_bench.__version__}"
