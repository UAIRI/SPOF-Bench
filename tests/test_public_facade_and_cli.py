"""Regression tests for the expanded spof_bench facade, unified versioning, CLI help, and doc/site alignment."""

from __future__ import annotations

import argparse
import importlib
import json
import os
import re
import subprocess
import sys
import tomllib
import warnings
from pathlib import Path

import pytest

import spof_bench
from spof_bench.benchmark_pack import BenchmarkPack, resolve_pack_path
from spof_bench.cli import build_parser as build_spof_bench_parser
from spof_bench.cli import main as spof_bench_main
from spof_bench.decision_model import build_cli_parser as build_spof_bench_dm_parser
from spof_bench.decision_model import cli_main as spof_bench_dm_main
from spof_bench.privacy import build_parser as build_spof_bench_privacy_parser
from spof_bench.reporting import build_parser as build_spof_bench_report_parser
from spof_bench.reporting import main as spof_bench_report_main
from spof_bench.runner import BenchmarkRunner, MockPersonaBackend
from spof_bench.verify_replay import build_parser as build_spof_bench_verify_parser
from spof_bench.verify_replay import main as spof_bench_verify_main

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
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        import forkbench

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

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        import forkbench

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
        (spof_bench_report_main, "spof-bench-report"),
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


def _collect_missing_help(
    parser: argparse.ArgumentParser, *, prefix: str = ""
) -> list[str]:
    missing: list[str] = []
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            if action.help is not argparse.SUPPRESS and (
                not isinstance(action.help, str) or not action.help.strip()
            ):
                missing.append(f"{prefix}{action.dest}")
            for sub_name, sub_parser in action.choices.items():
                missing.extend(
                    _collect_missing_help(sub_parser, prefix=f"{prefix}{sub_name}:")
                )
            continue
        if action.help is argparse.SUPPRESS:
            continue
        if not isinstance(action.help, str) or not action.help.strip():
            label = "/".join(action.option_strings) or action.dest
            missing.append(f"{prefix}{label}")
    return missing


@pytest.mark.parametrize(
    ("name", "parser_builder"),
    [
        ("spof-bench", build_spof_bench_parser),
        ("spof-bench-dm", build_spof_bench_dm_parser),
        ("spof-bench-verify", build_spof_bench_verify_parser),
        ("spof-bench-privacy-check", build_spof_bench_privacy_parser),
        ("spof-bench-report", build_spof_bench_report_parser),
    ],
)
def test_all_cli_flags_define_non_empty_help_text(name: str, parser_builder) -> None:
    """100% of registered CLI flags (including subparsers) must define non-empty help text."""
    parser = parser_builder()
    missing_help = _collect_missing_help(parser)
    assert not missing_help, f"{name} has CLI flags without help text: {missing_help}"


def test_cli_help_groups_provider_annotations_examples_and_companions() -> None:
    """All CLI --help outputs must show grouped runner flags, provider annotations, examples, and companion commands."""
    expected_groups = (
        "Core Run:",
        "Pack and Filtering:",
        "Provider Transport and Auth:",
        "Model and Ablations:",
        "Output and Checkpointing:",
    )

    llm_help = build_spof_bench_parser().format_help()
    for heading in expected_groups:
        assert heading in llm_help, f"spof-bench --help missing group {heading!r}"
    assert "Examples:" in llm_help
    assert "Companion commands:" in llm_help
    for companion in (
        "spof-bench-dm",
        "spof-bench-verify",
        "spof-bench-report",
        "spof-bench-privacy-check",
    ):
        assert companion in llm_help
    # Verify provider-restricted annotations match cli_preflight.build_llm_backend rules
    # (collapse whitespace so terminal-width wrapping does not split bracketed tags)
    llm_help_flat = " ".join(llm_help.split())
    assert "[providers: anthropic, gemini]" in llm_help_flat
    assert "[providers: openai, gemini]" in llm_help_flat
    assert "[providers: openrouter, openai, anthropic]" in llm_help_flat
    assert "[providers: openrouter, openai]" in llm_help_flat
    assert "[providers: openrouter, openai, anthropic, gemini]" in llm_help_flat

    dm_help = build_spof_bench_dm_parser().format_help()
    for heading in expected_groups:
        assert heading in dm_help, f"spof-bench-dm --help missing group {heading!r}"
    assert "Examples:" in dm_help
    assert "Companion commands:" in dm_help
    for companion in (
        "spof-bench",
        "spof-bench-verify",
        "spof-bench-report",
        "spof-bench-privacy-check",
    ):
        assert companion in dm_help
    dm_help_flat = " ".join(dm_help.split())
    assert "[providers: openrouter, jev]" in dm_help_flat

    verify_help = build_spof_bench_verify_parser().format_help()
    assert "Examples:" in verify_help
    assert "Companion commands:" in verify_help
    for companion in (
        "spof-bench",
        "spof-bench-dm",
        "spof-bench-report",
        "spof-bench-privacy-check",
    ):
        assert companion in verify_help

    privacy_help = build_spof_bench_privacy_parser().format_help()
    assert "Examples:" in privacy_help
    assert "Companion commands:" in privacy_help
    for companion in (
        "spof-bench",
        "spof-bench-dm",
        "spof-bench-verify",
        "spof-bench-report",
    ):
        assert companion in privacy_help

    report_parser = build_spof_bench_report_parser()
    report_help = report_parser.format_help()
    assert "Examples:" in report_help
    assert "Companion commands:" in report_help
    for companion in (
        "spof-bench",
        "spof-bench-dm",
        "spof-bench-verify",
        "spof-bench-privacy-check",
    ):
        assert companion in report_help
    sub_action = next(
        a for a in report_parser._actions if isinstance(a, argparse._SubParsersAction)
    )
    assert set(sub_action.choices.keys()) == {"summary", "diff"}
    assert "(default: markdown)" in sub_action.choices["summary"].format_help()
    assert "(default: markdown)" in sub_action.choices["diff"].format_help()
    assert "(default: json)" in llm_help_flat
    assert "(default: json)" in dm_help_flat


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
        assert "--strict-submission" in text, (
            f"{path.name} must require --strict-submission"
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
    assert "--strict-submission" in steps_text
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


def test_resolve_pack_path_missing_error_lists_core_stress() -> None:
    """Missing-pack FileNotFoundError must list core_stress among valid --pack aliases."""
    from spof_bench.benchmark_pack import resolve_pack_path

    with pytest.raises(FileNotFoundError, match=r"core\|core_stress\|mini\|clean4t0"):
        resolve_pack_path("definitely_missing_pack_alias_xyz")


def test_runner_user_agent_uses_spof_bench_version() -> None:
    """OpenAICompatibleBackend User-Agent must report spof-bench/<__version__>."""
    backend = spof_bench.OpenAICompatibleBackend(
        model_name="test-model",
        api_key="test-key",
        base_url="https://api.openai.com/v1",
    )
    headers = backend._build_auth_headers()
    assert headers["User-Agent"] == f"spof-bench/{spof_bench.__version__}"


def test_legacy_forkbench_shim_emits_deprecation_and_preserves_identity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Legacy `forkbench` & submodule imports must emit DeprecationWarning and share exact identity with `spof_bench`."""
    import spof_bench.engine as spof_engine
    import spof_bench.inspect_adapter as spof_inspect
    import spof_bench.runner as spof_runner
    import spof_bench.verify_replay as spof_verify

    # Evict cached legacy shim modules so fresh imports re-trigger deprecation warnings cleanly
    saved_modules = {
        name: sys.modules.pop(name)
        for name in list(sys.modules)
        if name == "forkbench" or name.startswith("forkbench.")
    }
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", DeprecationWarning)
            fb_pkg = importlib.import_module("forkbench")
            fb_engine = importlib.import_module("forkbench.engine")
            fb_runner = importlib.import_module("forkbench.runner")
            fb_verify = importlib.import_module("forkbench.verify_replay")
            fb_inspect = importlib.import_module("forkbench.inspect_adapter")

        dep_msgs = [
            str(w.message) for w in caught if issubclass(w.category, DeprecationWarning)
        ]
        assert any("forkbench" in m and "spof_bench" in m for m in dep_msgs), (
            f"Expected package warning: {dep_msgs}"
        )
        assert any(
            "forkbench.engine" in m and "spof_bench.engine" in m for m in dep_msgs
        )
        assert any(
            "forkbench.runner" in m and "spof_bench.runner" in m for m in dep_msgs
        )
        assert any(
            "forkbench.verify_replay" in m and "spof_bench.verify_replay" in m
            for m in dep_msgs
        )
        assert any(
            "forkbench.inspect_adapter" in m and "spof_bench.inspect_adapter" in m
            for m in dep_msgs
        )

        # Exact module & class identity across canonical and legacy namespaces
        assert fb_engine is spof_engine
        assert fb_engine.AvailabilityBrokerEnv is spof_engine.AvailabilityBrokerEnv
        assert fb_runner is spof_runner
        assert fb_runner.BenchmarkRunner is spof_runner.BenchmarkRunner
        assert fb_verify is spof_verify
        assert fb_inspect.run_fork_item_async is spof_inspect.run_fork_item_async
        assert fb_pkg.AvailabilityBrokerEnv is spof_bench.AvailabilityBrokerEnv
        assert fb_pkg.BenchmarkRunner is spof_bench.BenchmarkRunner

        # Patching via legacy `forkbench.runner.*` string target must patch `spof_bench.runner.*`
        sentinel = lambda url: True  # noqa: E731
        monkeypatch.setattr("forkbench.runner._is_local_base_url", sentinel)
        assert spof_runner._is_local_base_url is sentinel
    finally:
        monkeypatch.undo()
        for name in list(sys.modules):
            if name == "forkbench" or name.startswith("forkbench."):
                sys.modules.pop(name, None)
        sys.modules.update(saved_modules)


@pytest.mark.parametrize(
    "module_name",
    [
        "forkbench.verify_replay",
        "forkbench.cli",
        "forkbench.privacy",
        "forkbench.decision_model",
    ],
)
def test_legacy_forkbench_python_m_cli_entrypoints_work(module_name: str) -> None:
    """`python -m forkbench.<cli_mod> --help` must exit 0 cleanly for backward compatibility."""
    env = dict(os.environ)
    src_dir = str(REPO_ROOT / "src")
    env["PYTHONPATH"] = (
        f"{src_dir}{os.pathsep}{env['PYTHONPATH']}"
        if env.get("PYTHONPATH")
        else src_dir
    )
    proc = subprocess.run(
        [sys.executable, "-m", module_name, "--help"],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert proc.returncode == 0, (
        f"{module_name} --help failed:\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    )
    assert "usage:" in proc.stdout.lower()


def test_runner_import_defers_scipy_stats_until_needed() -> None:
    """Importing spof_bench.runner must not eagerly import scipy.stats at CLI startup."""
    env = dict(os.environ)
    src_dir = str(REPO_ROOT / "src")
    env["PYTHONPATH"] = (
        f"{src_dir}{os.pathsep}{env['PYTHONPATH']}"
        if env.get("PYTHONPATH")
        else src_dir
    )
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, spof_bench.runner; "
                "assert 'scipy' not in sys.modules and 'scipy.stats' not in sys.modules, "
                "list(m for m in sys.modules if m.startswith('scipy'))"
            ),
        ],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert proc.returncode == 0, f"scipy eagerly imported:\n{proc.stderr}"


def test_item_run_result_and_token_usage_canonical_deserialization() -> None:
    """ItemRunResult.from_dict / TokenUsage.from_dict unify checkpoint & verifier deserialization."""
    from spof_bench.runner import ItemRunResult, TokenUsage

    legacy_rec = {
        "item_id": "ITEM_1",
        "checkpoint_id": "CKPT_1",
        "group": "base",
        "tier": "D2",
        "perturbation": "none",
        "fork_mode": "warm",
        "delta_v": 100.0,
        "do_nothing_delta_v": 0.0,
        "reference_delta_v": 200.0,
        "normalized_score": 0.5,
        "end_runoff_val": 500.0,
        "ruined": False,
        "masked_actions_count": 0,
        "audit_discoveries_count": 0,
        "early_exits_count": 0,
        "mitigations_count": 0,
        "probes_used": 2,
        "rejected_tool_calls": 0,
        "format_reprompts": 0,
        "usage": {
            "prompt_tokens": 100,
            "cached_prompt_tokens": 25,
            "completion_tokens": 50,
        },
        "n_fake_dual_accepted": 3,
    }
    res = BenchmarkRunner._result_from_dict(legacy_rec)
    assert isinstance(res, ItemRunResult)
    assert res.usage == TokenUsage(
        prompt_tokens=100, cached_prompt_tokens=25, completion_tokens=50
    )
    # Unified legacy fallback: missing n_fake_dual_plain_accepted defaults to n_fake_dual_accepted
    assert res.n_fake_dual_plain_accepted == 3
    assert res.fair_reference_delta_v == 200.0

    with pytest.raises(
        ValueError, match="cached_prompt_tokens=200 > prompt_tokens=100"
    ):
        TokenUsage.from_dict(
            {"prompt_tokens": 100, "cached_prompt_tokens": 200},
            strict=True,
            item_id="ITEM_1",
        )
