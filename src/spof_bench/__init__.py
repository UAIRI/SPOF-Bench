"""Canonical `spof_bench` package for SPOF-Bench (Simulated-Operations AI Benchmark)."""

from __future__ import annotations

import importlib
from importlib.metadata import PackageNotFoundError, version as _pkg_version
from pathlib import Path
import tomllib
from typing import Any


def _resolve_version() -> str:
    try:
        return _pkg_version("spof-bench")
    except PackageNotFoundError:  # pragma: no cover - source checkout without dist-info
        pyproject = Path(__file__).resolve().parents[2] / "pyproject.toml"
        if pyproject.is_file():
            data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
            ver = data.get("project", {}).get("version")
            if isinstance(ver, str) and ver.strip():
                return ver.strip()
        return "0.0.0+unknown"


__version__ = _resolve_version()

from .engine import (
    DEFAULT_PUBLIC_LEXICON,
    AvailabilityBrokerEnv,
    EntityLexicon,
    compute_state_hash,
    compute_true_min_cut,
    load_entity_lexicon,
)
from .runoff import evaluate_runoff
from .types import (
    ActionBundle,
    CandidateApplication,
    CandidateDecision,
    Contract,
    DifficultyTier,
    MaskedAuditRecord,
    MigrationEvent,
    NodeArchetype,
    PendingBreach,
    PeriodLog,
    PerturbationType,
    Posture,
    RelayService,
    ReviewerTier,
    RunoffResult,
    Snapshot,
    WorldConfig,
    WorldState,
)

# Lazily exported symbols from optional/CLI-capable submodules so `python -m spof_bench.<mod>`
# does not trigger runpy's "found in sys.modules prior to execution" RuntimeWarning.
_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    # Benchmark packs
    "BenchmarkPack": (".benchmark_pack", "BenchmarkPack"),
    "ForkItem": (".benchmark_pack", "ForkItem"),
    "audit_pack_design_integrity": (".benchmark_pack", "audit_pack_design_integrity"),
    "build_benchmark_pack": (".benchmark_pack", "build_benchmark_pack"),
    "build_core_stress_v072_pack": (".benchmark_pack", "build_core_stress_v072_pack"),
    "compute_full_pack_hash": (".benchmark_pack", "compute_full_pack_hash"),
    "resolve_pack_path": (".benchmark_pack", "resolve_pack_path"),
    # Runner & LLM backends
    "AnthropicBackend": (".runner", "AnthropicBackend"),
    "BenchmarkRunner": (".runner", "BenchmarkRunner"),
    "GeminiBackend": (".runner", "GeminiBackend"),
    "ItemRunResult": (".runner", "ItemRunResult"),
    "LLMBackend": (".runner", "LLMBackend"),
    "LLMResponse": (".runner", "LLMResponse"),
    "MockPersonaBackend": (".runner", "MockPersonaBackend"),
    "OpenAICompatibleBackend": (".runner", "OpenAICompatibleBackend"),
    "TokenUsage": (".runner", "TokenUsage"),
    "ToolCallRequest": (".runner", "ToolCallRequest"),
    "aggregate_causal_profile": (".runner", "aggregate_causal_profile"),
    "apply_holm_correction": (".runner", "apply_holm_correction"),
    "compare_behavioral_submetrics_clustered": (".runner", "compare_behavioral_submetrics_clustered"),
    "compare_models_paired": (".runner", "compare_models_paired"),
    # Decision model clients
    "ChoiceAnswer": (".decision_model", "ChoiceAnswer"),
    "DecisionBatchResponse": (".decision_model", "DecisionBatchResponse"),
    "DecisionClient": (".decision_model", "DecisionClient"),
    "DecisionModelBackend": (".decision_model", "DecisionModelBackend"),
    "MockDecisionClient": (".decision_model", "MockDecisionClient"),
    "OpenRouterDecisionsClient": (".decision_model", "OpenRouterDecisionsClient"),
    "TypeSafeJevClient": (".decision_model", "TypeSafeJevClient"),
    # Replay verifier
    "extract_actions": (".verify_replay", "extract_actions"),
    "load_eval_payload": (".verify_replay", "load_eval_payload"),
    "verify_eval": (".verify_replay", "verify_eval"),
    # Inspect AI helpers
    "DEFAULT_CORE_PACK": (".inspect_adapter", "DEFAULT_CORE_PACK"),
    "DEFAULT_MINI_PACK": (".inspect_adapter", "DEFAULT_MINI_PACK"),
    "HAS_INSPECT_AI": (".inspect_adapter", "HAS_INSPECT_AI"),
    "build_sample_records": (".inspect_adapter", "build_sample_records"),
    "compute_pooled_inspect_metrics": (".inspect_adapter", "compute_pooled_inspect_metrics"),
    "fork_item_from_dict": (".inspect_adapter", "fork_item_from_dict"),
    "fork_item_to_dict": (".inspect_adapter", "fork_item_to_dict"),
    "run_fork_item_async": (".inspect_adapter", "run_fork_item_async"),
    "score_result_payload": (".inspect_adapter", "score_result_payload"),
}

__all__ = [
    "__version__",
    # Core environment & types
    "DEFAULT_PUBLIC_LEXICON",
    "ActionBundle",
    "AvailabilityBrokerEnv",
    "CandidateApplication",
    "CandidateDecision",
    "Contract",
    "DifficultyTier",
    "EntityLexicon",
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
    "load_entity_lexicon",
    *_LAZY_EXPORTS.keys(),
]


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is not None:
        mod_name, attr_name = target
        mod = importlib.import_module(mod_name, __name__)
        val = getattr(mod, attr_name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
