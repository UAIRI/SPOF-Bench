"""Deprecated compatibility shim for the canonical `spof_bench` package.

Import from `spof_bench` instead. Legacy `forkbench` aliases remain supported
through v0.7.x.
"""

from __future__ import annotations

from typing import Any
import warnings

import spof_bench as _spof_bench
from spof_bench import (
    DEFAULT_PUBLIC_LEXICON,
    ActionBundle,
    AvailabilityBrokerEnv,
    CandidateApplication,
    CandidateDecision,
    Contract,
    DifficultyTier,
    EntityLexicon,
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
    __version__,
    compute_state_hash,
    compute_true_min_cut,
    evaluate_runoff,
    load_entity_lexicon,
)

warnings.warn(
    "The `forkbench` package is deprecated; import from `spof_bench` instead. "
    "Legacy aliases remain supported through v0.7.x.",
    DeprecationWarning,
    stacklevel=2,
)

__all__ = [
    "__version__",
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
]


def __getattr__(name: str) -> Any:
    return getattr(_spof_bench, name)


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(dir(_spof_bench)))
