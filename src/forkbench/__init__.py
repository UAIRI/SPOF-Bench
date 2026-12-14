"""SPOF-Bench / ForkSLA Core Engine."""

from importlib.metadata import PackageNotFoundError, version as _pkg_version

try:
    __version__ = _pkg_version("spof-bench")
except PackageNotFoundError:  # pragma: no cover - source checkout without dist-info
    __version__ = "0.7.2"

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
