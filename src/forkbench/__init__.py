"""SPOF-Bench / ForkSLA Core Engine."""

from importlib.metadata import PackageNotFoundError, version as _pkg_version

try:
    __version__ = _pkg_version("spof-bench")
except PackageNotFoundError:  # pragma: no cover - source checkout without dist-info
    __version__ = "0.7.1"

from .engine import AvailabilityBrokerEnv, compute_state_hash, compute_true_min_cut
from .runoff import evaluate_runoff
from .types import (
    ActionBundle,
    CandidateApplication,
    CandidateDecision,
    Contract,
    DifficultyTier,
    ExitedMaskedContract,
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
    "ActionBundle",
    "AvailabilityBrokerEnv",
    "CandidateApplication",
    "CandidateDecision",
    "Contract",
    "DifficultyTier",
    "ExitedMaskedContract",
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
]
