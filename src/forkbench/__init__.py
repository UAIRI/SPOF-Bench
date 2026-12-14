"""SPOF-Bench / ForkSLA Core Engine."""

import tomllib
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _pkg_version
from pathlib import Path

from .engine import AvailabilityBrokerEnv, compute_state_hash, compute_true_min_cut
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

__all__ = [
    "__version__",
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
]
