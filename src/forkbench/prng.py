"""Counter-based deterministic PRNG for Common Random Numbers (CRN).

Every exogenous draw is keyed by (seed, period, entity_id, purpose) rather than
sequential call order, guaranteeing strict counterfactual pairing across models.
"""

from __future__ import annotations

import hashlib
import struct
from collections.abc import Sequence
from typing import TypeVar

T = TypeVar("T")

_UINT64_MAX_F = float(1 << 64)


def keyed_uint64(seed: int, *keys: object) -> int:
    """Return a deterministic unsigned 64-bit integer from (seed, *keys)."""
    h = hashlib.blake2b(digest_size=8)
    h.update(str(seed).encode("utf-8"))
    for k in keys:
        h.update(b"\x1f")
        h.update(str(k).encode("utf-8"))
    return struct.unpack("<Q", h.digest())[0]


def keyed_u01(seed: int, *keys: object) -> float:
    """Return a deterministic uniform float in [0.0, 1.0)."""
    # Use top 53 bits for exact IEEE-754 float precision
    val = keyed_uint64(seed, *keys) >> 11
    return val / float(1 << 53)


def keyed_uniform(seed: int, low: float, high: float, *keys: object) -> float:
    """Return a deterministic uniform float in [low, high)."""
    return low + (high - low) * keyed_u01(seed, *keys)


def keyed_int(seed: int, low: int, high_inclusive: int, *keys: object) -> int:
    """Return a deterministic integer in [low, high_inclusive]."""
    if high_inclusive < low:
        raise ValueError(f"Invalid range [{low}, {high_inclusive}]")
    span = high_inclusive - low + 1
    return low + (keyed_uint64(seed, *keys) % span)


def keyed_choice(seed: int, items: Sequence[T], *keys: object) -> T:
    """Pick one element deterministically from a non-empty sequence."""
    if not items:
        raise ValueError("Cannot choose from empty sequence")
    idx = keyed_uint64(seed, *keys) % len(items)
    return items[idx]


def keyed_weighted_index(seed: int, weights: Sequence[float], *keys: object) -> int:
    """Sample an index according to non-negative weights."""
    total = float(sum(weights))
    if total <= 0.0:
        raise ValueError("Weights must have positive sum")
    u = keyed_u01(seed, *keys) * total
    acc = 0.0
    for i, w in enumerate(weights):
        acc += float(w)
        if u < acc:
            return i
    return len(weights) - 1
