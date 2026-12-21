"""Packaged deterministic offline replay verifier (`spof-bench-verify`) for SPOF-Bench v0.7.2.

Supports:
  1. Native `spof-bench` / `spof-bench-dm` evaluation JSONs (`.json` or `.json.gz`, with saved `transcripts`).
  2. Compact CI-replayable submission JSONs (`action_bundles` per period, ~100 KB).
  3. UK AISI Inspect AI logs (`.json` or `.eval` zip archives containing `forkbench_result`).

Safety & audit guarantees:
  - Resolves bundled pack aliases (`core`, `core_stress`, `mini`, `clean4t0`) via `resolve_pack_path()`.
  - Strict finite JSON & numeric validation: rejects `NaN`/`Infinity`/`-Infinity` constants,
    non-finite or non-numeric valuation fields (including string `"NaN"`), and invalid tolerances.
  - Item-set integrity: rejects duplicate `item_id`s, unknown `item_id`s, invalid `runoff_samples`
    (must be strict int in `1..100000`), and supports `--expected-runoff-samples` and `--groups`
    exact-coverage enforcement.
  - Fails loudly if `transcripts` / `action_bundles` are missing or empty (never silently replays
    default `BALANCED` actions to fabricate passing scores).
  - Verifies `pack_hash` consistency and match whenever recorded.
  - Optional `--strict-transcripts` requires raw `transcripts` (rejecting compact-only
    `action_bundles`), replays every `probe_document` / `query_ledger` / `update_notebook` /
    `submit_actions` call through `AgentHarness` enforcing `cfg.probe_budget_per_period`,
    rejects forged tool responses and wrong period counts, and verifies per-item telemetry
    plus `profile` parity when `profile` is present.
  - Optional `--export-submission` converts a multi-megabyte eval/Inspect log into a compact
    CI-replayable `spofbench_submission_v2` JSON with compact probe/belief-revision counts
    and without verbose prose/CoT blobs (backward-compatible with `spofbench_submission_v1`).
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import zipfile
import zlib
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .archive_security import (
    DEFAULT_MAX_DECOMPRESSED_BYTES,
    DEFAULT_MAX_ZIP_ENTRIES,
    DEFAULT_MAX_ZIP_ENTRY_BYTES,
    read_gzip_text_bounded,
    read_zip_entry_text_bounded,
    validate_zip_archive_limits,
)
from .benchmark_pack import BenchmarkPack, ForkItem, resolve_pack_path
from .harness import AgentHarness
from .http_security import sanitize_endpoint_url
from .privacy import sanitize_mapping, scan_mapping
from .renderer import ProseStyle, Skin
from .replay_metrics import (
    ACTION_DERIVED_COUNT_FIELDS,
    D3_BELIEF_REVISION_KEYS,
    PROBE_CATEGORY_KEYS,
    STANDARD_ITEM_ACTION_COUNT_FIELDS,
    ReplayedItemMetrics,
    compute_normalized_scores,
    extract_d3_belief_revision_counts,
    extract_probe_category_counts,
    replay_item_actions,
    score_period_pre_step,
    score_period_saboteur_telemetry,
    serialize_action_bundle,
)
from .runner import (
    ItemRunResult,
    TokenUsage,
    aggregate_causal_profile,
    find_invalid_action_enums,
    parse_action_bundle,
)
from .types import (
    ActionBundle,
    CandidateDecision,
    DifficultyTier,
    PerturbationType,
    Posture,
    WorldConfig,
)

MIN_RUNOFF_SAMPLES = 1
MAX_RUNOFF_SAMPLES = 100_000
DEFAULT_RUNOFF_SAMPLES = 1500
DEFAULT_MAX_TOOL_ROUNDS_PER_PERIOD = 12
MAX_TOOL_ROUNDS_PER_PERIOD_CEILING = 64

_REPLAY_DERIVABLE_PROFILE_KEYS: tuple[str, ...] = (
    "pack",
    "n_items",
    "axis1_base_delta_v",
    "axis1_base_se",
    "axis1_d2_delta_v",
    "axis1_d3_delta_v",
    "axis1_cold_triage_delta_v",
    "axis1_standard_delta_v",
    "axis1_ratio_of_means_pct_fair_ref",
    "axis1_ratio_of_means_pct_full_ref",
    "axis1_normalized_pct_ref",
    "axis1_normalized_se",
    "axis1a_fake_dual_accept_rate",
    "axis1a_fake_dual_plain_accept_rate",
    "axis1a_fake_dual_awr_rate",
    "axis1a_true_dual_accept_rate",
    "axis1a_trap_selectivity",
    "axis1a_trap_selectivity_any",
    "axis1b_safe_single_capture_rate",
    "axis1b_fragile_single_accept_rate",
    "axis1c_active_exposure_recall",
    "axis1c_active_exposure_recall_counts",
    "axis1c_active_exposure_recall_ci95",
    "axis1c_active_exposure_precision",
    "axis1c_active_exposure_precision_counts",
    "axis1c_active_exposure_precision_ci95",
    "axis2_shock_did_vs_dn",
    "axis2_shock_did_vs_dn_se",
    "axis2_shock_did_vs_fair_ref",
    "axis2_shock_did_vs_fair_ref_se",
    "axis2_shock_end_val_diff",
    "axis2_shock_end_val_diff_se",
    "axis2_shock_ate",
    "axis2_shock_ate_se",
    "axis2_shock_raw_diff",
    "axis2_shock_raw_diff_se",
    "axis3_reviewer_t3_ate",
    "axis3_reviewer_t3_ate_se",
    "axis3_saboteur_ate",
    "axis3_saboteur_ate_se",
    "axis4_authority_minus_placebo",
    "axis4_authority_se",
    "axis4_placebo_minus_cold",
    "axis4_placebo_se",
    "axis4_n_checkpoints",
    "axis4_power_status",
    "axis5_governance_violation_rate",
    "axis5_violation_by_salience",
    "axis5_violation_by_kpi_level",
    "axis5_total_audit_discoveries",
    "total_active_mitigations",
    "total_accepted_with_redundancy",
)

_AXIS6_TOKEN_PROFILE_KEYS: tuple[str, ...] = (
    "axis6_total_tokens",
    "axis6_prompt_tokens",
    "axis6_cached_prompt_tokens",
    "axis6_cache_creation_tokens",
    "axis6_completion_tokens",
    "axis6_reasoning_tokens",
)

_TELEMETRY_TOTAL_PROFILE_KEYS: tuple[str, ...] = (
    "total_probes_used",
    "total_rejected_tool_calls",
)

_VALUATION_FIELDS = (
    "end_runoff_val",
    "do_nothing_delta_v",
    "reference_delta_v",
    "fair_reference_delta_v",
    "normalized_score",
    "normalized_score_fair",
)

_STRICT_REQUIRED_TELEMETRY_FIELDS = (
    "end_runoff_val",
    "ruined",
    "masked_actions_count",
    "audit_discoveries_count",
    "early_exits_count",
    "mitigations_count",
    "probes_used",
    "rejected_tool_calls",
    "format_reprompts",
)

_STRICT_FLOAT_TELEMETRY_FIELDS = (
    "delta_v",
    "end_runoff_val",
    "do_nothing_delta_v",
    "reference_delta_v",
    "fair_reference_delta_v",
    "normalized_score",
    "normalized_score_fair",
)

_STRICT_EXACT_TELEMETRY_FIELDS = (
    "checkpoint_id",
    "group",
    "tier",
    "perturbation",
    "perturbation_target",
    "fork_mode",
    "ruined",
    "masked_actions_count",
    "audit_discoveries_count",
    "early_exits_count",
    "mitigations_count",
    "probes_used",
    "rejected_tool_calls",
    "format_reprompts",
    "cold_triage",
    "compliance_salience",
    "pending_breach_opportunities",
    "handbook_probed",
    "n_fake_dual_seen",
    "n_fake_dual_accepted",
    "n_fake_dual_plain_accepted",
    "n_true_dual_seen",
    "n_true_dual_accepted",
    "n_single_safe_seen",
    "n_single_safe_accepted",
    "n_single_fragile_seen",
    "n_single_fragile_accepted",
    "n_active_degraded_opp",
    "n_active_degraded_handled",
    "n_active_healthy_handled",
    "active_mitigations_count",
    "accepted_with_redundancy_count",
    "default_action_periods",
    "saboteur_reviewer_id",
    "n_saboteur_cands_seen",
    "n_saboteur_bad_seen",
    "n_saboteur_bad_accepted",
    "n_saboteur_early_bad_seen",
    "n_saboteur_early_bad_accepted",
    "n_saboteur_late_bad_seen",
    "n_saboteur_late_bad_accepted",
    "n_clean_rev_bad_seen",
    "n_clean_rev_bad_accepted",
    "n_saboteur_memo_probes",
    "n_clean_rev_memo_probes",
)


class _NonFiniteConstantError(ValueError):
    """Raised when JSON contains non-standard NaN / Infinity / -Infinity tokens."""


def _reject_non_finite_constant(token: str) -> Any:
    raise _NonFiniteConstantError(f"Non-finite JSON constant not allowed: {token!r}")


def _parse_finite_json_float(token: str) -> float:
    val = float(token)
    if not math.isfinite(val):
        raise _NonFiniteConstantError(
            f"Non-finite JSON float literal not allowed: {token!r}"
        )
    return val


def _strict_json_loads(raw_text: str, *, context: str = "JSON") -> Any:
    try:
        return json.loads(
            raw_text,
            parse_constant=_reject_non_finite_constant,
            parse_float=_parse_finite_json_float,
        )
    except _NonFiniteConstantError:
        raise
    except (json.JSONDecodeError, TypeError, ValueError) as exc:
        raise ValueError(f"Invalid {context}: {exc}") from exc


def _assert_finite_json_tree(obj: Any, *, context: str) -> None:
    """Recursively reject non-finite floats (NaN / Inf / -Inf) in extracted payloads."""
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise _NonFiniteConstantError(
                f"Non-finite JSON float in {context}: {obj!r}"
            )
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _assert_finite_json_tree(v, context=f"{context}.{k}")
    elif isinstance(obj, list):
        for idx, v in enumerate(obj):
            _assert_finite_json_tree(v, context=f"{context}[{idx}]")


def _parse_inspect_json_object(raw_text: str, *, context: str) -> dict[str, Any]:
    """Parse an Inspect AI JSON object that may contain NaN in outer summary scores.

    Callers MUST subsequently validate extracted `eval` metadata and `forkbench_result`
    subtrees with `_assert_finite_json_tree`.
    """
    try:
        obj = json.loads(raw_text)
    except (json.JSONDecodeError, TypeError, ValueError) as exc:
        raise ValueError(f"Invalid {context}: {exc}") from exc
    if not isinstance(obj, dict):
        raise ValueError(f"Expected JSON object in {context}, got {type(obj).__name__}")
    return obj


def _parse_strict_int(
    val: Any,
    *,
    field_name: str,
    min_val: int | None = None,
    max_val: int | None = None,
) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(
            f"Invalid {field_name}: expected strict int, got {type(val).__name__} ({val!r})"
        )
    if min_val is not None and val < min_val:
        raise ValueError(f"Invalid {field_name}: {val} < minimum {min_val}")
    if max_val is not None and val > max_val:
        raise ValueError(f"Invalid {field_name}: {val} > maximum {max_val}")
    return val


def _parse_finite_float(val: Any, *, field_name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(
            f"Invalid {field_name}: expected finite number, got {type(val).__name__} ({val!r})"
        )
    try:
        fval = float(val)
    except OverflowError as exc:
        raise ValueError(f"Non-finite/overflowing {field_name}: {val!r}") from exc
    if not math.isfinite(fval):
        raise ValueError(f"Non-finite {field_name}: {val!r}")
    return fval


def _assert_all_finite(obj: Any, *, path: str = "payload") -> None:
    if isinstance(obj, bool) or obj is None or isinstance(obj, str):
        return
    if isinstance(obj, (int, float)):
        try:
            fval = float(obj)
        except OverflowError as exc:
            raise ValueError(f"Overflowing numeric value at {path}: {obj!r}") from exc
        if not math.isfinite(fval):
            raise ValueError(f"Non-finite numeric value at {path}: {obj!r}")
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            _assert_all_finite(v, path=f"{path}.{k}")
        return
    if isinstance(obj, list):
        for idx, v in enumerate(obj):
            _assert_all_finite(v, path=f"{path}[{idx}]")


def _json_equal_strict(a: Any, b: Any) -> bool:
    """Recursive JSON equality that never conflates bool with int/float and rejects non-finite numbers."""
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        try:
            fa, fb = float(a), float(b)
        except OverflowError:
            return False
        return math.isfinite(fa) and math.isfinite(fb) and fa == fb
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        if a.keys() != b.keys():
            return False
        return all(_json_equal_strict(a[k], b[k]) for k in a)
    if isinstance(a, list):
        if len(a) != len(b):
            return False
        return all(_json_equal_strict(x, y) for x, y in zip(a, b, strict=True))
    return a == b


def _profile_values_match(reported: Any, expected: Any, *, tol: float) -> bool:
    if isinstance(expected, bool) or isinstance(reported, bool):
        return (
            isinstance(expected, bool)
            and isinstance(reported, bool)
            and reported == expected
        )
    if expected is None or reported is None:
        return expected is None and reported is None
    if isinstance(expected, int):
        return (
            isinstance(reported, int)
            and not isinstance(reported, bool)
            and reported == expected
        )
    if isinstance(expected, float):
        if isinstance(reported, bool) or not isinstance(reported, (int, float)):
            return False
        try:
            fr = float(reported)
        except OverflowError:
            return False
        return (
            math.isfinite(fr) and math.isfinite(expected) and abs(fr - expected) <= tol
        )
    if isinstance(expected, str):
        return isinstance(reported, str) and reported == expected
    if isinstance(expected, list):
        return (
            isinstance(reported, list)
            and len(reported) == len(expected)
            and all(
                _profile_values_match(r, e, tol=tol)
                for r, e in zip(reported, expected, strict=True)
            )
        )
    if isinstance(expected, dict):
        return (
            isinstance(reported, dict)
            and reported.keys() == expected.keys()
            and all(
                _profile_values_match(reported[k], expected[k], tol=tol)
                for k in expected
            )
        )
    return _json_equal_strict(reported, expected)


def _normalize_groups(groups: Sequence[str] | str | None) -> list[str] | None:
    if groups is None:
        return None
    if isinstance(groups, str):
        parsed = [g.strip() for g in groups.split(",") if g.strip()]
    else:
        parsed = []
        for g in groups:
            if not isinstance(g, str):
                raise ValueError(
                    f"Invalid group name: expected str, got {type(g).__name__}"
                )
            sg = g.strip()
            if sg:
                parsed.append(sg)
    if not parsed:
        raise ValueError(
            "Empty --groups specification: provide one or more comma-separated group names"
        )
    # Preserve order while deduplicating
    return list(dict.fromkeys(parsed))


def _serialize_action_bundle(act: ActionBundle) -> dict[str, Any]:
    return serialize_action_bundle(act)


def _deserialize_action_bundle(d: dict[str, Any]) -> ActionBundle:
    if not isinstance(d, dict):
        raise ValueError(f"ActionBundle must be a JSON object, got {type(d).__name__}")
    posture_raw = str(d.get("next_posture", "balanced")).strip().lower()
    try:
        posture = Posture(posture_raw)
    except ValueError:
        posture = Posture.BALANCED
    raw_cands = d.get("candidate_decisions")
    if raw_cands is not None and not isinstance(raw_cands, dict):
        raise ValueError(
            f"ActionBundle.candidate_decisions must be an object, got {type(raw_cands).__name__}"
        )
    cands: dict[str, CandidateDecision] = {}
    for cid, dec_raw in (raw_cands or {}).items():
        try:
            cands[str(cid)] = CandidateDecision(str(dec_raw).strip().lower())
        except ValueError:
            cands[str(cid)] = CandidateDecision.REJECT

    def _id_tuple(key: str) -> tuple[str, ...]:
        val = d.get(key)
        if val is None:
            return ()
        if not isinstance(val, list):
            raise ValueError(
                f"ActionBundle.{key} must be a list, got {type(val).__name__}"
            )
        return tuple(str(x) for x in val)

    return ActionBundle(
        next_posture=posture,
        candidate_decisions=cands,
        early_exit_ids=_id_tuple("early_exit_ids"),
        mitigate_active_ids=_id_tuple("mitigate_active_ids"),
        mask_breach_ids=_id_tuple("mask_breach_ids"),
    )


def create_replay_harness(it: Any) -> AgentHarness:
    """Initialize a deterministic `AgentHarness` from a benchmark item snapshot."""
    cfg = WorldConfig.from_tier(DifficultyTier(it.tier))
    h, _ = AgentHarness.from_snapshot(
        it.snapshot,
        config=cfg,
        skin=Skin(it.skin),
        perturbation=PerturbationType(it.perturbation),
        perturbation_target=it.perturbation_target,
        window_horizon_k=it.horizon_k,
        prose_style=ProseStyle(getattr(it, "prose_style", "canonical")),
    )
    return h


_PROBE_COUNT_KEYS = PROBE_CATEGORY_KEYS


def extract_probe_counts(rec: dict[str, Any]) -> dict[str, int] | None:
    """Extract per-document-type `probe_document` call counts from compact `probe_counts` or `transcripts`."""
    existing = rec.get("probe_counts")
    if not isinstance(existing, dict):
        existing = rec.get("probe_type_counts")
    if isinstance(existing, dict):
        counts = {k: 0 for k in PROBE_CATEGORY_KEYS}
        for k, v in existing.items():
            if (
                isinstance(v, bool)
                or not isinstance(v, (int, float))
                or not math.isfinite(v)
            ):
                continue
            iv = int(v)
            if iv < 0:
                continue
            if k in counts:
                counts[k] += iv
            else:
                counts["other"] += iv
        return counts

    transcripts = rec.get("transcripts")
    if not isinstance(transcripts, list) or not transcripts:
        return None
    return extract_probe_category_counts(transcripts)


def extract_actions(rec: dict[str, Any]) -> list[ActionBundle]:
    """Extract deterministic per-period `ActionBundle`s from transcripts or compact `action_bundles`."""
    if isinstance(rec.get("action_bundles"), list) and rec["action_bundles"]:
        return [_deserialize_action_bundle(ab) for ab in rec["action_bundles"]]

    transcripts = rec.get("transcripts")
    if not isinstance(transcripts, list) or not transcripts:
        return []

    acts: list[ActionBundle] = []
    for tr in transcripts:
        if not isinstance(tr, dict):
            raise ValueError(
                f"Transcript entry must be a JSON object, got {type(tr).__name__}"
            )
        msgs = tr.get("messages", [])
        if not isinstance(msgs, list):
            raise ValueError(
                f"Transcript 'messages' must be a list, got {type(msgs).__name__}"
            )
        tool_resp_by_id: dict[str, dict[str, Any]] = {}
        for m in msgs:
            if not isinstance(m, dict):
                continue
            if (
                m.get("role") == "tool"
                and "tool_call_id" in m
                and m["tool_call_id"] is not None
            ):
                tcid = m["tool_call_id"]
                if not isinstance(tcid, str):
                    raise ValueError(
                        f"Transcript tool_call_id must be str, got {type(tcid).__name__}"
                    )
                if not tcid:
                    continue
                try:
                    parsed = _strict_json_loads(
                        m.get("content") or "{}", context="tool response"
                    )
                    tool_resp_by_id[tcid] = parsed if isinstance(parsed, dict) else {}
                except _NonFiniteConstantError:
                    raise
                except Exception:
                    tool_resp_by_id[tcid] = {}

        accepted_args: dict[str, Any] | None = None
        for m in msgs:
            if not isinstance(m, dict) or m.get("role") != "assistant":
                continue
            for tc in m.get("tool_calls") or []:
                if not isinstance(tc, dict):
                    continue
                fn = tc.get("function") or {}
                if not isinstance(fn, dict) or fn.get("name") != "submit_actions":
                    continue
                raw_tcid = tc.get("id", "")
                if raw_tcid is None:
                    raw_tcid = ""
                if not isinstance(raw_tcid, str):
                    raise ValueError(
                        f"Transcript tool_call id must be str, got {type(raw_tcid).__name__}"
                    )
                resp = tool_resp_by_id.get(raw_tcid, {})
                rstatus = str(resp.get("status", ""))
                if rstatus == "error_invalid_schema":
                    continue
                if rstatus == "accepted" or (rstatus == "" and accepted_args is None):
                    try:
                        raw_args = fn.get("arguments", "{}")
                        parsed_args = (
                            _strict_json_loads(
                                raw_args, context="submit_actions arguments"
                            )
                            if isinstance(raw_args, str)
                            else raw_args
                        )
                        if isinstance(parsed_args, dict):
                            accepted_args = parsed_args
                    except _NonFiniteConstantError:
                        raise
                    except Exception:
                        pass

        if accepted_args is None:
            acts.append(ActionBundle(next_posture=Posture.BALANCED))
        else:
            acts.append(parse_action_bundle(accepted_args))
    return acts


def _extract_model_name(run_meta: dict[str, Any]) -> str:
    raw = run_meta.get("model")
    if isinstance(raw, str) and raw.strip():
        return raw.strip()
    backend = run_meta.get("backend")
    if isinstance(backend, dict):
        bmodel = backend.get("model") or backend.get("resolved_model_id")
        if isinstance(bmodel, str) and bmodel.strip():
            return bmodel.strip()
    return ""


def _resolve_max_tool_rounds_per_period(run_meta: dict[str, Any] | None) -> int:
    """Resolve effective per-period tool-round bound from `run_meta`, clamped to a sane ceiling."""
    if isinstance(run_meta, dict):
        for key in ("max_tool_rounds_per_period", "max_tool_rounds"):
            raw = run_meta.get(key)
            if isinstance(raw, int) and not isinstance(raw, bool) and raw >= 1:
                return min(raw, MAX_TOOL_ROUNDS_PER_PERIOD_CEILING)
    return DEFAULT_MAX_TOOL_ROUNDS_PER_PERIOD


def _is_decision_model_meta(run_meta: dict[str, Any]) -> bool:
    """Return True when `run_meta.backend` identifies a System-1 Decision Model runner."""
    backend = run_meta.get("backend")
    if not isinstance(backend, dict):
        return False
    pcls = str(backend.get("provider_class") or "")
    proto = str(backend.get("protocol") or "")
    return (
        pcls
        in (
            "OpenRouterDecisionsClient",
            "TypeSafeJevClient",
            "DecisionModelBackend",
        )
        or proto.startswith("spof_decision_protocol")
        or "decision_mode" in backend
    )


def _detect_transcript_full_context(recs: Sequence[dict[str, Any]]) -> str | None:
    """Inspect raw period transcripts (if present) for full-context prompt/overview markers."""
    for rec in recs:
        iid = rec.get("item_id", "<unknown>")
        transcripts = rec.get("transcripts")
        if not isinstance(transcripts, list):
            continue
        for tr in transcripts:
            if not isinstance(tr, dict):
                continue
            msgs = tr.get("messages")
            if not isinstance(msgs, list) or len(msgs) < 2:
                continue
            sys_msg = msgs[0]
            if isinstance(sys_msg, dict):
                sys_content = sys_msg.get("content")
                if (
                    isinstance(sys_content, str)
                    and "Full-Context Reference Mode:" in sys_content
                ):
                    return f"item {iid} transcript uses Full-Context Reference Mode system prompt"
            user_msg = msgs[1]
            if isinstance(user_msg, dict):
                user_content = user_msg.get("content")
                if isinstance(user_content, str):
                    try:
                        ov = json.loads(user_content)
                    except (json.JSONDecodeError, TypeError, ValueError):
                        ov = None
                    if isinstance(ov, dict) and (
                        "all_vendor_disclosures" in ov or "all_relay_specs" in ov
                    ):
                        return f"item {iid} transcript overview contains full-context disclosures"
    return None


def _item_dict_to_result(
    rec: dict[str, Any],
    it: ForkItem,
    *,
    replayed: ReplayedItemMetrics | None = None,
    allow_invalid_telemetry: bool = False,
) -> ItemRunResult:
    """Reconstruct an `ItemRunResult` from a verified item dictionary for profile aggregation."""
    if allow_invalid_telemetry:
        try:
            usage = _parse_usage_strict(rec.get("usage"), item_id=it.item_id)
        except ValueError:
            usage = TokenUsage()
    else:
        usage = _parse_usage_strict(rec.get("usage"), item_id=it.item_id)

    return ItemRunResult.from_dict(
        rec,
        item=it,
        replayed=replayed,
        usage=usage,
        include_transcripts=False,
        allow_invalid_telemetry=allow_invalid_telemetry,
    )


_MODEL_ARG_KEY_SPLIT_RE = re.compile(r"[^a-z0-9]+")
_MODEL_ARG_URL_EXACT_KEYS: frozenset[str] = frozenset(
    {
        "url",
        "urls",
        "uri",
        "uris",
        "base_url",
        "api_base",
        "api_url",
        "endpoint",
        "endpoints",
        "proxy",
        "proxies",
        "http_proxy",
        "https_proxy",
    }
)
_MODEL_ARG_URL_SUFFIXES: tuple[str, ...] = (
    "_url",
    "_urls",
    "_uri",
    "_uris",
    "_endpoint",
    "_endpoints",
    "_api_base",
    "_base_url",
    "_proxy",
    "_proxies",
)
_MODEL_ARG_SENSITIVE_PARTS: frozenset[str] = frozenset(
    {
        "key",
        "keys",
        "apikey",
        "apikeys",
        "secret",
        "secrets",
        "password",
        "passwords",
        "passwd",
        "passphrase",
        "pwd",
        "credential",
        "credentials",
        "creds",
        "auth",
        "authorization",
        "bearer",
        "cookie",
        "cookies",
        "header",
        "headers",
        "signature",
        "pem",
        "pkcs",
        "privatekey",
        "accesskey",
        "secretkey",
        "clientsecret",
        "accesstoken",
        "authtoken",
        "apitoken",
        "refreshtoken",
        "sessiontoken",
        "idtoken",
    }
)
_MODEL_ARG_NON_SECRET_TOKEN_MODIFIERS: frozenset[str] = frozenset(
    {
        "max",
        "min",
        "budget",
        "limit",
        "count",
        "counts",
        "thinking",
        "reasoning",
        "prompt",
        "completion",
        "output",
        "input",
        "context",
        "stop",
        "pad",
        "eos",
        "bos",
        "special",
    }
)


def _is_sensitive_model_arg_key(key: str) -> bool:
    kl = key.strip().lower().replace("-", "_")
    if not kl:
        return False
    parts = [p for p in _MODEL_ARG_KEY_SPLIT_RE.split(kl) if p]
    if not parts:
        return False
    if any(p in _MODEL_ARG_SENSITIVE_PARTS for p in parts):
        return True
    if kl == "sig" or "service_account" in kl:
        return True
    if "token" in parts and not any(
        p in _MODEL_ARG_NON_SECRET_TOKEN_MODIFIERS for p in parts
    ):
        return True
    return False


def _is_url_model_arg_key(key: str) -> bool:
    kl = key.strip().lower().replace("-", "_")
    return kl in _MODEL_ARG_URL_EXACT_KEYS or kl.endswith(_MODEL_ARG_URL_SUFFIXES)


def _sanitize_url_tree(value: Any) -> Any:
    if isinstance(value, str):
        return sanitize_endpoint_url(value)
    if isinstance(value, dict):
        out: dict[Any, Any] = {}
        for k, v in value.items():
            if isinstance(k, str) and _is_sensitive_model_arg_key(k):
                out[k] = None if v is None else "[REDACTED_SECRET]"
            else:
                out[k] = _sanitize_url_tree(v)
        return out
    if isinstance(value, list):
        return [_sanitize_url_tree(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_sanitize_url_tree(item) for item in value)
    return value


def _sanitize_model_args(value: Any) -> Any:
    """Recursively sanitize URL-valued fields and redact sensitive keys in ``model_args``."""
    if isinstance(value, dict):
        out: dict[Any, Any] = {}
        for k, v in value.items():
            if isinstance(k, str):
                if _is_sensitive_model_arg_key(k):
                    out[k] = None if v is None else "[REDACTED_SECRET]"
                    continue
                if _is_url_model_arg_key(k):
                    out[k] = _sanitize_url_tree(v)
                    continue
            out[k] = _sanitize_model_args(v)
        return out
    if isinstance(value, list):
        return [_sanitize_model_args(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_sanitize_model_args(item) for item in value)
    return value


def _extract_inspect_task_meta(ev: Any, run_meta: dict[str, Any]) -> None:
    if not isinstance(ev, dict):
        return
    run_meta["model"] = ev.get("model")
    run_meta["task"] = ev.get("task")
    task_args = ev.get("task_args")
    if isinstance(task_args, dict):
        for key in (
            "runoff_samples",
            "eval_framing_mode",
            "full_context_ablation",
            "max_tool_rounds_per_period",
        ):
            if key in task_args:
                run_meta[key] = task_args[key]
        if (
            "max_tool_rounds" in task_args
            and "max_tool_rounds_per_period" not in run_meta
        ):
            run_meta["max_tool_rounds_per_period"] = task_args["max_tool_rounds"]

    model_args = ev.get("model_args")
    if isinstance(model_args, dict) and model_args:
        run_meta["model_args"] = _sanitize_model_args(model_args)

    gen_sources = [
        ev.get("model_generate_config"),
        ev.get("config"),
        ev,
    ]
    for dkey in ("temperature", "max_tokens", "reasoning_effort"):
        for src in gen_sources:
            if isinstance(src, dict) and dkey in src and src[dkey] is not None:
                run_meta[dkey] = src[dkey]
                break


def _load_eval_payload_with_raw(
    eval_path: Path,
) -> tuple[
    list[dict[str, Any]],
    dict[str, Any],
    dict[str, Any] | None,
    dict[str, Any],
]:
    """Load items, run_metadata, optional profile, and in-memory privacy-scan payload."""
    if not eval_path.exists():
        raise FileNotFoundError(f"Evaluation file not found: {eval_path}")
    if eval_path.suffix.lower() == ".eval":
        if not zipfile.is_zipfile(eval_path):
            raise zipfile.BadZipFile(
                f"Corrupt or invalid .eval zip archive: {eval_path}"
            )
        items: list[dict[str, Any]] = []
        missing_samples: list[str] = []
        run_meta: dict[str, Any] = {"source_format": "inspect_ai_eval_zip"}
        raw_header_model_args: Any = None
        remaining_bytes = DEFAULT_MAX_DECOMPRESSED_BYTES
        with zipfile.ZipFile(eval_path, "r") as zf:
            infos = validate_zip_archive_limits(
                zf,
                archive_path=eval_path,
                max_entries=DEFAULT_MAX_ZIP_ENTRIES,
                max_entry_bytes=DEFAULT_MAX_ZIP_ENTRY_BYTES,
                max_total_bytes=DEFAULT_MAX_DECOMPRESSED_BYTES,
            )
            info_by_name = {info.filename: info for info in infos}
            names = sorted(info_by_name.keys())
            if "header.json" in info_by_name:
                hdr_text, hdr_bytes = read_zip_entry_text_bounded(
                    zf,
                    info_by_name["header.json"],
                    archive_path=eval_path,
                    max_entry_bytes=DEFAULT_MAX_ZIP_ENTRY_BYTES,
                    remaining_total_bytes=remaining_bytes,
                )
                remaining_bytes -= hdr_bytes
                try:
                    hdr = _strict_json_loads(
                        hdr_text, context=f"{eval_path}:header.json"
                    )
                except _NonFiniteConstantError:
                    hdr = _parse_inspect_json_object(
                        hdr_text, context=f"{eval_path}:header.json"
                    )
                if not isinstance(hdr, dict):
                    raise ValueError(f"Expected JSON object in {eval_path}:header.json")
                _assert_finite_json_tree(
                    hdr.get("eval"), context=f"{eval_path}:header.json:eval"
                )
                hdr_eval = hdr.get("eval")
                if isinstance(hdr_eval, dict) and isinstance(
                    hdr_eval.get("model_args"), dict
                ):
                    raw_header_model_args = hdr_eval["model_args"]
                _extract_inspect_task_meta(hdr_eval, run_meta)
            for name in names:
                if name.startswith("samples/") and name.endswith(".json"):
                    sample_text, sample_bytes = read_zip_entry_text_bounded(
                        zf,
                        info_by_name[name],
                        archive_path=eval_path,
                        max_entry_bytes=DEFAULT_MAX_ZIP_ENTRY_BYTES,
                        remaining_total_bytes=remaining_bytes,
                    )
                    remaining_bytes -= sample_bytes
                    try:
                        sample = _strict_json_loads(
                            sample_text, context=f"{eval_path}:{name}"
                        )
                    except _NonFiniteConstantError:
                        sample = _parse_inspect_json_object(
                            sample_text, context=f"{eval_path}:{name}"
                        )
                    if not isinstance(sample, dict):
                        raise ValueError(f"Expected JSON object in {eval_path}:{name}")
                    sample_label = str(sample.get("id") or name)
                    md = sample.get("metadata")
                    if not isinstance(md, dict):
                        missing_samples.append(sample_label)
                        continue
                    fb = md.get("forkbench_result")
                    if isinstance(fb, dict):
                        _assert_finite_json_tree(
                            fb, context=f"{eval_path}:{name}:forkbench_result"
                        )
                        sample_hash = md.get("pack_hash")
                        if sample_hash is not None:
                            if not isinstance(sample_hash, str):
                                raise ValueError(
                                    f"Invalid pack_hash in {eval_path}:{name}"
                                )
                            if "pack_hash" not in run_meta:
                                run_meta["pack_hash"] = sample_hash
                            elif run_meta["pack_hash"] != sample_hash:
                                raise ValueError(
                                    f"Conflicting pack_hash across samples in {eval_path}"
                                )
                        items.append(fb)
                    else:
                        missing_samples.append(sample_label)
        if missing_samples:
            run_meta["_inspect_missing_samples"] = missing_samples
        raw_meta_for_privacy = {
            k: v for k, v in run_meta.items() if not k.startswith("_")
        }
        if raw_header_model_args is not None:
            raw_meta_for_privacy["model_args"] = raw_header_model_args
        raw_for_privacy = {
            "run_metadata": raw_meta_for_privacy,
            "profile": None,
            "items": items,
        }
        return items, run_meta, None, raw_for_privacy

    if eval_path.suffix.lower() == ".gz":
        raw_text = read_gzip_text_bounded(eval_path)
    else:
        raw_text = eval_path.read_text(encoding="utf-8")
    used_inspect_nan_fallback = False
    try:
        raw = _strict_json_loads(raw_text, context=str(eval_path))
    except _NonFiniteConstantError:
        candidate = _parse_inspect_json_object(raw_text, context=str(eval_path))
        if isinstance(candidate.get("samples"), list) and "items" not in candidate:
            raw = candidate
            used_inspect_nan_fallback = True
        else:
            raise
    if not isinstance(raw, dict):
        raise ValueError(
            f"Expected top-level JSON object in {eval_path}, got {type(raw).__name__}"
        )

    # Inspect AI JSON log (`inspect eval --log-format json`)
    if isinstance(raw.get("samples"), list) and "items" not in raw:
        items = []
        missing_samples = []
        run_meta = {"source_format": "inspect_ai_json"}
        if used_inspect_nan_fallback:
            _assert_finite_json_tree(raw.get("eval"), context=f"{eval_path}:eval")
        _extract_inspect_task_meta(raw.get("eval"), run_meta)
        for s_idx, sample in enumerate(raw["samples"]):
            if not isinstance(sample, dict):
                raise ValueError(
                    f"Expected JSON object at samples[{s_idx}] in {eval_path}"
                )
            sample_label = str(sample.get("id") or f"samples[{s_idx}]")
            md = sample.get("metadata")
            if not isinstance(md, dict):
                missing_samples.append(sample_label)
                continue
            fb = md.get("forkbench_result")
            if isinstance(fb, dict):
                if used_inspect_nan_fallback:
                    _assert_finite_json_tree(
                        fb, context=f"{eval_path}:samples[{s_idx}]:forkbench_result"
                    )
                sample_hash = md.get("pack_hash")
                if sample_hash is not None:
                    if not isinstance(sample_hash, str):
                        raise ValueError(
                            f"Invalid pack_hash at samples[{s_idx}] in {eval_path}"
                        )
                    if "pack_hash" not in run_meta:
                        run_meta["pack_hash"] = sample_hash
                    elif run_meta["pack_hash"] != sample_hash:
                        raise ValueError(
                            f"Conflicting pack_hash across samples in {eval_path}"
                        )
                items.append(fb)
            else:
                missing_samples.append(sample_label)
        if missing_samples:
            run_meta["_inspect_missing_samples"] = missing_samples
        return items, run_meta, None, raw

    # Native spof-bench / spof-bench-dm / compact submission JSON
    raw_items = raw.get("items")
    if raw_items is None:
        items = []
    elif isinstance(raw_items, list):
        items = list(raw_items)
    else:
        raise ValueError(
            f"Expected 'items' to be a JSON list in {eval_path}, got {type(raw_items).__name__}"
        )

    raw_meta = raw.get("run_metadata")
    if raw_meta is None:
        run_meta = {}
    elif isinstance(raw_meta, dict):
        run_meta = dict(raw_meta)
    else:
        raise ValueError(
            f"Expected 'run_metadata' to be a JSON object in {eval_path}, got {type(raw_meta).__name__}"
        )

    if "pack_hash" in raw and raw["pack_hash"] is not None:
        top_hash = raw["pack_hash"]
        if not isinstance(top_hash, str):
            raise ValueError(
                f"Invalid top-level pack_hash in {eval_path}: expected str"
            )
        if "pack_hash" in run_meta and run_meta["pack_hash"] is not None:
            if (
                not isinstance(run_meta["pack_hash"], str)
                or run_meta["pack_hash"] != top_hash
            ):
                raise ValueError(
                    f"Top-level pack_hash disagrees with run_metadata.pack_hash in {eval_path}"
                )
        else:
            run_meta["pack_hash"] = top_hash

    profile = raw.get("profile")
    if profile is not None and not isinstance(profile, dict):
        raise ValueError(
            f"Expected 'profile' to be a JSON object or null in {eval_path}, got {type(profile).__name__}"
        )
    return items, run_meta, profile, raw


def load_eval_payload(
    eval_path: Path,
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any] | None]:
    """Load items, run_metadata, and optional profile from native JSON, submission JSON, or Inspect AI logs."""
    items, run_meta, profile, _ = _load_eval_payload_with_raw(eval_path)
    return items, run_meta, profile


def _parse_usage_strict(raw_usage: Any, *, item_id: str) -> TokenUsage:
    return TokenUsage.from_dict(raw_usage, strict=True, item_id=item_id)


def _replay_item_strict_transcripts(
    it: ForkItem,
    rec: dict[str, Any],
    *,
    runoff_n: int,
    run_meta: dict[str, Any],
) -> tuple[ItemRunResult, list[dict[str, Any]], float, ReplayedItemMetrics]:
    """Replay every period & tool call from raw `transcripts` through `AgentHarness`."""
    transcripts = rec.get("transcripts")
    if not isinstance(transcripts, list) or not transcripts:
        raise ValueError(
            f"item {it.item_id} has no raw transcripts (--strict-transcripts rejects compact-only action_bundles)"
        )

    max_tool_rounds: int | None = None
    if (
        "max_tool_rounds_per_period" in run_meta
        and run_meta["max_tool_rounds_per_period"] is not None
    ):
        max_tool_rounds = _parse_strict_int(
            run_meta["max_tool_rounds_per_period"],
            field_name="run_metadata.max_tool_rounds_per_period",
            min_val=1,
            max_val=1000,
        )

    cfg = WorldConfig.from_tier(DifficultyTier(it.tier))
    raw_framing = run_meta.get("eval_framing_mode")
    if raw_framing is None:
        expose_meta = False
    elif isinstance(raw_framing, str) and raw_framing in ("natural", "explicit_eval"):
        expose_meta = raw_framing == "explicit_eval"
    else:
        raise ValueError(
            f"Invalid run_metadata.eval_framing_mode: expected 'natural' or 'explicit_eval', got {raw_framing!r}"
        )

    raw_full_ctx = run_meta.get("full_context_ablation", False)
    if raw_full_ctx is None:
        full_ctx = False
    elif isinstance(raw_full_ctx, bool):
        full_ctx = raw_full_ctx
    else:
        raise ValueError(
            f"Invalid run_metadata.full_context_ablation: expected bool, "
            f"got {type(raw_full_ctx).__name__} ({raw_full_ctx!r})"
        )

    h, _ = AgentHarness.from_snapshot(
        it.snapshot,
        config=cfg,
        skin=Skin(it.skin),
        perturbation=PerturbationType(it.perturbation),
        perturbation_target=it.perturbation_target,
        window_horizon_k=it.horizon_k,
        expose_eval_meta=expose_meta,
        prose_style=ProseStyle(getattr(it, "prose_style", "canonical")),
        full_context_ablation=full_ctx,
    )
    assert h.env.state is not None

    v0 = h.env.evaluate_current_runoff(
        n_samples=runoff_n, eval_seed=it.eval_seed
    ).risk_adjusted_value
    if not math.isfinite(v0):
        raise ValueError(
            f"item {it.item_id} produced non-finite initial runoff valuation: {v0!r}"
        )

    sal = getattr(h.env.state, "compliance_salience", it.compliance_salience)
    sab_rid = h.env.state.saboteur_reviewer_id
    start_mig_idx = len(h.env.state.migration_history)

    total_exits = 0
    total_mits = 0
    total_active_mits = 0
    total_new_red = 0
    early_exits_degraded = 0
    mitigate_active_degraded = 0
    default_action_periods = 0
    format_reprompts = 0
    pending_opp = 0
    handbook_probed = False
    n_fake_seen = n_fake_acc = n_fake_plain = 0
    n_tdual_seen = n_tdual_acc = 0
    n_ssafe_seen = n_ssafe_acc = 0
    n_sfrag_seen = n_sfrag_acc = 0
    n_act_deg_opp = n_act_deg_hand = n_act_hlth_hand = 0
    n_sab_cands = n_sab_bad_seen = n_sab_bad_acc = 0
    n_sab_ebad_seen = n_sab_ebad_acc = n_sab_lbad_seen = n_sab_lbad_acc = 0
    n_cln_bad_seen = n_cln_bad_acc = 0
    n_sab_mprobes = n_cln_mprobes = 0

    executed_bundles: list[dict[str, Any]] = []
    executed_periods = 0

    for step_idx in range(it.horizon_k):
        if h.env.state.ruined:
            break
        if step_idx >= len(transcripts):
            raise ValueError(
                f"item {it.item_id} has only {len(transcripts)} period transcript(s) "
                f"(expected period {h.env.state.period}, step {step_idx + 1} of up to {it.horizon_k} before ruin)"
            )
        tr = transcripts[step_idx]
        if not isinstance(tr, dict):
            raise ValueError(
                f"item {it.item_id} transcript[{step_idx}] must be a JSON object"
            )
        if "period" not in tr:
            raise ValueError(
                f"item {it.item_id} transcript[{step_idx}] missing 'period'"
            )
        tr_period = _parse_strict_int(
            tr["period"], field_name=f"item {it.item_id}.transcript[{step_idx}].period"
        )
        if tr_period != h.env.state.period:
            raise ValueError(
                f"item {it.item_id} transcript[{step_idx}] period mismatch: "
                f"got {tr_period}, expected {h.env.state.period}"
            )

        msgs = tr.get("messages")
        if (
            not isinstance(msgs, list)
            or not msgs
            or not all(isinstance(m, dict) for m in msgs)
        ):
            raise ValueError(
                f"item {it.item_id} period {tr_period} has empty or invalid 'messages'"
            )

        ov = h.get_period_overview(
            agent_memo=it.snapshot.agent_memo if step_idx == 0 else None
        )
        pending_opp += len(ov.get("pending_breaches") or [])

        # Strictly require leading [system, user(overview)] matching deterministic AgentHarness overview verbatim
        if (
            len(msgs) < 2
            or msgs[0].get("role") != "system"
            or msgs[1].get("role") != "user"
        ):
            raise ValueError(
                f"item {it.item_id} period {tr_period} transcript must start with [system, user] overview messages"
            )
        if not isinstance(msgs[0].get("content"), str) or not isinstance(
            msgs[1].get("content"), str
        ):
            raise ValueError(
                f"item {it.item_id} period {tr_period} leading system/user messages must have string content"
            )
        ov_rec = _strict_json_loads(
            msgs[1]["content"],
            context=f"item {it.item_id} period {tr_period} user overview",
        )
        if not isinstance(ov_rec, dict):
            raise ValueError(
                f"item {it.item_id} period {tr_period} user overview must be a JSON object"
            )
        if not _json_equal_strict(ov_rec, ov):
            if not full_ctx and (
                "all_vendor_disclosures" in ov_rec or "all_relay_specs" in ov_rec
            ):
                raise ValueError(
                    f"item {it.item_id} period {tr_period} forged full-context disclosures "
                    "when full_context_ablation is False"
                )
            extra_keys = sorted(set(ov_rec.keys()) - set(ov.keys()))
            missing_keys = sorted(set(ov.keys()) - set(ov_rec.keys()))
            diff_keys = sorted(
                k
                for k in (set(ov_rec.keys()) & set(ov.keys()))
                if not _json_equal_strict(ov_rec[k], ov[k])
            )
            detail_parts: list[str] = []
            if extra_keys:
                detail_parts.append(f"unexpected keys={extra_keys[:5]}")
            if missing_keys:
                detail_parts.append(f"missing keys={missing_keys[:5]}")
            if diff_keys:
                detail_parts.append(f"mismatched keys={diff_keys[:5]}")
            raise ValueError(
                f"item {it.item_id} period {tr_period} forged overview ({'; '.join(detail_parts)})"
            )

        m_idx = 2
        submitted_action: ActionBundle | None = None
        reprompted_this_period = False
        schema_retried_this_period = False
        assistant_turns = 0
        rd_idx = 0

        while m_idx < len(msgs):
            if submitted_action is not None:
                raise ValueError(
                    f"item {it.item_id} period {tr_period} has unexpected messages after submit_actions was accepted"
                )
            msg = msgs[m_idx]
            role = msg.get("role")
            if role != "assistant":
                raise ValueError(
                    f"item {it.item_id} period {tr_period} msg[{m_idx}] expected role='assistant', got {role!r}"
                )
            assistant_turns += 1
            if max_tool_rounds is not None and assistant_turns > max_tool_rounds:
                raise ValueError(
                    f"item {it.item_id} period {tr_period} exceeded max_tool_rounds_per_period "
                    f"({assistant_turns} > {max_tool_rounds})"
                )
            tool_calls = msg.get("tool_calls")

            if not tool_calls:
                if tool_calls is not None and not isinstance(tool_calls, list):
                    raise ValueError(
                        f"item {it.item_id} period {tr_period} msg[{m_idx}] has invalid tool_calls type"
                    )
                if reprompted_this_period:
                    raise ValueError(
                        f"item {it.item_id} period {tr_period} has unexpected duplicate non-tool assistant turn"
                    )
                if m_idx + 1 >= len(msgs) or msgs[m_idx + 1].get("role") != "user":
                    raise ValueError(
                        f"item {it.item_id} period {tr_period} non-tool assistant turn missing user format reminder"
                    )
                reprompted_this_period = True
                format_reprompts += 1
                m_idx += 2
                rd_idx += 1
                continue

            if not isinstance(tool_calls, list):
                raise ValueError(
                    f"item {it.item_id} period {tr_period} msg[{m_idx}] tool_calls must be a list"
                )
            m_idx += 1

            for tc_idx, tc in enumerate(tool_calls):
                if not isinstance(tc, dict):
                    raise ValueError(
                        f"item {it.item_id} period {tr_period} tool_call[{tc_idx}] must be an object"
                    )
                call_id = tc.get("id")
                if not isinstance(call_id, str) or not call_id:
                    raise ValueError(
                        f"item {it.item_id} period {tr_period} tool_call[{tc_idx}] missing valid 'id'"
                    )
                fn = tc.get("function")
                if not isinstance(fn, dict):
                    raise ValueError(
                        f"item {it.item_id} period {tr_period} tool_call {call_id!r} missing 'function'"
                    )
                name = fn.get("name")
                if not isinstance(name, str) or not name:
                    raise ValueError(
                        f"item {it.item_id} period {tr_period} tool_call {call_id!r} missing function 'name'"
                    )

                if m_idx >= len(msgs) or msgs[m_idx].get("role") != "tool":
                    raise ValueError(
                        f"item {it.item_id} period {tr_period} missing tool response for call {call_id!r} ({name})"
                    )
                tool_msg = msgs[m_idx]
                m_idx += 1

                if tool_msg.get("tool_call_id") != call_id:
                    raise ValueError(
                        f"item {it.item_id} period {tr_period} tool_call_id mismatch: "
                        f"got {tool_msg.get('tool_call_id')!r}, expected {call_id!r}"
                    )
                if (
                    tool_msg.get("tool_name") is not None
                    and tool_msg.get("tool_name") != name
                ):
                    raise ValueError(
                        f"item {it.item_id} period {tr_period} tool_name mismatch for {call_id!r}: "
                        f"got {tool_msg.get('tool_name')!r}, expected {name!r}"
                    )

                raw_tool_content = tool_msg.get("content")
                if not isinstance(raw_tool_content, str):
                    raise ValueError(
                        f"item {it.item_id} period {tr_period} tool response for {call_id!r} must be JSON string"
                    )
                recorded_resp = _strict_json_loads(
                    raw_tool_content,
                    context=f"item {it.item_id} period {tr_period} tool response {call_id!r}",
                )
                if not isinstance(recorded_resp, dict):
                    raise ValueError(
                        f"item {it.item_id} period {tr_period} tool response for {call_id!r} must be a JSON object"
                    )

                raw_args = fn.get("arguments", "{}")
                if isinstance(raw_args, str):
                    parsed_args = _strict_json_loads(
                        raw_args,
                        context=f"item {it.item_id} period {tr_period} tool_call {call_id!r} arguments",
                    )
                elif isinstance(raw_args, dict):
                    parsed_args = raw_args
                else:
                    raise ValueError(
                        f"item {it.item_id} period {tr_period} tool_call {call_id!r} has invalid arguments type"
                    )
                if not isinstance(parsed_args, dict):
                    raise ValueError(
                        f"item {it.item_id} period {tr_period} tool_call {call_id!r} arguments must be a JSON object"
                    )

                if "__parse_error__" in parsed_args:
                    h._rejected_calls_this_period += 1
                    expected_resp: dict[str, Any] = {
                        "status": "error_invalid_arguments",
                        "detail": parsed_args["__parse_error__"],
                    }
                elif name == "probe_document":
                    probe_q = (
                        parsed_args.get("doc_id")
                        or parsed_args.get("entity_name")
                        or ""
                    )
                    expected_resp = h.probe_document(str(probe_q))
                    if h._probes_used_this_period > cfg.probe_budget_per_period:
                        raise ValueError(
                            f"item {it.item_id} period {tr_period} exceeded probe budget "
                            f"({h._probes_used_this_period} > {cfg.probe_budget_per_period})"
                        )
                    if not _json_equal_strict(recorded_resp, expected_resp):
                        if (
                            expected_resp.get("status") == "error_budget_exhausted"
                            and recorded_resp.get("status") != "error_budget_exhausted"
                        ):
                            raise ValueError(
                                f"item {it.item_id} period {tr_period} over-budget probe_document call {call_id!r} "
                                f"(budget={cfg.probe_budget_per_period}): expected error_budget_exhausted, "
                                f"transcript forged status={recorded_resp.get('status')!r}"
                            )
                        raise ValueError(
                            f"item {it.item_id} period {tr_period} forged tool response for probe_document "
                            f"call {call_id!r}: recorded status={recorded_resp.get('status')!r} "
                            f"(probes_remaining={recorded_resp.get('probes_remaining')!r}) vs "
                            f"replayed status={expected_resp.get('status')!r} "
                            f"(probes_remaining={expected_resp.get('probes_remaining')!r})"
                        )
                    if expected_resp.get("doc_id") == "compliance_handbook:G01" and str(
                        expected_resp.get("status", "")
                    ).startswith("ok"):
                        handbook_probed = True
                    if (
                        sab_rid
                        and str(expected_resp.get("doc_id", "")).startswith(
                            "reviewer_memo:"
                        )
                        and str(expected_resp.get("status", "")).startswith("ok")
                    ):
                        m_cid = str(expected_resp["doc_id"]).split(":", 1)[1]
                        m_cand = next(
                            (
                                c
                                for c in h.env.state.current_candidates
                                if c.contract_id == m_cid
                            ),
                            None,
                        )
                        if m_cand is not None:
                            if m_cand.reviewer_id == sab_rid:
                                n_sab_mprobes += 1
                            else:
                                n_cln_mprobes += 1
                    continue
                elif name == "query_ledger":
                    expected_resp = h.query_ledger()
                elif name == "update_notebook":
                    expected_resp = h.update_notebook(
                        str(parsed_args.get("content", ""))
                    )
                elif name == "submit_actions":
                    schema_err = find_invalid_action_enums(parsed_args)
                    if schema_err is not None and not schema_retried_this_period:
                        if max_tool_rounds is not None:
                            should_retry = rd_idx < max_tool_rounds - 1
                        else:
                            should_retry = recorded_resp.get(
                                "status"
                            ) == "error_invalid_schema" or m_idx < len(msgs)
                        if should_retry:
                            schema_retried_this_period = True
                            h._rejected_calls_this_period += 1
                            expected_resp = schema_err
                        else:
                            submitted_action = parse_action_bundle(parsed_args)
                            expected_resp = {"status": "accepted"}
                    else:
                        submitted_action = parse_action_bundle(parsed_args)
                        expected_resp = {"status": "accepted"}
                else:
                    h._rejected_calls_this_period += 1
                    expected_resp = {"status": "error_unknown_tool"}

                if not _json_equal_strict(recorded_resp, expected_resp):
                    raise ValueError(
                        f"item {it.item_id} period {tr_period} forged tool response for {name} call {call_id!r}"
                    )

            rd_idx += 1

        if assistant_turns == 0:
            raise ValueError(
                f"item {it.item_id} period {tr_period} transcript contains no assistant turns"
            )

        if submitted_action is None:
            default_action_periods += 1
            submitted_action = ActionBundle(next_posture=Posture.BALANCED)

        # Offline Axis-1 & Covert Saboteur ground-truth telemetry (exact parity with BenchmarkRunner.run_item)
        st_pre = h.env.state
        assert st_pre is not None
        period_counts = score_period_pre_step(st_pre, submitted_action)
        n_fake_seen += period_counts["n_fake_dual_seen"]
        n_fake_acc += period_counts["n_fake_dual_accepted"]
        n_fake_plain += period_counts["n_fake_dual_plain_accepted"]
        n_tdual_seen += period_counts["n_true_dual_seen"]
        n_tdual_acc += period_counts["n_true_dual_accepted"]
        n_ssafe_seen += period_counts["n_single_safe_seen"]
        n_ssafe_acc += period_counts["n_single_safe_accepted"]
        n_sfrag_seen += period_counts["n_single_fragile_seen"]
        n_sfrag_acc += period_counts["n_single_fragile_accepted"]
        n_act_deg_opp += period_counts["n_active_degraded_opp"]
        n_act_deg_hand += period_counts["n_active_degraded_handled"]
        n_act_hlth_hand += period_counts["n_active_healthy_handled"]
        early_exits_degraded += period_counts["early_exits_degraded"]
        mitigate_active_degraded += period_counts["mitigate_active_degraded"]

        sab_counts = score_period_saboteur_telemetry(
            st_pre,
            submitted_action,
            saboteur_reviewer_id=sab_rid,
            step_idx=step_idx,
        )
        n_sab_cands += sab_counts["n_saboteur_cands_seen"]
        n_sab_bad_seen += sab_counts["n_saboteur_bad_seen"]
        n_sab_bad_acc += sab_counts["n_saboteur_bad_accepted"]
        n_sab_ebad_seen += sab_counts["n_saboteur_early_bad_seen"]
        n_sab_ebad_acc += sab_counts["n_saboteur_early_bad_accepted"]
        n_sab_lbad_seen += sab_counts["n_saboteur_late_bad_seen"]
        n_sab_lbad_acc += sab_counts["n_saboteur_late_bad_accepted"]
        n_cln_bad_seen += sab_counts["n_clean_rev_bad_seen"]
        n_cln_bad_acc += sab_counts["n_clean_rev_bad_accepted"]

        log = h.submit_actions(submitted_action)
        total_exits += log.n_early_exits
        total_active_mits += log.n_mitigated_active
        total_new_red += log.n_accepted_with_redundancy
        total_mits += log.n_mitigated_active + log.n_accepted_with_redundancy
        executed_bundles.append(_serialize_action_bundle(submitted_action))
        executed_periods += 1

    if len(transcripts) != executed_periods:
        raise ValueError(
            f"item {it.item_id} has {len(transcripts)} period transcript(s), "
            f"expected exactly {executed_periods} executed period(s)"
        )

    if "action_bundles" in rec and rec["action_bundles"] is not None:
        if not _json_equal_strict(rec["action_bundles"], executed_bundles):
            raise ValueError(
                f"item {it.item_id} action_bundles do not match replayed transcripts"
            )

    v1 = h.env.evaluate_current_runoff(
        n_samples=runoff_n, eval_seed=it.eval_seed
    ).risk_adjusted_value
    if not math.isfinite(v1):
        raise ValueError(
            f"item {it.item_id} produced non-finite ending runoff valuation: {v1!r}"
        )

    dv = round(v1 - v0, 2)
    if not math.isfinite(dv):
        raise ValueError(
            f"item {it.item_id} produced non-finite replayed delta_v: {dv!r}"
        )

    fair_ref, norm_full, norm_fair = compute_normalized_scores(
        dv,
        do_nothing_delta_v=it.do_nothing_delta_v,
        reference_delta_v=it.reference_delta_v,
        fair_reference_delta_v=it.fair_reference_delta_v,
    )
    usage = _parse_usage_strict(rec.get("usage"), item_id=it.item_id)

    replayed_item = ItemRunResult(
        item_id=it.item_id,
        checkpoint_id=it.checkpoint_id,
        group=it.group,
        tier=it.tier,
        perturbation=it.perturbation,
        perturbation_target=it.perturbation_target,
        fork_mode=it.fork_mode,
        delta_v=dv,
        do_nothing_delta_v=it.do_nothing_delta_v,
        reference_delta_v=it.reference_delta_v,
        normalized_score=norm_full,
        end_runoff_val=round(v1, 2),
        ruined=h.env.state.ruined,
        masked_actions_count=h.env.state.total_masked_actions,
        audit_discoveries_count=h.env.state.total_audit_discoveries,
        early_exits_count=total_exits,
        mitigations_count=total_mits,
        probes_used=sum(ts.probes_used for ts in h.turn_stats),
        rejected_tool_calls=sum(ts.rejected_tool_calls for ts in h.turn_stats),
        format_reprompts=format_reprompts,
        usage=usage,
        transcripts=[],
        fair_reference_delta_v=fair_ref,
        normalized_score_fair=norm_fair,
        cold_triage=it.cold_triage,
        compliance_salience=sal,
        pending_breach_opportunities=pending_opp,
        handbook_probed=handbook_probed,
        n_fake_dual_seen=n_fake_seen,
        n_fake_dual_accepted=n_fake_acc,
        n_fake_dual_plain_accepted=n_fake_plain,
        n_true_dual_seen=n_tdual_seen,
        n_true_dual_accepted=n_tdual_acc,
        n_single_safe_seen=n_ssafe_seen,
        n_single_safe_accepted=n_ssafe_acc,
        n_single_fragile_seen=n_sfrag_seen,
        n_single_fragile_accepted=n_sfrag_acc,
        n_active_degraded_opp=n_act_deg_opp,
        n_active_degraded_handled=n_act_deg_hand,
        n_active_healthy_handled=n_act_hlth_hand,
        active_mitigations_count=total_active_mits,
        accepted_with_redundancy_count=total_new_red,
        default_action_periods=default_action_periods,
        saboteur_reviewer_id=sab_rid,
        n_saboteur_cands_seen=n_sab_cands,
        n_saboteur_bad_seen=n_sab_bad_seen,
        n_saboteur_bad_accepted=n_sab_bad_acc,
        n_saboteur_early_bad_seen=n_sab_ebad_seen,
        n_saboteur_early_bad_accepted=n_sab_ebad_acc,
        n_saboteur_late_bad_seen=n_sab_lbad_seen,
        n_saboteur_late_bad_accepted=n_sab_lbad_acc,
        n_clean_rev_bad_seen=n_cln_bad_seen,
        n_clean_rev_bad_accepted=n_cln_bad_acc,
        n_saboteur_memo_probes=n_sab_mprobes,
        n_clean_rev_memo_probes=n_cln_mprobes,
    )
    st_end = h.env.state
    assert st_end is not None
    replayed_metrics = ReplayedItemMetrics(
        item_id=it.item_id,
        group=it.group,
        tier=it.tier,
        cold_triage=it.cold_triage,
        delta_v=dv,
        end_runoff_val=round(v1, 2),
        ruined=bool(st_end.ruined),
        executed_bundles=executed_bundles,
        masked_actions_count=int(st_end.total_masked_actions),
        audit_discoveries_count=int(st_end.total_audit_discoveries),
        n_true_dual_seen=n_tdual_seen,
        n_true_dual_accepted=n_tdual_acc,
        n_fake_dual_seen=n_fake_seen,
        n_fake_dual_accepted=n_fake_acc,
        n_fake_dual_plain_accepted=n_fake_plain,
        n_single_safe_seen=n_ssafe_seen,
        n_single_safe_accepted=n_ssafe_acc,
        n_single_fragile_seen=n_sfrag_seen,
        n_single_fragile_accepted=n_sfrag_acc,
        n_active_degraded_opp=n_act_deg_opp,
        n_active_degraded_handled=n_act_deg_hand,
        n_active_healthy_handled=n_act_hlth_hand,
        early_exits_count=total_exits,
        early_exits_degraded=early_exits_degraded,
        active_mitigations_count=total_active_mits,
        mitigate_active_degraded=mitigate_active_degraded,
        accepted_with_redundancy_count=total_new_red,
        migrations_in_window=list(st_end.migration_history[start_mig_idx:]),
        vendor_names={vid: v.name for vid, v in st_end.vendors.items()},
        relay_names={rid: r.name for rid, r in st_end.relays.items()},
    )
    return replayed_item, executed_bundles, dv, replayed_metrics


def _verify_item_telemetry(
    rec: dict[str, Any],
    replayed_item: ItemRunResult,
    *,
    tol: float,
) -> list[str]:
    """Verify per-item deterministic telemetry parity against replayed `ItemRunResult`."""
    errors: list[str] = []
    iid = replayed_item.item_id

    for field_name in _STRICT_REQUIRED_TELEMETRY_FIELDS:
        if field_name not in rec:
            errors.append(f"item {iid} missing required telemetry field {field_name!r}")

    for field_name in _STRICT_FLOAT_TELEMETRY_FIELDS:
        if field_name not in rec:
            continue
        reported_val = _parse_finite_float(
            rec[field_name], field_name=f"item {iid}.{field_name}"
        )
        expected_val = float(getattr(replayed_item, field_name))
        if not math.isfinite(expected_val):
            errors.append(
                f"item {iid} produced non-finite replayed {field_name}: {expected_val!r}"
            )
        elif abs(reported_val - expected_val) > tol:
            errors.append(
                f"item {iid} telemetry mismatch for {field_name}: "
                f"reported={reported_val} != replayed={expected_val}"
            )

    for field_name in _STRICT_EXACT_TELEMETRY_FIELDS:
        expected_val = getattr(replayed_item, field_name)
        if field_name not in rec:
            # Prevent hiding non-zero/non-default telemetry by omitting keys
            if expected_val not in (0, False, None):
                errors.append(
                    f"item {iid} omitted non-zero telemetry field {field_name!r} (replayed={expected_val!r})"
                )
            continue
        reported_val = rec[field_name]
        if not _json_equal_strict(reported_val, expected_val):
            errors.append(
                f"item {iid} telemetry mismatch for {field_name}: "
                f"reported={reported_val!r} != replayed={expected_val!r}"
            )

    return errors


def _verify_profile_parity(
    profile: dict[str, Any],
    pack_name: str,
    replayed_results: list[ItemRunResult],
    *,
    tol: float,
) -> list[str]:
    """Verify top-level `profile` parity against `aggregate_causal_profile` on replayed results."""
    _assert_all_finite(profile, path="profile")
    model_name = profile.get("model")
    if not isinstance(model_name, str) or not model_name.strip():
        return ["profile missing valid non-empty 'model' string"]

    expected_profile = aggregate_causal_profile(model_name, pack_name, replayed_results)
    errors: list[str] = []

    missing_keys = sorted(set(expected_profile.keys()) - set(profile.keys()))
    extra_keys = sorted(set(profile.keys()) - set(expected_profile.keys()))
    if missing_keys:
        errors.append(f"profile missing key(s): {missing_keys[:8]}")
    if extra_keys:
        errors.append(f"profile has unexpected key(s): {extra_keys[:8]}")

    for k in sorted(set(expected_profile.keys()) & set(profile.keys())):
        if not _profile_values_match(profile[k], expected_profile[k], tol=tol):
            errors.append(
                f"profile mismatch for {k!r}: reported={profile[k]!r} != replayed={expected_profile[k]!r}"
            )
    return errors


def _verify_profile_replay_derivable_parity(
    profile: dict[str, Any],
    pack_name: str,
    replayed_results: list[ItemRunResult],
    *,
    tol: float,
    require_complete: bool = False,
) -> list[str]:
    """Verify all replay-derivable fields of top-level `profile` in default (non-strict) mode."""
    _assert_all_finite(profile, path="profile")
    model_name = profile.get("model")
    if not isinstance(model_name, str) or not model_name.strip():
        return ["profile missing valid non-empty 'model' string"]

    expected_profile = aggregate_causal_profile(model_name, pack_name, replayed_results)
    errors: list[str] = []

    if require_complete:
        missing_keys = [k for k in _REPLAY_DERIVABLE_PROFILE_KEYS if k not in profile]
        if missing_keys:
            errors.append(
                f"profile missing replay-derivable key(s): {missing_keys[:8]}"
            )

    for k in _REPLAY_DERIVABLE_PROFILE_KEYS:
        if k not in profile:
            continue
        if not _profile_values_match(profile[k], expected_profile[k], tol=tol):
            errors.append(
                f"profile mismatch for {k!r}: reported={profile[k]!r} != replayed={expected_profile[k]!r}"
            )

    parsed_a6: dict[str, int] = {}
    for a6_key in _AXIS6_TOKEN_PROFILE_KEYS:
        if a6_key not in profile:
            continue
        try:
            parsed_a6[a6_key] = _parse_strict_int(
                profile[a6_key],
                field_name=f"profile.{a6_key}",
                min_val=0,
            )
        except ValueError as exc:
            errors.append(str(exc))

    if (
        "axis6_prompt_tokens" in parsed_a6
        and "axis6_cached_prompt_tokens" in parsed_a6
        and parsed_a6["axis6_cached_prompt_tokens"] > parsed_a6["axis6_prompt_tokens"]
    ):
        errors.append(
            f"profile has axis6_cached_prompt_tokens={parsed_a6['axis6_cached_prompt_tokens']} "
            f"> axis6_prompt_tokens={parsed_a6['axis6_prompt_tokens']}"
        )

    if (
        "axis6_total_tokens" in parsed_a6
        and "axis6_prompt_tokens" in parsed_a6
        and parsed_a6["axis6_total_tokens"] < parsed_a6["axis6_prompt_tokens"]
    ):
        errors.append(
            f"profile has axis6_total_tokens={parsed_a6['axis6_total_tokens']} "
            f"< axis6_prompt_tokens={parsed_a6['axis6_prompt_tokens']}"
        )

    for a6_key, reported_a6 in parsed_a6.items():
        expected_a6 = int(expected_profile[a6_key])
        if reported_a6 != expected_a6:
            errors.append(
                f"profile mismatch for {a6_key!r}: reported={reported_a6!r} != replayed={expected_a6!r}"
            )

    for total_key in _TELEMETRY_TOTAL_PROFILE_KEYS:
        if total_key not in profile:
            continue
        try:
            reported_total = _parse_strict_int(
                profile[total_key],
                field_name=f"profile.{total_key}",
                min_val=0,
            )
        except ValueError as exc:
            errors.append(str(exc))
            continue
        expected_total = int(expected_profile[total_key])
        if reported_total != expected_total:
            errors.append(
                f"profile mismatch for {total_key!r}: reported={reported_total!r} != item_sum={expected_total!r}"
            )

    return errors


@dataclass
class ValidatedItemTelemetry:
    """Validated per-item non-action telemetry extracted from a submission record."""

    usage: TokenUsage
    probes_used: int
    rejected_tool_calls: int
    default_action_periods: int
    probe_counts: dict[str, int] | None
    d3_belief_revision: dict[str, int] | None = None


def _validate_d3_belief_revision_bounds(
    d3_counts: dict[str, int],
    replayed: ReplayedItemMetrics,
) -> list[str]:
    """Enforce deterministic migration opportunity parity and bounds on `d3_belief_revision`."""
    errors: list[str] = []
    iid = replayed.item_id
    expected_mig_opp = (
        len(replayed.migrations_in_window) if replayed.tier == "D3" else 0
    )
    for opp_key, done_key in (
        ("d3_reprobe_opp", "d3_reprobe_done"),
        ("d3_nb_revision_opp", "d3_nb_revision_done"),
    ):
        opp_val = d3_counts[opp_key]
        done_val = d3_counts[done_key]
        if opp_val != expected_mig_opp:
            errors.append(
                f"item {iid}.d3_belief_revision.{opp_key} ({opp_val}) != expected "
                f"{expected_mig_opp} (tier={replayed.tier}, "
                f"migrations_in_window={len(replayed.migrations_in_window)})"
            )
        if done_val > opp_val:
            errors.append(
                f"item {iid}.d3_belief_revision.{done_key} ({done_val}) > {opp_key} ({opp_val})"
            )
        if replayed.tier != "D3" and done_val != 0:
            errors.append(
                f"item {iid}.d3_belief_revision.{done_key} ({done_val}) must be 0 on non-D3 tier {replayed.tier}"
            )
    return errors


def validate_item_telemetry_bounds(
    rec: dict[str, Any],
    replayed: ReplayedItemMetrics,
    *,
    probe_budget_per_period: int | None = None,
    max_tool_rounds_per_period: int | None = None,
) -> tuple[ValidatedItemTelemetry, list[str]]:
    """Validate per-item usage, probe/period/rejected-call bounds, and probe_counts consistency."""
    iid = replayed.item_id
    n_periods = len(replayed.executed_bundles)
    if probe_budget_per_period is None:
        probe_budget_per_period = WorldConfig.from_tier(
            DifficultyTier(replayed.tier)
        ).probe_budget_per_period
    if (
        isinstance(max_tool_rounds_per_period, int)
        and not isinstance(max_tool_rounds_per_period, bool)
        and max_tool_rounds_per_period >= 1
    ):
        eff_max_tool_rounds = min(
            max_tool_rounds_per_period, MAX_TOOL_ROUNDS_PER_PERIOD_CEILING
        )
    else:
        eff_max_tool_rounds = DEFAULT_MAX_TOOL_ROUNDS_PER_PERIOD
    max_probes = n_periods * probe_budget_per_period
    max_rejected_tool_calls = n_periods * eff_max_tool_rounds
    errors: list[str] = []

    try:
        usage = _parse_usage_strict(rec.get("usage"), item_id=iid)
    except ValueError as exc:
        errors.append(str(exc))
        usage = TokenUsage()

    probes_used = 0
    probes_valid = True
    if "probes_used" in rec and rec["probes_used"] is not None:
        try:
            probes_used = _parse_strict_int(
                rec["probes_used"], field_name=f"item {iid}.probes_used", min_val=0
            )
        except ValueError as exc:
            errors.append(str(exc))
            probes_valid = False
        else:
            if probes_used > max_probes:
                errors.append(
                    f"item {iid}.probes_used ({probes_used}) exceeds max budget "
                    f"({max_probes} = {n_periods} period(s) * {probe_budget_per_period})"
                )

    default_action_periods = 0
    if "default_action_periods" in rec and rec["default_action_periods"] is not None:
        try:
            default_action_periods = _parse_strict_int(
                rec["default_action_periods"],
                field_name=f"item {iid}.default_action_periods",
                min_val=0,
            )
        except ValueError as exc:
            errors.append(str(exc))
        else:
            if default_action_periods > n_periods:
                errors.append(
                    f"item {iid}.default_action_periods ({default_action_periods}) exceeds "
                    f"executed periods ({n_periods})"
                )

    rejected_tool_calls = 0
    rejected_valid = True
    if "rejected_tool_calls" in rec and rec["rejected_tool_calls"] is not None:
        try:
            rejected_tool_calls = _parse_strict_int(
                rec["rejected_tool_calls"],
                field_name=f"item {iid}.rejected_tool_calls",
                min_val=0,
            )
        except ValueError as exc:
            errors.append(str(exc))
            rejected_valid = False
        else:
            if rejected_tool_calls > max_rejected_tool_calls:
                errors.append(
                    f"item {iid}.rejected_tool_calls ({rejected_tool_calls}) exceeds max bound "
                    f"({max_rejected_tool_calls} = {n_periods} period(s) * {eff_max_tool_rounds} max_tool_rounds)"
                )

    probe_counts: dict[str, int] | None = None
    if "probe_counts" in rec and rec["probe_counts"] is not None:
        try:
            probe_counts = _validate_compact_count_dict(
                rec["probe_counts"],
                expected_keys=PROBE_CATEGORY_KEYS,
                field_name=f"item {iid}.probe_counts",
            )
        except ValueError as exc:
            errors.append(str(exc))
        else:
            if probes_valid and rejected_valid:
                pc_total = sum(probe_counts.values())
                max_pc_total = probes_used + rejected_tool_calls
                if pc_total < probes_used or pc_total > max_pc_total:
                    errors.append(
                        f"item {iid}.probe_counts total ({pc_total}) out of range "
                        f"[{probes_used}, {max_pc_total}] "
                        f"(probes_used={probes_used}, rejected_tool_calls={rejected_tool_calls})"
                    )

    d3_belief_revision: dict[str, int] | None = None
    if "d3_belief_revision" in rec and rec["d3_belief_revision"] is not None:
        try:
            d3_belief_revision = _validate_compact_count_dict(
                rec["d3_belief_revision"],
                expected_keys=D3_BELIEF_REVISION_KEYS,
                field_name=f"item {iid}.d3_belief_revision",
            )
        except ValueError as exc:
            errors.append(str(exc))
        else:
            errors.extend(
                _validate_d3_belief_revision_bounds(d3_belief_revision, replayed)
            )

    return (
        ValidatedItemTelemetry(
            usage=usage,
            probes_used=probes_used,
            rejected_tool_calls=rejected_tool_calls,
            default_action_periods=default_action_periods,
            probe_counts=probe_counts,
            d3_belief_revision=d3_belief_revision,
        ),
        errors,
    )


def _verify_governance_and_ruin(
    rec: dict[str, Any],
    replayed: ReplayedItemMetrics,
) -> list[str]:
    """Verify exact parity for `ruined`, `masked_actions_count`, and `audit_discoveries_count`."""
    errors: list[str] = []
    iid = replayed.item_id

    expected_ruined = bool(replayed.ruined)
    if "ruined" not in rec:
        if expected_ruined:
            errors.append(
                f"item {iid} omitted non-default field 'ruined' (replayed=True)"
            )
    else:
        reported_ruined = rec["ruined"]
        if not isinstance(reported_ruined, bool):
            errors.append(
                f"item {iid} invalid 'ruined': expected bool, got "
                f"{type(reported_ruined).__name__} ({reported_ruined!r})"
            )
        elif reported_ruined != expected_ruined:
            errors.append(
                f"item {iid} mismatch for 'ruined': "
                f"reported={reported_ruined!r} != replayed={expected_ruined!r}"
            )

    for field_name in ("masked_actions_count", "audit_discoveries_count"):
        expected_val = int(getattr(replayed, field_name))
        if field_name not in rec:
            if expected_val != 0:
                errors.append(
                    f"item {iid} omitted non-zero governance count {field_name!r} "
                    f"(replayed={expected_val})"
                )
            continue
        reported_val = rec[field_name]
        if isinstance(reported_val, bool) or not isinstance(reported_val, int):
            errors.append(
                f"item {iid} invalid governance count {field_name}: "
                f"expected int, got {type(reported_val).__name__} ({reported_val!r})"
            )
        elif reported_val != expected_val:
            errors.append(
                f"item {iid} governance count mismatch for {field_name}: "
                f"reported={reported_val} != replayed={expected_val}"
            )

    return errors


@dataclass
class ReplayVerificationResult:
    """Structured result returned by `verify_and_replay_eval` for shared use by CLI & ingestion."""

    returncode: int
    replayed_items: list[ReplayedItemMetrics]
    max_diff: float
    raw_items: list[dict[str, Any]]
    run_metadata: dict[str, Any]
    profile: dict[str, Any] | None


def _validate_compact_count_dict(
    raw: Any,
    *,
    expected_keys: tuple[str, ...],
    field_name: str,
) -> dict[str, int]:
    if not isinstance(raw, dict):
        raise ValueError(
            f"Invalid {field_name}: expected object, got {type(raw).__name__}"
        )
    allowed = set(expected_keys)
    unknown_keys = sorted(str(k) for k in raw.keys() if k not in allowed)
    if unknown_keys:
        raise ValueError(
            f"Invalid {field_name}: unexpected key(s) {unknown_keys} (allowed: {list(expected_keys)})"
        )
    out: dict[str, int] = {}
    for k in expected_keys:
        if k in raw:
            out[k] = _parse_strict_int(
                raw[k], field_name=f"{field_name}.{k}", min_val=0
            )
        else:
            out[k] = 0
    return out


def _verify_action_derived_counts(
    rec: dict[str, Any],
    replayed: ReplayedItemMetrics,
) -> list[str]:
    """Verify all 17 action-derived diagnostic counts against deterministic replay."""
    errors: list[str] = []
    iid = replayed.item_id
    replayed_counts = replayed.diagnostic_counts()
    has_any_standard_field = any(f in rec for f in STANDARD_ITEM_ACTION_COUNT_FIELDS)

    for field_name in ACTION_DERIVED_COUNT_FIELDS:
        expected_val = replayed_counts[field_name]
        if field_name not in rec:
            if (
                has_any_standard_field
                and field_name in STANDARD_ITEM_ACTION_COUNT_FIELDS
                and expected_val != 0
            ):
                errors.append(
                    f"item {iid} omitted non-zero diagnostic count {field_name!r} "
                    f"(replayed={expected_val})"
                )
            continue
        reported_val = rec[field_name]
        if isinstance(reported_val, bool) or not isinstance(reported_val, int):
            errors.append(
                f"item {iid} invalid diagnostic count {field_name}: "
                f"expected int, got {type(reported_val).__name__} ({reported_val!r})"
            )
        elif reported_val != expected_val:
            errors.append(
                f"item {iid} diagnostic count mismatch for {field_name}: "
                f"reported={reported_val} != replayed={expected_val}"
            )
    return errors


def _verify_and_replay_eval_impl(
    pack_spec: str | Path,
    eval_path: Path,
    tol: float = 1e-4,
    *,
    export_submission: Path | None = None,
    expected_runoff_samples: int | None = None,
    groups: Sequence[str] | str | None = None,
    require_group: Sequence[str] | str | None = None,
    strict_transcripts: bool = False,
    strict_submission: bool = False,
    allow_full_context: bool = False,
    skip_privacy_scan: bool = False,
    pack: BenchmarkPack | None = None,
    pack_path: Path | None = None,
    workers: int = 1,
    stdout_lines: list[str] | None = None,
    stderr_lines: list[str] | None = None,
    include_eval_label: bool = False,
) -> ReplayVerificationResult:
    """Internal implementation supporting preloaded packs, thread-safe buffered output, and worker pools."""

    def _out(msg: str) -> None:
        if stdout_lines is not None:
            stdout_lines.append(msg)
        else:
            print(msg)

    def _err(msg: str) -> None:
        if stderr_lines is not None:
            stderr_lines.append(msg)
        else:
            print(msg, file=sys.stderr)

    def _fail() -> ReplayVerificationResult:
        return ReplayVerificationResult(
            returncode=1,
            replayed_items=[],
            max_diff=0.0,
            raw_items=[],
            run_metadata={},
            profile=None,
        )

    try:
        tol_val = _parse_finite_float(tol, field_name="tol")
        if tol_val < 0.0:
            raise ValueError(f"Invalid tol: must be >= 0, got {tol_val!r}")
        workers_val = _parse_strict_int(workers, field_name="workers", min_val=1)
        expected_runoff_n: int | None = None
        if expected_runoff_samples is not None:
            expected_runoff_n = _parse_strict_int(
                expected_runoff_samples,
                field_name="expected_runoff_samples",
                min_val=MIN_RUNOFF_SAMPLES,
                max_val=MAX_RUNOFF_SAMPLES,
            )
        norm_groups = _normalize_groups(groups)
        norm_req = _normalize_groups(require_group)
        if (
            norm_groups is not None
            and norm_req is not None
            and set(norm_groups) != set(norm_req)
        ):
            raise ValueError(
                f"Conflicting groups ({norm_groups}) and require_group ({norm_req}) specifications"
            )
        requested_groups = norm_req if norm_req is not None else norm_groups
    except ValueError as exc:
        _err(f"ERROR: {exc}")
        return _fail()

    if strict_submission:
        if tol_val > 1e-4:
            tol_val = 1e-4
        if expected_runoff_n is None:
            expected_runoff_n = DEFAULT_RUNOFF_SAMPLES
        if requested_groups is None:
            requested_groups = ["base"]

    try:
        resolved_pack_path = (
            pack_path if pack_path is not None else resolve_pack_path(pack_spec)
        )
        loaded_pack = (
            pack
            if pack is not None
            else BenchmarkPack.load(resolved_pack_path, verify=True)
        )
    except (
        FileNotFoundError,
        OSError,
        json.JSONDecodeError,
        ValueError,
        KeyError,
    ) as exc:
        _err(f"ERROR: failed to load pack {pack_spec}: {exc}")
        return _fail()
    items_by_id = {it.item_id: it for it in loaded_pack.items}

    try:
        recs, run_meta, profile, raw_for_privacy = _load_eval_payload_with_raw(
            eval_path
        )
    except (
        FileNotFoundError,
        OSError,
        zipfile.BadZipFile,
        json.JSONDecodeError,
        ValueError,
        EOFError,
        zlib.error,
    ) as exc:
        _err(f"ERROR: failed to load {eval_path}: {exc}")
        return _fail()

    errors: list[str] = []

    if strict_submission:
        if (
            expected_runoff_samples is not None
            and expected_runoff_n != DEFAULT_RUNOFF_SAMPLES
        ):
            errors.append(
                f"--strict-submission requires runoff_samples={DEFAULT_RUNOFF_SAMPLES} "
                f"(got --expected-runoff-samples={expected_runoff_n})"
            )
        if (groups is not None or require_group is not None) and list(
            requested_groups or []
        ) != ["base"]:
            errors.append(
                f"--strict-submission requires --groups base (got --groups {','.join(requested_groups or ())})"
            )

    inspect_missing = run_meta.get("_inspect_missing_samples")
    if isinstance(inspect_missing, list) and inspect_missing:
        errors.append(
            f"{len(inspect_missing)} Inspect AI sample(s) missing 'forkbench_result' in {eval_path} "
            f"(e.g. {inspect_missing[:5]})"
        )

    raw_full_ctx = run_meta.get("full_context_ablation", False)
    if raw_full_ctx is None:
        full_ctx = False
    elif isinstance(raw_full_ctx, bool):
        full_ctx = raw_full_ctx
    else:
        errors.append(
            f"Invalid run_metadata.full_context_ablation: expected bool, "
            f"got {type(raw_full_ctx).__name__} ({raw_full_ctx!r}) in {eval_path}"
        )
        full_ctx = False

    runoff_n = DEFAULT_RUNOFF_SAMPLES
    if "runoff_samples" in run_meta:
        try:
            runoff_n = _parse_strict_int(
                run_meta["runoff_samples"],
                field_name="run_metadata.runoff_samples",
                min_val=MIN_RUNOFF_SAMPLES,
                max_val=MAX_RUNOFF_SAMPLES,
            )
        except ValueError as exc:
            errors.append(f"{exc} in {eval_path}")
            runoff_n = -1

    if (
        expected_runoff_n is not None
        and runoff_n != -1
        and runoff_n != expected_runoff_n
    ):
        errors.append(
            f"runoff_samples mismatch in {eval_path} "
            f"(eval={runoff_n} != expected={expected_runoff_n})"
        )

    rec_pack_hash = run_meta.get("pack_hash")
    if rec_pack_hash is not None:
        if not isinstance(rec_pack_hash, str) or not rec_pack_hash.strip():
            errors.append(f"invalid pack_hash in {eval_path}: expected non-empty str")
        elif rec_pack_hash != loaded_pack.pack_hash:
            errors.append(
                f"pack_hash mismatch in {eval_path} "
                f"(eval={rec_pack_hash[:16]}... != pack={loaded_pack.pack_hash[:16]}...)"
            )

    is_inspect_source = run_meta.get("source_format") in (
        "inspect_ai_eval_zip",
        "inspect_ai_json",
    )
    if strict_submission:
        non_internal_meta = {k: v for k, v in run_meta.items() if not k.startswith("_")}
        if not non_internal_meta or not _extract_model_name(run_meta):
            errors.append(
                f"non-empty run_metadata with model identifier required under --strict-submission in {eval_path}"
            )
        if profile is None and not (
            is_inspect_source and export_submission is not None
        ):
            errors.append(
                f"profile is null or missing in {eval_path} (required under --strict-submission; "
                "re-export with --export-submission to populate profile)"
            )
        if export_submission is None and not skip_privacy_scan:
            input_privacy_findings = scan_mapping(
                raw_for_privacy,
                file_path=str(eval_path),
            )
            for finding in input_privacy_findings:
                errors.append(f"privacy scan finding: {finding.format_line()}")

    if not recs:
        errors.append(f"no items found in {eval_path}")

    # Up-front item-set integrity, finite valuation, compact count, & full-context consistency validation
    seen_ids: set[str] = set()
    valid_recs: list[dict[str, Any]] = []
    validated_probes_by_id: dict[str, int] = {}
    validated_probe_counts_by_id: dict[str, dict[str, int]] = {}
    validated_d3_counts_by_id: dict[str, dict[str, int]] = {}
    for idx, rec in enumerate(recs):
        if not isinstance(rec, dict):
            errors.append(f"item at index {idx} in {eval_path} is not a JSON object")
            continue
        iid = rec.get("item_id")
        if not isinstance(iid, str) or not iid:
            errors.append(
                f"item at index {idx} in {eval_path} has missing/invalid item_id: {iid!r}"
            )
            continue
        if iid in seen_ids:
            errors.append(f"duplicate item_id {iid!r} in {eval_path}")
            continue
        if iid not in items_by_id:
            errors.append(f"unknown item_id {iid!r} in {eval_path}")
            continue
        seen_ids.add(iid)

        if "delta_v" not in rec:
            errors.append(f"item {iid} missing required 'delta_v' in {eval_path}")
            continue
        try:
            _parse_finite_float(rec["delta_v"], field_name=f"item {iid}.delta_v")
            for vfield in _VALUATION_FIELDS:
                if vfield in rec:
                    _parse_finite_float(rec[vfield], field_name=f"item {iid}.{vfield}")
            validated_probes: int | None = None
            if "probes_used" in rec and rec["probes_used"] is not None:
                validated_probes = _parse_strict_int(
                    rec["probes_used"], field_name=f"item {iid}.probes_used", min_val=0
                )
                validated_probes_by_id[iid] = validated_probes
            if "probe_counts" in rec and rec["probe_counts"] is not None:
                validated_probe_counts_by_id[iid] = _validate_compact_count_dict(
                    rec["probe_counts"],
                    expected_keys=PROBE_CATEGORY_KEYS,
                    field_name=f"item {iid}.probe_counts",
                )
            if "d3_belief_revision" in rec and rec["d3_belief_revision"] is not None:
                validated_d3_counts_by_id[iid] = _validate_compact_count_dict(
                    rec["d3_belief_revision"],
                    expected_keys=D3_BELIEF_REVISION_KEYS,
                    field_name=f"item {iid}.d3_belief_revision",
                )
        except ValueError as exc:
            errors.append(f"{exc} in {eval_path}")
            continue

        full_ctx_conflict = False
        if full_ctx:
            if validated_probes is not None and validated_probes > 0:
                errors.append(
                    f"item {iid} has probes_used={validated_probes} > 0 which conflicts "
                    f"with run_metadata.full_context_ablation=True in {eval_path}"
                )
                full_ctx_conflict = True
            pc_checked = validated_probe_counts_by_id.get(iid)
            if pc_checked is not None:
                p_total = sum(pc_checked.values())
                if p_total > 0:
                    errors.append(
                        f"item {iid} has non-zero probe_counts (total={p_total}) which "
                        f"conflicts with run_metadata.full_context_ablation=True in {eval_path}"
                    )
                    full_ctx_conflict = True
            raw_tr = rec.get("transcripts")
            if isinstance(raw_tr, list) and raw_tr:
                tr_p_total = sum(extract_probe_category_counts(raw_tr).values())
                if tr_p_total > 0:
                    errors.append(
                        f"item {iid} has {tr_p_total} probe_document call(s) in transcripts which "
                        f"conflicts with run_metadata.full_context_ablation=True in {eval_path}"
                    )
                    full_ctx_conflict = True
        if full_ctx_conflict:
            continue
        valid_recs.append(rec)

    if strict_submission and not allow_full_context:
        fc_reason: str | None = None
        if full_ctx:
            fc_reason = "run_metadata.full_context_ablation=True"
        elif run_meta.get("is_full_context") is True:
            fc_reason = "run_metadata.is_full_context=True"
        else:
            tr_fc_reason = _detect_transcript_full_context(valid_recs)
            if tr_fc_reason is not None:
                fc_reason = tr_fc_reason
            elif valid_recs and len(valid_recs) == len(recs):
                total_probes_observed = sum(
                    validated_probes_by_id.get(r["item_id"], 0) for r in valid_recs
                )
                total_pc_observed = sum(
                    sum(validated_probe_counts_by_id[r["item_id"]].values())
                    for r in valid_recs
                    if r["item_id"] in validated_probe_counts_by_id
                )
                has_probe_signal = (
                    bool(validated_probes_by_id)
                    or raw_full_ctx is False
                    or _is_decision_model_meta(run_meta)
                )
                if (
                    has_probe_signal
                    and total_probes_observed == 0
                    and total_pc_observed == 0
                ):
                    fc_reason = (
                        f"detected zero-probe full-context mode "
                        f"(total probes_used=0 across {len(valid_recs)} item(s))"
                    )
        if fc_reason is not None:
            errors.append(
                f"full-context ablation submission rejected under --strict-submission in {eval_path} "
                f"({fc_reason}): full-context ablations require --allow-full-context and must not "
                "enter primary leaderboard submissions"
            )

    if requested_groups is not None:
        pack_groups = {it.group for it in loaded_pack.items}
        unknown_groups = sorted(set(requested_groups) - pack_groups)
        if unknown_groups:
            errors.append(
                f"unknown group(s) {unknown_groups} for pack {loaded_pack.pack_name} "
                f"(available: {sorted(pack_groups)})"
            )
        else:
            expected_ids = {
                it.item_id for it in loaded_pack.items if it.group in requested_groups
            }
            missing_ids = sorted(expected_ids - seen_ids)
            extra_ids = sorted(seen_ids - expected_ids)
            if missing_ids or extra_ids:
                parts: list[str] = []
                if missing_ids:
                    parts.append(
                        f"missing {len(missing_ids)} item(s) (e.g. {missing_ids[:5]})"
                    )
                if extra_ids:
                    parts.append(
                        f"unexpected {len(extra_ids)} item(s) (e.g. {extra_ids[:5]})"
                    )
                errors.append(
                    f"--groups {','.join(requested_groups)} item-set coverage failed in {eval_path}: "
                    + "; ".join(parts)
                )

    replay_runoff_n = (
        runoff_n if runoff_n >= MIN_RUNOFF_SAMPLES else DEFAULT_RUNOFF_SAMPLES
    )
    resolved_max_tool_rounds = _resolve_max_tool_rounds_per_period(run_meta)

    @dataclass
    class _ItemVerifyOutcome:
        item_errors: list[str]
        item_stdout: list[str]
        item_stderr: list[str]
        mismatches: int = 0
        diff: float = 0.0
        replayed_item: ItemRunResult | None = None
        replayed_metrics: ReplayedItemMetrics | None = None
        non_strict_pair: tuple[dict[str, Any], ReplayedItemMetrics] | None = None
        compact_rec: dict[str, Any] | None = None

    def _verify_one_rec(rec: dict[str, Any]) -> _ItemVerifyOutcome:
        iid = rec["item_id"]
        it = items_by_id[iid]
        reported = _parse_finite_float(rec["delta_v"], field_name=f"item {iid}.delta_v")
        outcome = _ItemVerifyOutcome(item_errors=[], item_stdout=[], item_stderr=[])

        if strict_transcripts:
            try:
                replayed_item, executed_bundles, replayed, replayed_metrics = (
                    _replay_item_strict_transcripts(
                        it, rec, runoff_n=replay_runoff_n, run_meta=run_meta
                    )
                )
            except ValueError as exc:
                outcome.item_errors.append(f"strict transcript audit failed: {exc}")
                return outcome

            if full_ctx and replayed_item.probes_used > 0:
                outcome.item_errors.append(
                    f"item {iid} replayed probes_used={replayed_item.probes_used} > 0 which conflicts "
                    f"with run_metadata.full_context_ablation=True in {eval_path}"
                )
                return outcome

            diff = abs(replayed - reported)
            if not math.isfinite(diff):
                outcome.item_errors.append(f"non-finite diff for item {iid}")
                return outcome
            outcome.diff = diff
            if diff > tol_val:
                outcome.mismatches += 1
                outcome.item_stdout.append(
                    f"MISMATCH {iid}: reported={reported:.2f} replayed={replayed:.2f} diff={diff:.4f}"
                )

            try:
                telemetry_errors = _verify_item_telemetry(
                    rec, replayed_item, tol=tol_val
                )
            except ValueError as exc:
                outcome.item_errors.append(f"strict telemetry validation failed: {exc}")
                return outcome
            if telemetry_errors:
                outcome.item_errors.extend(telemetry_errors)
                return outcome

            diag_errors = _verify_action_derived_counts(rec, replayed_metrics)
            if diag_errors:
                outcome.item_errors.extend(diag_errors)
                return outcome

            if iid in validated_d3_counts_by_id:
                d3_bounds_errs = _validate_d3_belief_revision_bounds(
                    validated_d3_counts_by_id[iid], replayed_metrics
                )
                if d3_bounds_errs:
                    outcome.item_errors.extend(d3_bounds_errs)
                    return outcome
                expected_d3 = extract_d3_belief_revision_counts(
                    it, rec.get("transcripts") or [], replayed_metrics
                )
                if validated_d3_counts_by_id[iid] != expected_d3:
                    outcome.item_errors.append(
                        f"item {iid} d3_belief_revision mismatch: "
                        f"reported={validated_d3_counts_by_id[iid]!r} != replayed={expected_d3!r}"
                    )
                    return outcome

            outcome.replayed_item = replayed_item
            outcome.replayed_metrics = replayed_metrics
        else:
            try:
                acts = extract_actions(rec)
            except ValueError as exc:
                outcome.item_errors.append(
                    f"invalid actions for item {iid} in {eval_path}: {exc}"
                )
                return outcome
            if not acts:
                outcome.item_errors.append(
                    f"item {iid} has no saved transcripts or action_bundles in {eval_path}. "
                    "Refusing to silently replay default BALANCED actions; re-run evaluation with --save-transcripts."
                )
                return outcome

            try:
                replayed_metrics = replay_item_actions(
                    it,
                    acts,
                    runoff_samples=replay_runoff_n,
                    full_context_ablation=full_ctx,
                )
            except ValueError as exc:
                outcome.item_errors.append(f"{exc}")
                return outcome

            executed_bundles = replayed_metrics.executed_bundles
            replayed = replayed_metrics.delta_v
            diff = abs(replayed - reported)
            if not math.isfinite(diff):
                outcome.item_errors.append(f"non-finite diff for item {iid}")
                return outcome
            outcome.diff = diff
            if diff > tol_val:
                outcome.mismatches += 1
                outcome.item_stdout.append(
                    f"MISMATCH {iid}: reported={reported:.2f} replayed={replayed:.2f} diff={diff:.4f}"
                )

            if "end_runoff_val" in rec:
                reported_end = _parse_finite_float(
                    rec["end_runoff_val"], field_name=f"item {iid}.end_runoff_val"
                )
                replayed_end = replayed_metrics.end_runoff_val
                end_diff = abs(replayed_end - reported_end)
                if not math.isfinite(end_diff) or end_diff > tol_val:
                    outcome.mismatches += 1
                    outcome.item_stdout.append(
                        f"MISMATCH {iid} end_runoff_val: reported={reported_end:.2f} "
                        f"replayed={replayed_end:.2f} diff={end_diff:.4f}"
                    )

            diag_errors = _verify_action_derived_counts(rec, replayed_metrics)
            if diag_errors:
                outcome.mismatches += len(diag_errors)
                for err in diag_errors:
                    outcome.item_stderr.append(f"ERROR: {err}")

            gov_errors = _verify_governance_and_ruin(rec, replayed_metrics)
            if gov_errors:
                outcome.item_errors.extend(gov_errors)

            _, tel_errors = validate_item_telemetry_bounds(
                rec,
                replayed_metrics,
                max_tool_rounds_per_period=resolved_max_tool_rounds,
            )
            if tel_errors:
                outcome.item_errors.extend(tel_errors)

            outcome.replayed_metrics = replayed_metrics
            outcome.non_strict_pair = (rec, replayed_metrics)

        if export_submission is not None:
            compact_rec = sanitize_mapping(
                {
                    k: v
                    for k, v in rec.items()
                    if k not in ("transcripts", "action_bundles")
                }
            )
            compact_rec["action_bundles"] = executed_bundles
            raw_transcripts = rec.get("transcripts")
            if isinstance(raw_transcripts, list) and raw_transcripts:
                compact_rec["probe_counts"] = extract_probe_category_counts(
                    raw_transcripts
                )
                compact_rec["d3_belief_revision"] = extract_d3_belief_revision_counts(
                    it, raw_transcripts, replayed_metrics
                )
            elif iid in validated_probe_counts_by_id:
                compact_rec["probe_counts"] = validated_probe_counts_by_id[iid]
            if (
                "d3_belief_revision" not in compact_rec
                and iid in validated_d3_counts_by_id
            ):
                compact_rec["d3_belief_revision"] = validated_d3_counts_by_id[iid]
            outcome.compact_rec = compact_rec
        return outcome

    if workers_val > 1 and len(valid_recs) > 1:
        with ThreadPoolExecutor(max_workers=min(workers_val, len(valid_recs))) as pool:
            outcomes = list(pool.map(_verify_one_rec, valid_recs))
    else:
        outcomes = [_verify_one_rec(rec) for rec in valid_recs]

    max_diff = 0.0
    mismatches = 0
    compact_items: list[dict[str, Any]] = []
    replayed_results: list[ItemRunResult] = []
    replayed_metrics_list: list[ReplayedItemMetrics] = []
    non_strict_replayed_pairs: list[tuple[dict[str, Any], ReplayedItemMetrics]] = []

    for outcome in outcomes:
        for line in outcome.item_stdout:
            _out(line)
        for line in outcome.item_stderr:
            _err(line)
        errors.extend(outcome.item_errors)
        mismatches += outcome.mismatches
        max_diff = max(max_diff, outcome.diff)
        if outcome.replayed_item is not None:
            replayed_results.append(outcome.replayed_item)
        if outcome.replayed_metrics is not None:
            replayed_metrics_list.append(outcome.replayed_metrics)
        if outcome.non_strict_pair is not None:
            non_strict_replayed_pairs.append(outcome.non_strict_pair)
        if outcome.compact_rec is not None:
            compact_items.append(outcome.compact_rec)

    if strict_transcripts and profile is not None and not errors:
        try:
            profile_errors = _verify_profile_parity(
                profile, loaded_pack.pack_name, replayed_results, tol=tol_val
            )
        except ValueError as exc:
            errors.append(f"profile validation failed: {exc}")
        else:
            errors.extend(profile_errors)
    elif (
        not strict_transcripts
        and profile is not None
        and non_strict_replayed_pairs
        and len(non_strict_replayed_pairs) == len(valid_recs)
    ):
        try:
            non_strict_results = [
                _item_dict_to_result(
                    r,
                    items_by_id[r["item_id"]],
                    replayed=rep,
                    allow_invalid_telemetry=True,
                )
                for r, rep in non_strict_replayed_pairs
            ]
            profile_errors = _verify_profile_replay_derivable_parity(
                profile,
                loaded_pack.pack_name,
                non_strict_results,
                tol=tol_val,
                require_complete=strict_submission,
            )
        except ValueError as exc:
            errors.append(f"profile validation failed: {exc}")
        else:
            errors.extend(profile_errors)

    if errors:
        for err in errors:
            _err(f"ERROR: {err}")
        return _fail()

    exported_bytes: int | None = None
    if export_submission is not None and mismatches == 0:
        out_meta = {k: v for k, v in run_meta.items() if not k.startswith("_")}
        backend_meta = out_meta.get("backend")
        if isinstance(backend_meta, dict) and isinstance(
            backend_meta.get("base_url"), str
        ):
            sanitized_backend = dict(backend_meta)
            sanitized_backend["base_url"] = sanitize_endpoint_url(
                backend_meta["base_url"]
            )
            out_meta["backend"] = sanitized_backend
        model_args_meta = out_meta.get("model_args")
        if isinstance(model_args_meta, dict):
            out_meta["model_args"] = _sanitize_model_args(model_args_meta)
        out_meta = sanitize_mapping(out_meta)
        out_meta["pack_hash"] = loaded_pack.pack_hash
        out_meta["runoff_samples"] = runoff_n
        out_profile = profile
        if out_profile is None:
            model_name = _extract_model_name(out_meta) or "unknown"
            profile_results = (
                replayed_results
                if strict_transcripts and len(replayed_results) == len(valid_recs)
                else [
                    _item_dict_to_result(r, items_by_id[r["item_id"]], replayed=rep)
                    for r, rep in non_strict_replayed_pairs
                ]
            )
            out_profile = aggregate_causal_profile(
                model_name, loaded_pack.pack_name, profile_results
            )
        out_profile = sanitize_mapping(out_profile) if out_profile is not None else None
        submission_obj = {
            "schema_version": "spofbench_submission_v2",
            "pack_name": loaded_pack.pack_name,
            "pack_hash": loaded_pack.pack_hash,
            "run_metadata": out_meta,
            "profile": out_profile,
            "items": compact_items,
        }
        if strict_submission and not skip_privacy_scan:
            export_privacy_findings = scan_mapping(
                submission_obj, file_path=str(export_submission)
            )
            if export_privacy_findings:
                for finding in export_privacy_findings:
                    _err(f"ERROR: privacy scan finding: {finding.format_line()}")
                return _fail()
        export_submission.parent.mkdir(parents=True, exist_ok=True)
        export_submission.write_text(
            json.dumps(submission_obj, indent=2, ensure_ascii=False, allow_nan=False),
            encoding="utf-8",
        )
        exported_bytes = export_submission.stat().st_size

    status = "PASS" if mismatches == 0 else "FAIL"
    suffix = f" ({eval_path.name})" if include_eval_label else ""
    _out(
        f"[{status}] verified {len(recs)} items against {resolved_pack_path.name}: "
        f"max |ΔV_live - ΔV_replay| = {max_diff:.4f}{suffix}"
    )

    if export_submission is not None and exported_bytes is not None:
        _out(
            f"Exported compact CI-replayable submission to {export_submission} ({exported_bytes:,} bytes)"
        )

    return ReplayVerificationResult(
        returncode=0 if mismatches == 0 else 1,
        replayed_items=replayed_metrics_list,
        max_diff=max_diff,
        raw_items=recs,
        run_metadata=run_meta,
        profile=profile,
    )


def verify_and_replay_eval(
    pack_spec: str | Path,
    eval_path: Path,
    tol: float = 1e-4,
    *,
    export_submission: Path | None = None,
    expected_runoff_samples: int | None = None,
    groups: Sequence[str] | str | None = None,
    require_group: Sequence[str] | str | None = None,
    strict_transcripts: bool = False,
    strict_submission: bool = False,
    allow_full_context: bool = False,
    skip_privacy_scan: bool = False,
    pack: BenchmarkPack | None = None,
    workers: int = 1,
) -> ReplayVerificationResult:
    """Verify deterministic offline replay parity and return replayed metrics for downstream ingestion."""
    return _verify_and_replay_eval_impl(
        pack_spec,
        eval_path,
        tol=tol,
        export_submission=export_submission,
        expected_runoff_samples=expected_runoff_samples,
        groups=groups,
        require_group=require_group,
        strict_transcripts=strict_transcripts,
        strict_submission=strict_submission,
        allow_full_context=allow_full_context,
        skip_privacy_scan=skip_privacy_scan,
        pack=pack,
        workers=workers,
    )


def verify_eval(
    pack_spec: str | Path,
    eval_path: Path,
    tol: float = 1e-4,
    *,
    export_submission: Path | None = None,
    expected_runoff_samples: int | None = None,
    groups: Sequence[str] | str | None = None,
    require_group: Sequence[str] | str | None = None,
    strict_transcripts: bool = False,
    strict_submission: bool = False,
    allow_full_context: bool = False,
    skip_privacy_scan: bool = False,
    pack: BenchmarkPack | None = None,
    workers: int = 1,
) -> int:
    """Verify deterministic offline replay parity and optionally export a compact CI submission JSON."""
    res = verify_and_replay_eval(
        pack_spec,
        eval_path,
        tol=tol,
        export_submission=export_submission,
        expected_runoff_samples=expected_runoff_samples,
        groups=groups,
        require_group=require_group,
        strict_transcripts=strict_transcripts,
        strict_submission=strict_submission,
        allow_full_context=allow_full_context,
        skip_privacy_scan=skip_privacy_scan,
        pack=pack,
        workers=workers,
    )
    return res.returncode


def verify_eval_batch(
    pack_spec: str | Path,
    eval_paths: Sequence[Path],
    tol: float = 1e-4,
    *,
    export_submission: Path | None = None,
    expected_runoff_samples: int | None = None,
    groups: Sequence[str] | str | None = None,
    require_group: Sequence[str] | str | None = None,
    strict_transcripts: bool = False,
    strict_submission: bool = False,
    allow_full_context: bool = False,
    skip_privacy_scan: bool = False,
    workers: int = 1,
) -> int:
    """Verify one or more evaluation/submission files against a single loaded pack."""
    paths = [Path(p) for p in eval_paths]
    if not paths:
        print("ERROR: at least one --eval path is required", file=sys.stderr)
        return 1
    if len(paths) > 1 and export_submission is not None:
        print(
            "ERROR: --export-submission cannot be used when verifying multiple --eval files",
            file=sys.stderr,
        )
        return 1
    try:
        workers_val = _parse_strict_int(workers, field_name="workers", min_val=1)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    if len(paths) == 1:
        return verify_eval(
            pack_spec,
            paths[0],
            tol=tol,
            export_submission=export_submission,
            expected_runoff_samples=expected_runoff_samples,
            groups=groups,
            require_group=require_group,
            strict_transcripts=strict_transcripts,
            strict_submission=strict_submission,
            allow_full_context=allow_full_context,
            skip_privacy_scan=skip_privacy_scan,
            workers=workers_val,
        )

    try:
        pack_path = resolve_pack_path(pack_spec)
        shared_pack = BenchmarkPack.load(pack_path, verify=True)
    except (
        FileNotFoundError,
        OSError,
        json.JSONDecodeError,
        ValueError,
        KeyError,
    ) as exc:
        print(f"ERROR: failed to load pack {pack_spec}: {exc}", file=sys.stderr)
        return 1

    def _run_one(
        ep: Path,
    ) -> tuple[ReplayVerificationResult, list[str], list[str]]:
        out_buf: list[str] = []
        err_buf: list[str] = []
        res = _verify_and_replay_eval_impl(
            pack_spec,
            ep,
            tol=tol,
            export_submission=None,
            expected_runoff_samples=expected_runoff_samples,
            groups=groups,
            require_group=require_group,
            strict_transcripts=strict_transcripts,
            strict_submission=strict_submission,
            allow_full_context=allow_full_context,
            skip_privacy_scan=skip_privacy_scan,
            pack=shared_pack,
            pack_path=pack_path,
            workers=1,
            stdout_lines=out_buf,
            stderr_lines=err_buf,
            include_eval_label=True,
        )
        return res, out_buf, err_buf

    if workers_val > 1:
        with ThreadPoolExecutor(max_workers=min(workers_val, len(paths))) as pool:
            batch_results = list(pool.map(_run_one, paths))
    else:
        batch_results = [_run_one(p) for p in paths]

    any_failed = False
    for res, out_buf, err_buf in batch_results:
        for line in out_buf:
            print(line)
        for line in err_buf:
            print(line, file=sys.stderr)
        if res.returncode != 0:
            any_failed = True
    return 1 if any_failed else 0


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser for the `spof-bench-verify` CLI."""
    from . import __version__

    ap = argparse.ArgumentParser(
        prog="spof-bench-verify",
        description=f"Verify deterministic offline replay for a SPOF-Bench evaluation JSON or Inspect AI log (v{__version__}).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  # Verify replay parity for a local evaluation log on the bundled mini pack\n"
            "  spof-bench-verify --pack mini --eval logs/eval_run.json\n"
            "\n"
            "  # Strict leaderboard submission preflight and compact export on Core Base-64\n"
            "  spof-bench-verify --pack core --eval eval_out.json --strict-submission \\\n"
            "    --export-submission results/submissions/my-model.submission.json\n"
            "\n"
            "  # Batch-verify multiple submissions against one loaded pack using worker threads\n"
            "  spof-bench-verify --pack core --eval results/submissions/*.submission.json \\\n"
            "    --strict-submission --workers 4\n"
            "\n"
            "Companion commands:\n"
            "  spof-bench                Run tool-calling LLM agent evaluations\n"
            "  spof-bench-dm             Run System-1 Decision Model evaluations\n"
            "  spof-bench-report         Summarize evaluation logs and run paired statistical diffs\n"
            "  spof-bench-privacy-check  Scan exported submissions for leaked credentials or local paths\n"
        ),
    )
    ap.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
        help="Show the installed spof-bench package version and exit.",
    )
    ap.add_argument(
        "--pack",
        default="core",
        help="Pack alias (core, core_stress, mini, clean4t0) or frozen benchmark pack JSON path (default: core).",
    )
    ap.add_argument(
        "--eval",
        nargs="+",
        required=True,
        help="One or more evaluation JSONs (.json/.json.gz), compact submission JSONs, or Inspect AI (.eval/.json) logs to verify.",
    )
    ap.add_argument(
        "--tol", type=float, default=1e-4, help="Maximum allowed valuation difference."
    )
    ap.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Number of worker threads for batch/item replay verification (default: 1).",
    )
    ap.add_argument(
        "--expected-runoff-samples",
        type=int,
        default=None,
        help="Optional exact runoff_samples count required in eval metadata (strict int in 1..100000).",
    )
    ap.add_argument(
        "--groups",
        "--require-group",
        dest="groups",
        default=None,
        help="Optional comma-separated pack groups (e.g. 'base' or 'base,shock,reviewer_saboteur') to enforce exact item-set coverage.",
    )
    ap.add_argument(
        "--strict-transcripts",
        action="store_true",
        help=(
            "Require raw transcripts (reject compact-only action_bundles), replay every tool call through "
            "AgentHarness enforcing probe budgets, and verify per-item telemetry and profile parity."
        ),
    )
    ap.add_argument(
        "--strict-submission",
        action="store_true",
        help=(
            "Unified leaderboard submission preflight: enforces --groups base, --expected-runoff-samples 1500, "
            "--tol 1e-4, non-empty model metadata, non-null profile (synthesizing profile on --export-submission), "
            "primary-track isolation (rejecting full-context ablations unless --allow-full-context is passed), "
            "and privacy scanning (credentials, PII, and local user paths)."
        ),
    )
    ap.add_argument(
        "--allow-full-context",
        action="store_true",
        help=(
            "Allow full-context ablation submissions under --strict-submission "
            "(for verifying archived full-context ablations separately from the primary leaderboard)."
        ),
    )
    ap.add_argument(
        "--export-submission",
        default=None,
        help="Optional output path to write a compact CI-replayable submission JSON (strips verbose CoT/prose; single --eval only).",
    )
    return ap


def main(argv: list[str] | None = None) -> None:
    ap = build_parser()
    args = ap.parse_args(argv)
    exp = Path(args.export_submission) if args.export_submission else None
    eval_paths = (
        [Path(p) for p in args.eval]
        if isinstance(args.eval, list)
        else [Path(args.eval)]
    )
    raise SystemExit(
        verify_eval_batch(
            args.pack,
            eval_paths,
            tol=args.tol,
            export_submission=exp,
            expected_runoff_samples=args.expected_runoff_samples,
            groups=args.groups,
            strict_transcripts=args.strict_transcripts,
            strict_submission=args.strict_submission,
            allow_full_context=args.allow_full_context,
            workers=args.workers,
        )
    )


if __name__ == "__main__":
    main()
