#!/usr/bin/env python3
"""Verify and ingest a compact SPOF-Bench v0.7.x submission into results/leaderboard_v0.7.json,
site/data/benchmark_data.json, results/model_registry.json, and site/llms.txt.

Workflow:
  1. Verifies deterministic offline replay parity (`max |ΔV_live - ΔV_replay| == 0.0000`,
     exact Core Base-64 coverage, all 17 action-derived diagnostic counts, governance/ruin
     parity, and strict telemetry bounds) via `spof_bench.verify_replay` / `spof_bench.replay_metrics`.
  2. Recomputes all leaderboard top-level and per-split (`all` / `d2` / `d3` / `cold`) metrics
     through the shared `scripts/leaderboard_metrics.py` engine (preserving canonical v0.7
     profile rounding and legacy v1 telemetry fallbacks when applicable) and attaches paired
     Full-Context `info_rent_*` statistics when a paired run exists.
  3. Enforces Full-Context Mode A isolation: full-context ablations are rejected from primary
     `v07_models` unless `--full-context` is explicitly passed (routing solely to
     `v07_fullctx_models` without touching `v07_models` or `pairwise_choice_a`).
  4. For primary submissions, recomputes `pairwise_choice_a` across all paired submissions via
     `spof_bench.stats`, updates `results/model_registry.json`, atomically writes identical JSON
     to both `results/leaderboard_v0.7.json` and `site/data/benchmark_data.json`, and regenerates
     `site/llms.txt`.
"""

from __future__ import annotations

import argparse
import importlib.util
import inspect
import json
import os
import re
import sys
import tempfile
import zipfile
import zlib
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from spof_bench.benchmark_pack import BenchmarkPack, resolve_pack_path
from spof_bench.privacy import scan_json_file, scan_mapping, scan_text
from spof_bench.replay_metrics import ReplayedItemMetrics
from spof_bench.stats import compute_pairwise_choice_a
from spof_bench.verify_replay import verify_and_replay_eval

if TYPE_CHECKING:
    from leaderboard_metrics import (
        INFO_RENT_KEYS,
        REQUIRED_DM_KEYS,
        REQUIRED_SPLIT_KEYS,
        REQUIRED_TOP_LEVEL_KEYS,
        build_leaderboard_entry,
        compute_paired_info_rent,
    )
    from leaderboard_metrics import (
        compute_pct_bal_ref as _compute_pct_bal_ref,
    )
    from leaderboard_metrics import (
        compute_probe_shares as _compute_probe_shares,
    )
    from leaderboard_metrics import (
        compute_split_metrics as _split_metrics,
    )
    from leaderboard_metrics import (
        extract_item_d3_counts as _extract_item_d3_counts,
    )
    from leaderboard_metrics import (
        extract_item_probe_counts as _extract_item_probe_counts,
    )
    from leaderboard_metrics import (
        resolve_contained_path as _resolve_contained_path,
    )
    from leaderboard_metrics import (
        validate_leaderboard_entry as validate_leaderboard_entry,
    )
    from leaderboard_metrics import (
        validate_safe_slug as _validate_safe_slug,
    )
else:
    try:
        from leaderboard_metrics import (
            INFO_RENT_KEYS,
            REQUIRED_DM_KEYS,
            REQUIRED_SPLIT_KEYS,
            REQUIRED_TOP_LEVEL_KEYS,
            build_leaderboard_entry,
            compute_paired_info_rent,
            validate_leaderboard_entry,
        )
        from leaderboard_metrics import (
            compute_pct_bal_ref as _compute_pct_bal_ref,
        )
        from leaderboard_metrics import (
            compute_probe_shares as _compute_probe_shares,
        )
        from leaderboard_metrics import (
            compute_split_metrics as _split_metrics,
        )
        from leaderboard_metrics import (
            extract_item_d3_counts as _extract_item_d3_counts,
        )
        from leaderboard_metrics import (
            extract_item_probe_counts as _extract_item_probe_counts,
        )
        from leaderboard_metrics import (
            resolve_contained_path as _resolve_contained_path,
        )
        from leaderboard_metrics import (
            validate_safe_slug as _validate_safe_slug,
        )
    except ModuleNotFoundError:
        _lm_mod = sys.modules.get("leaderboard_metrics")
        if _lm_mod is None:
            _lm_path = Path(__file__).resolve().parent / "leaderboard_metrics.py"
            _lm_spec = importlib.util.spec_from_file_location(
                "leaderboard_metrics", _lm_path
            )
            if _lm_spec is None or _lm_spec.loader is None:
                raise RuntimeError(f"Could not load {_lm_path}") from None
            _lm_mod = importlib.util.module_from_spec(_lm_spec)
            sys.modules["leaderboard_metrics"] = _lm_mod
            _lm_spec.loader.exec_module(_lm_mod)
        INFO_RENT_KEYS = _lm_mod.INFO_RENT_KEYS
        REQUIRED_DM_KEYS = _lm_mod.REQUIRED_DM_KEYS
        REQUIRED_SPLIT_KEYS = _lm_mod.REQUIRED_SPLIT_KEYS
        REQUIRED_TOP_LEVEL_KEYS = _lm_mod.REQUIRED_TOP_LEVEL_KEYS
        build_leaderboard_entry = _lm_mod.build_leaderboard_entry
        compute_paired_info_rent = _lm_mod.compute_paired_info_rent
        validate_leaderboard_entry = _lm_mod.validate_leaderboard_entry
        _compute_pct_bal_ref = _lm_mod.compute_pct_bal_ref
        _compute_probe_shares = _lm_mod.compute_probe_shares
        _split_metrics = _lm_mod.compute_split_metrics
        _extract_item_d3_counts = _lm_mod.extract_item_d3_counts
        _extract_item_probe_counts = _lm_mod.extract_item_probe_counts
        _resolve_contained_path = _lm_mod.resolve_contained_path
        _validate_safe_slug = _lm_mod.validate_safe_slug

_HEX_COLOR_RE = re.compile(r"^#[0-9a-fA-F]{6}$")


def _validate_model_key(value: str) -> str:
    try:
        return _validate_safe_slug(value, label="--key")
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def _validate_hex_color(value: str) -> str:
    if not _HEX_COLOR_RE.fullmatch(value):
        raise argparse.ArgumentTypeError(
            f"Invalid --color {value!r}: must match ^#[0-9a-fA-F]{{6}}$ (e.g. #38bdf8)."
        )
    return value


def _split_fullctx_keys(raw_key: str) -> tuple[str, str]:
    """Return ``(base_key, fullctx_key)`` for a ``--full-context`` ingestion key."""
    safe_key = _validate_safe_slug(raw_key, label="--key")
    if safe_key.endswith("-fc"):
        candidate_base = safe_key.removesuffix("-fc")
        try:
            base_key = _validate_safe_slug(candidate_base, label="base model key")
        except ValueError:
            base_key = safe_key
        return base_key, safe_key
    return safe_key, f"{safe_key}-fc"


def atomic_write_text(target: Path, content: str) -> None:
    """Atomically write UTF-8 text to ``target`` via a same-directory temporary file."""
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(target.parent), prefix=f".{target.name}.", suffix=".tmp"
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(content)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, target)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def _load_render_llms_txt() -> Any:
    """Load ``render_llms_txt`` from sibling ``scripts/build_site_data.py``."""
    build_script = Path(__file__).resolve().parent / "build_site_data.py"
    spec = importlib.util.spec_from_file_location("_spof_build_site_data", build_script)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load {build_script}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.render_llms_txt


def _resolve_primary_submission_path(
    key: str,
    *,
    existing_registry_entry: dict[str, Any] | None,
    submissions_dir: Path,
) -> Path | None:
    """Locate a primary interactive submission JSON for ``key`` if present."""
    safe_key = _validate_safe_slug(key, label="model key")
    cwd_base = Path.cwd().resolve()
    candidates: list[Path] = []
    if isinstance(existing_registry_entry, dict) and existing_registry_entry.get(
        "submission_file"
    ):
        reg_sub_raw = str(existing_registry_entry["submission_file"])
        reg_sub = _resolve_contained_path(
            cwd_base, reg_sub_raw, label=f"registry submission_file for {safe_key}"
        )
        candidates.append(reg_sub)
        candidates.append(
            _resolve_contained_path(
                submissions_dir,
                _validate_safe_slug(
                    reg_sub.name, label=f"registry submission filename for {safe_key}"
                ),
                label=f"submissions_dir entry for {safe_key}",
            )
        )
    candidates.append(
        _resolve_contained_path(
            submissions_dir,
            f"{safe_key}.submission.json",
            label=f"submission path for {safe_key}",
        )
    )
    if safe_key.endswith("-dm"):
        stripped_key = _validate_safe_slug(
            safe_key.removesuffix("-dm"), label=f"stripped model key for {safe_key}"
        )
        candidates.append(
            _resolve_contained_path(
                submissions_dir,
                f"{stripped_key}.submission.json",
                label=f"submission path for {stripped_key}",
            )
        )
    return next((p for p in candidates if p.is_file()), None)


def _resolve_submission_items_for_pairwise(
    models: list[dict[str, Any]],
    *,
    ingested_key: str,
    ingested_items: list[dict[str, Any]],
    registry_models: dict[str, dict[str, Any]],
    submissions_dir: Path,
) -> dict[str, list[dict[str, Any]]] | None:
    """Load per-item submission records for all models in ``models`` for pairwise stats."""
    items_by_key: dict[str, list[dict[str, Any]]] = {ingested_key: ingested_items}
    for m in models:
        mkey = _validate_safe_slug(str(m["key"]), label="model key")
        if mkey == ingested_key:
            continue
        sub_path = _resolve_primary_submission_path(
            mkey,
            existing_registry_entry=registry_models.get(mkey),
            submissions_dir=submissions_dir,
        )
        if sub_path is None:
            return None
        sub_data = json.loads(sub_path.read_text(encoding="utf-8"))
        items_by_key[mkey] = list(sub_data.get("items", []))
    if not items_by_key:
        return None
    common_ids: set[str] | None = None
    for item_list in items_by_key.values():
        ids = {str(it["item_id"]) for it in item_list if "item_id" in it}
        common_ids = ids if common_ids is None else (common_ids & ids)
        if not common_ids:
            return None
    return items_by_key


def _resolve_fullctx_submission_path(
    key: str,
    *,
    existing_registry_entry: dict[str, Any] | None,
    submissions_fullctx_dir: Path,
) -> Path | None:
    """Locate a paired full-context submission JSON for a Decision Model key if present."""
    safe_key = _validate_safe_slug(key, label="model key")
    cwd_base = Path.cwd().resolve()
    candidates: list[Path] = []
    if isinstance(existing_registry_entry, dict) and existing_registry_entry.get(
        "fullctx_submission_file"
    ):
        reg_fc_raw = str(existing_registry_entry["fullctx_submission_file"])
        reg_fc = _resolve_contained_path(
            cwd_base, reg_fc_raw, label=f"fullctx_submission_file for {safe_key}"
        )
        candidates.append(reg_fc)
        candidates.append(
            _resolve_contained_path(
                submissions_fullctx_dir,
                _validate_safe_slug(
                    reg_fc.name, label=f"fullctx submission filename for {safe_key}"
                ),
                label=f"submissions_fullctx_dir entry for {safe_key}",
            )
        )
    candidates.append(
        _resolve_contained_path(
            submissions_fullctx_dir,
            f"{safe_key}.submission.json",
            label=f"fullctx submission path for {safe_key}",
        )
    )
    if safe_key.endswith("-dm"):
        stripped_key = _validate_safe_slug(
            safe_key.removesuffix("-dm"), label=f"stripped model key for {safe_key}"
        )
        candidates.append(
            _resolve_contained_path(
                submissions_fullctx_dir,
                f"{stripped_key}.submission.json",
                label=f"fullctx submission path for {stripped_key}",
            )
        )
    return next((p for p in candidates if p.is_file()), None)


def _serialize_replayed_items(
    replayed_items: Sequence[ReplayedItemMetrics],
) -> list[dict[str, Any]]:
    """Serialize verified ``ReplayedItemMetrics`` into canonical item dicts for stats and info-rent."""
    return [
        {
            "item_id": r.item_id,
            "group": r.group,
            "tier": r.tier,
            "cold_triage": bool(r.cold_triage),
            "delta_v": float(r.delta_v),
            "end_runoff_val": float(r.end_runoff_val),
            "ruined": bool(r.ruined),
            **r.diagnostic_counts(),
        }
        for r in replayed_items
    ]


def _normalize_registry_submission_path(sub_path: Path, *, target_key: str) -> str:
    """Return a repository-relative or safe basename submission path without leaking local directories."""
    sub_resolved = sub_path.resolve()
    repo_root = Path(__file__).resolve().parent.parent
    try:
        rel_repo = sub_resolved.relative_to(repo_root).as_posix()
        if rel_repo and not Path(rel_repo).is_absolute():
            return rel_repo
    except ValueError:
        pass

    cwd_resolved = Path.cwd().resolve()
    if cwd_resolved != cwd_resolved.parent:
        try:
            rel_cwd = sub_resolved.relative_to(cwd_resolved).as_posix()
            if (
                rel_cwd
                and not Path(rel_cwd).is_absolute()
                and not scan_text(f"/{rel_cwd}")
            ):
                return rel_cwd
        except ValueError:
            pass

    raw_name = sub_path.name
    try:
        safe_name = _validate_safe_slug(raw_name, label="submission filename")
    except ValueError:
        safe_name = ""
    if safe_name and not scan_text(safe_name):
        return safe_name
    return f"{target_key}.submission.json"


def _attach_info_rent_if_paired(
    entry: dict[str, Any],
    *,
    verified_items: list[dict[str, Any]],
    lb: dict[str, Any],
    existing_registry_entry: dict[str, Any] | None,
    submissions_fullctx_dir: Path,
    prior_entry: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Compute or preserve paired Full-Context minus Interactive info-rent fields on ``entry``."""
    if not entry.get("is_decision_model") or entry.get("is_full_context"):
        return None

    fc_path = _resolve_fullctx_submission_path(
        str(entry["key"]),
        existing_registry_entry=existing_registry_entry,
        submissions_fullctx_dir=submissions_fullctx_dir,
    )
    if fc_path is not None:
        fc_sub = json.loads(fc_path.read_text(encoding="utf-8"))
        fc_items = list(fc_sub.get("items", []))
        rent_fields = compute_paired_info_rent(
            interactive_items=verified_items,
            fullctx_items=fc_items,
            interactive_base_delta_v=float(entry["base_delta_v"]),
            fullctx_profile=fc_sub.get("profile"),
        )
        if rent_fields is not None:
            entry.update(rent_fields)
            fc_key = f"{entry['key']}-fc"
            for fc_model in lb.get("v07_fullctx_models", []):
                if isinstance(fc_model, dict) and fc_model.get("key") == fc_key:
                    fc_model.update(rent_fields)
            return rent_fields

    if isinstance(prior_entry, dict) and all(k in prior_entry for k in INFO_RENT_KEYS):
        if prior_entry.get("base_delta_v") == entry.get("base_delta_v"):
            preserved = {k: prior_entry[k] for k in INFO_RENT_KEYS}
            entry.update(preserved)
            return preserved
    return None


def _attach_info_rent_for_fullctx(
    entry: dict[str, Any],
    *,
    base_key: str,
    verified_items: list[dict[str, Any]],
    lb: dict[str, Any],
    existing_registry_entry: dict[str, Any] | None,
    submissions_dir: Path,
    prior_fc_entry: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Attach paired info-rent fields to a full-context entry without mutating ``v07_models``."""
    if not entry.get("is_decision_model") or not entry.get("is_full_context"):
        return None

    paired_primary = next(
        (
            m
            for m in lb.get("v07_models", [])
            if isinstance(m, dict) and m.get("key") == base_key
        ),
        None,
    )
    if paired_primary is not None:
        int_path = _resolve_primary_submission_path(
            base_key,
            existing_registry_entry=existing_registry_entry,
            submissions_dir=submissions_dir,
        )
        if int_path is not None:
            int_sub = json.loads(int_path.read_text(encoding="utf-8"))
            int_items = list(int_sub.get("items", []))
            rent_fields = compute_paired_info_rent(
                interactive_items=int_items,
                fullctx_items=verified_items,
                interactive_base_delta_v=float(paired_primary["base_delta_v"]),
                fullctx_entry=entry,
            )
            if rent_fields is not None:
                entry.update(rent_fields)
                return rent_fields

    if isinstance(prior_fc_entry, dict) and all(
        k in prior_fc_entry for k in INFO_RENT_KEYS
    ):
        if prior_fc_entry.get("base_delta_v") == entry.get("base_delta_v"):
            preserved = {k: prior_fc_entry[k] for k in INFO_RENT_KEYS}
            entry.update(preserved)
            return preserved
    return None


def _build_registry_entry(
    entry: dict[str, Any],
    *,
    submission_file: str,
    existing_registry_entry: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build or update a model registry entry preserving legacy & dual-track metadata."""
    existing_legacy = (
        existing_registry_entry.get("legacy_telemetry")
        if isinstance(existing_registry_entry, dict)
        else None
    ) or {}
    splits_legacy: dict[str, dict[str, Any]] = {}
    for sp_name, sp_val in entry.get("splits", {}).items():
        splits_legacy[sp_name] = {
            "underlying_probe_pct": sp_val.get("underlying_probe_pct"),
            "vendor_probe_pct": sp_val.get("vendor_probe_pct"),
            "relay_probe_pct": sp_val.get("relay_probe_pct"),
            "memo_probe_pct": sp_val.get("memo_probe_pct"),
        }
    legacy_telemetry: dict[str, Any] = {
        "early_exits_degraded": entry.get("early_exits_degraded"),
        "early_exit_precision": entry.get("early_exit_precision"),
        "mitigate_active_degraded": entry.get("mitigate_active_degraded"),
        "mitigate_precision": entry.get("mitigate_precision"),
        "vendor_probe_pct": entry.get("vendor_probe_pct"),
        "relay_probe_pct": entry.get("relay_probe_pct"),
        "memo_probe_pct": entry.get("memo_probe_pct"),
        "underlying_probe_pct": entry.get("underlying_probe_pct"),
        "d3_reprobe_pct": entry.get("d3_reprobe_pct"),
        "d3_nb_revision_pct": entry.get("d3_nb_revision_pct"),
        "splits": splits_legacy,
    }
    if entry.get("is_decision_model"):
        legacy_telemetry["active_precision"] = entry.get("active_precision")
        legacy_telemetry["active_deg_handled"] = entry.get("active_deg_handled")
    # Preserve any non-null historical fields if current entry still has None
    for k, v in existing_legacy.items():
        if k == "splits":
            continue
        if legacy_telemetry.get(k) is None and v is not None:
            legacy_telemetry[k] = v

    reg_entry: dict[str, Any] = {
        "key": entry["key"],
        "submission_file": submission_file,
    }
    if isinstance(existing_registry_entry, dict) and existing_registry_entry.get(
        "fullctx_submission_file"
    ):
        reg_entry["fullctx_submission_file"] = existing_registry_entry[
            "fullctx_submission_file"
        ]
    reg_entry.update(
        {
            "label": entry["label"],
            "family": entry["family"],
            "edition": entry["edition"],
            "is_decision_model": bool(entry["is_decision_model"]),
            "is_full_context": bool(entry["is_full_context"]),
            "is_reasoning": bool(entry["is_reasoning"]),
            "profile_tag": entry["profile_tag"],
            "profile_tag_zh": entry["profile_tag_zh"],
            "color": entry["color"],
            "summary": entry["summary"],
            "summary_zh": entry["summary_zh"],
        }
    )
    if isinstance(existing_registry_entry, dict):
        for fc_meta_key in (
            "fullctx_profile_tag",
            "fullctx_profile_tag_zh",
            "fullctx_summary",
            "fullctx_summary_zh",
        ):
            if fc_meta_key in existing_registry_entry:
                reg_entry[fc_meta_key] = existing_registry_entry[fc_meta_key]
    reg_entry["est_usd"] = entry.get("est_usd")
    reg_entry["est_rmb"] = entry.get("est_rmb")
    if isinstance(existing_registry_entry, dict):
        for price_key in ("price_in_per_m", "price_out_per_m"):
            if price_key in existing_registry_entry:
                reg_entry[price_key] = existing_registry_entry[price_key]
    reg_entry["legacy_telemetry"] = legacy_telemetry
    return reg_entry


def _build_fullctx_standalone_registry_entry(
    entry: dict[str, Any],
    *,
    submission_file: str,
    existing_entry: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a standalone full-context registry record stored outside primary ``models``."""
    reg_entry: dict[str, Any] = {
        "key": entry["key"],
        "submission_file": submission_file,
        "label": entry["label"],
        "family": entry["family"],
        "edition": entry["edition"],
        "is_decision_model": bool(entry["is_decision_model"]),
        "is_full_context": True,
        "is_reasoning": bool(entry["is_reasoning"]),
        "profile_tag": entry["profile_tag"],
        "profile_tag_zh": entry["profile_tag_zh"],
        "color": entry["color"],
        "summary": entry["summary"],
        "summary_zh": entry["summary_zh"],
        "est_usd": entry.get("est_usd"),
        "est_rmb": entry.get("est_rmb"),
    }
    if isinstance(existing_entry, dict):
        for price_key in ("price_in_per_m", "price_out_per_m"):
            if price_key in existing_entry:
                reg_entry[price_key] = existing_entry[price_key]
    return reg_entry


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        description="Verify and ingest a SPOF-Bench v0.7.x submission JSON."
    )
    ap.add_argument(
        "--submission", required=True, help="Path to replayable submission/eval JSON."
    )
    ap.add_argument(
        "--leaderboard",
        default="results/leaderboard_v0.7.json",
        help="Target leaderboard JSON.",
    )
    ap.add_argument(
        "--site-data",
        default=None,
        help=(
            "Site benchmark_data.json path kept synchronized with --leaderboard "
            "(defaults to site/data/benchmark_data.json when updating results/leaderboard_v0.7.json)."
        ),
    )
    ap.add_argument(
        "--registry",
        default=None,
        help=(
            "Model registry JSON path (reads results/model_registry.json by default for legacy "
            "fallbacks; writes back when --registry is passed or updating results/leaderboard_v0.7.json)."
        ),
    )
    ap.add_argument(
        "--submissions-dir",
        default="results/submissions",
        help="Directory containing committed *.submission.json files for pairwise recomputation.",
    )
    ap.add_argument(
        "--submissions-fullctx-dir",
        default="results/submissions_fullctx",
        help="Directory containing paired Full-Context *.submission.json files for DM info-rent calculation.",
    )
    ap.add_argument(
        "--llms-txt",
        default=None,
        help=(
            "Path to generated llms.txt (defaults to site/llms.txt when updating "
            "results/leaderboard_v0.7.json)."
        ),
    )
    ap.add_argument(
        "--pack", default="core", help="Frozen pack alias or path (default: core)."
    )
    ap.add_argument(
        "--key",
        required=True,
        type=_validate_model_key,
        help="Unique model slug key, e.g. claude-opus-5.5.",
    )
    ap.add_argument("--label", required=True, help="Display label on leaderboard.")
    ap.add_argument("--family", required=True, help="Model organization / family name.")
    ap.add_argument("--edition", default="llm", choices=["llm", "decision_model"])
    ap.add_argument(
        "--full-context",
        action="store_true",
        help=(
            "Ingest a Full-Context Mode A ablation into v07_fullctx_models instead of "
            "the primary matched-budget v07_models leaderboard."
        ),
    )
    ap.add_argument(
        "--non-reasoning",
        action="store_true",
        help="Mark an LLM submission as non-reasoning (is_reasoning=false).",
    )
    ap.add_argument(
        "--color",
        default="#38bdf8",
        type=_validate_hex_color,
        help="Hex plot color (#RRGGBB).",
    )
    ap.add_argument("--tag", default="External Submission", help="Short English tag.")
    ap.add_argument("--tag-zh", default="外部提交模型", help="Short Chinese tag.")
    ap.add_argument(
        "--summary",
        default="Replay-verified Core Base-64 external submission.",
        help="English summary.",
    )
    ap.add_argument(
        "--summary-zh",
        default="通过离线重放校验的 Core Base-64 外部提交结果。",
        help="Chinese summary.",
    )
    ap.add_argument(
        "--est-usd",
        type=float,
        default=None,
        help="Optional override for estimated USD cost.",
    )
    ap.add_argument(
        "--est-rmb",
        type=float,
        default=None,
        help="Optional override for estimated RMB cost.",
    )
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="Verify and print computed entry without writing.",
    )
    args = ap.parse_args(argv)

    sub_path = Path(args.submission)

    cli_metadata = {
        "key": args.key,
        "label": args.label,
        "family": args.family,
        "tag": args.tag,
        "tag_zh": args.tag_zh,
        "summary": args.summary,
        "summary_zh": args.summary_zh,
    }
    privacy_findings = scan_mapping(cli_metadata, file_path="cli_args")
    try:
        privacy_findings.extend(scan_json_file(sub_path))
    except (
        FileNotFoundError,
        OSError,
        zipfile.BadZipFile,
        zlib.error,
        EOFError,
        json.JSONDecodeError,
        ValueError,
    ) as exc:
        print(f"ERROR: failed to scan submission {sub_path}: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
    if privacy_findings:
        print(
            f"ERROR: privacy scan rejected submission/metadata with {len(privacy_findings)} finding(s):",
            file=sys.stderr,
        )
        for finding in privacy_findings:
            print(f"  - {finding.format_line()}", file=sys.stderr)
        raise SystemExit(1)

    verify_params = inspect.signature(verify_and_replay_eval).parameters
    verify_kwargs: dict[str, Any] = {
        "tol": 1e-4,
        "require_group": "base",
        "strict_submission": True,
    }
    if "skip_privacy_scan" in verify_params:
        verify_kwargs["skip_privacy_scan"] = True
    if args.full_context and "allow_full_context" in verify_params:
        verify_kwargs["allow_full_context"] = True
    verify_res = verify_and_replay_eval(
        args.pack,
        sub_path,
        **verify_kwargs,
    )
    if verify_res.returncode != 0:
        raise SystemExit(verify_res.returncode)

    pack = BenchmarkPack.load(resolve_pack_path(args.pack), verify=True)
    lb_path = Path(args.leaderboard)
    lb = json.loads(lb_path.read_text(encoding="utf-8"))

    default_registry_path = Path("results/model_registry.json")
    registry_read_path = (
        Path(args.registry) if args.registry is not None else default_registry_path
    )
    registry_data: dict[str, Any] = {
        "schema_version": "spofbench_model_registry_v1",
        "updated": lb.get("site", {}).get("updated", "2026-12-14"),
        "models": {},
    }
    if registry_read_path.is_file():
        registry_data = json.loads(registry_read_path.read_text(encoding="utf-8"))
    registry_models: dict[str, dict[str, Any]] = dict(registry_data.get("models") or {})
    registry_fc_models: dict[str, dict[str, Any]] = dict(
        registry_data.get("fullctx_models") or {}
    )

    if args.full_context:
        base_key, target_key = _split_fullctx_keys(args.key)
        existing_reg_entry = registry_models.get(base_key) or registry_fc_models.get(
            target_key
        )
        prior_fc_entry = next(
            (m for m in lb.get("v07_fullctx_models", []) if m.get("key") == target_key),
            None,
        )
        prior_entry = None
    else:
        base_key = args.key
        target_key = args.key
        existing_reg_entry = registry_models.get(args.key)
        prior_entry = next(
            (m for m in lb.get("v07_models", []) if m.get("key") == args.key), None
        )
        prior_fc_entry = None

    try:
        entry = build_leaderboard_entry(
            replayed_items=verify_res.replayed_items,
            raw_items=verify_res.raw_items,
            pack=pack,
            run_meta=verify_res.run_metadata,
            profile=verify_res.profile,
            max_diff=verify_res.max_diff,
            offline_baselines=lb.get("offline_baselines", []),
            key=target_key,
            label=args.label,
            family=args.family,
            edition=args.edition,
            color=args.color,
            tag=args.tag,
            tag_zh=args.tag_zh,
            summary=args.summary,
            summary_zh=args.summary_zh,
            est_usd=args.est_usd,
            est_rmb=args.est_rmb,
            existing_registry_entry=existing_reg_entry,
            non_reasoning=args.non_reasoning,
        )
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc

    is_full_ctx = bool(entry["is_full_context"])
    if is_full_ctx and not args.full_context:
        print(
            "ERROR: Full-context ablation submissions cannot enter primary v07_models "
            "(pass --full-context to ingest into v07_fullctx_models).",
            file=sys.stderr,
        )
        raise SystemExit(1)
    if args.full_context and not is_full_ctx:
        print(
            "ERROR: --full-context was specified, but this submission is not a full-context "
            "ablation (is_full_context=False); omit --full-context to ingest into primary v07_models.",
            file=sys.stderr,
        )
        raise SystemExit(1)

    verified_items = _serialize_replayed_items(verify_res.replayed_items)

    if is_full_ctx:
        _attach_info_rent_for_fullctx(
            entry,
            base_key=base_key,
            verified_items=verified_items,
            lb=lb,
            existing_registry_entry=registry_models.get(base_key),
            submissions_dir=Path(args.submissions_dir),
            prior_fc_entry=prior_fc_entry,
        )
    else:
        _attach_info_rent_if_paired(
            entry,
            verified_items=verified_items,
            lb=lb,
            existing_registry_entry=existing_reg_entry,
            submissions_fullctx_dir=Path(args.submissions_fullctx_dir),
            prior_entry=prior_entry,
        )

    if args.dry_run:
        print(json.dumps(entry, indent=2, ensure_ascii=False, allow_nan=False))
        return

    updated_str = datetime.now(UTC).strftime("%Y-%m-%d")
    lb.setdefault("site", {})["updated"] = updated_str

    if is_full_ctx:
        fc_models = [
            m for m in lb.get("v07_fullctx_models", []) if m.get("key") != target_key
        ]
        fc_models.append(entry)
        fc_models.sort(key=lambda m: float(m["base_delta_v"]), reverse=True)
        lb["v07_fullctx_models"] = fc_models
    else:
        models = [m for m in lb["v07_models"] if m["key"] != args.key]
        models.append(entry)
        models.sort(key=lambda m: float(m["base_delta_v"]), reverse=True)
        lb["v07_models"] = models

        items_by_key = _resolve_submission_items_for_pairwise(
            models,
            ingested_key=args.key,
            ingested_items=verified_items,
            registry_models=registry_models,
            submissions_dir=Path(args.submissions_dir),
        )
        if items_by_key is not None:
            lb["pairwise_choice_a"] = compute_pairwise_choice_a(models, items_by_key)

    payload = json.dumps(lb, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    atomic_write_text(lb_path, payload)
    default_lb_path = Path("results/leaderboard_v0.7.json")
    is_default_lb = lb_path.resolve() == default_lb_path.resolve()

    registry_write_path: Path | None = None
    if args.registry is not None:
        registry_write_path = Path(args.registry)
    elif is_default_lb:
        registry_write_path = default_registry_path
    if registry_write_path is not None:
        sub_rel = _normalize_registry_submission_path(sub_path, target_key=target_key)
        if is_full_ctx:
            if base_key in registry_models:
                updated_parent = dict(registry_models[base_key])
                updated_parent["fullctx_submission_file"] = sub_rel
                updated_parent["fullctx_profile_tag"] = entry["profile_tag"]
                updated_parent["fullctx_profile_tag_zh"] = entry["profile_tag_zh"]
                updated_parent["fullctx_summary"] = entry["summary"]
                updated_parent["fullctx_summary_zh"] = entry["summary_zh"]
                registry_models[base_key] = updated_parent
            else:
                registry_fc_models[target_key] = (
                    _build_fullctx_standalone_registry_entry(
                        entry,
                        submission_file=sub_rel,
                        existing_entry=registry_fc_models.get(target_key),
                    )
                )
                registry_data["fullctx_models"] = registry_fc_models
        else:
            registry_models[args.key] = _build_registry_entry(
                entry,
                submission_file=sub_rel,
                existing_registry_entry=existing_reg_entry,
            )
        registry_data["schema_version"] = "spofbench_model_registry_v1"
        registry_data["updated"] = updated_str
        registry_data["models"] = registry_models
        atomic_write_text(
            registry_write_path,
            json.dumps(registry_data, indent=2, ensure_ascii=False, allow_nan=False)
            + "\n",
        )

    site_path: Path | None = None
    if args.site_data is not None:
        site_path = Path(args.site_data)
    elif is_default_lb:
        site_path = Path("site/data/benchmark_data.json")
    if site_path is not None and site_path.resolve() != lb_path.resolve():
        atomic_write_text(site_path, payload)

    llms_path: Path | None = None
    if args.llms_txt is not None:
        llms_path = Path(args.llms_txt)
    elif is_default_lb:
        llms_path = Path("site/llms.txt")
    if llms_path is not None:
        render_llms_txt = _load_render_llms_txt()
        atomic_write_text(llms_path, render_llms_txt(lb))

    if is_full_ctx:
        target_summary = f"{len(lb.get('v07_fullctx_models', []))} full-context models"
        track_desc = "v07_fullctx_models in "
    else:
        target_summary = (
            f"{len(lb['v07_models'])} total models, "
            f"{len(lb.get('pairwise_choice_a', []))} pairs"
        )
        track_desc = ""

    if site_path is not None and site_path.resolve() != lb_path.resolve():
        print(
            f"Ingested {args.label} ({entry['base_delta_v']:+.2f}k) into {track_desc}{lb_path} "
            f"and {site_path} ({target_summary})"
        )
    else:
        print(
            f"Ingested {args.label} ({entry['base_delta_v']:+.2f}k) into {track_desc}{lb_path} "
            f"({target_summary})"
        )


if __name__ == "__main__":
    main()
