"""Shared CLI preflight validation and argument helpers for SPOF-Bench runners.

Centralizes:
  - Upfront `--api-key-file` existence/readability validation and provider credential checks
    (before pack loading or worker thread creation, never printing raw key contents).
  - Pack loading with strict `--groups`, `--item-ids`, and `--max-items` validation
    (rejecting unknown groups and zero-item runs upfront).
  - Default-on transcript saving flags (`--save-transcripts` / `--no-save-transcripts`).
  - Deterministic default output path generation for paid LLM evaluation runs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shlex
import sys
from pathlib import Path

from .benchmark_pack import BenchmarkPack, resolve_pack_path
from .runner import _is_local_base_url

_UNSAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


def add_transcript_args(parser: argparse.ArgumentParser) -> None:
    """Register default-on `--save-transcripts` with `--no-save-transcripts` opt-out."""
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--save-transcripts",
        dest="save_transcripts",
        action="store_true",
        default=True,
        help="Save full per-period transcripts in the output JSON (enabled by default for replay verification).",
    )
    group.add_argument(
        "--no-save-transcripts",
        dest="save_transcripts",
        action="store_false",
        help=(
            "Disable saving full per-period transcripts for smaller logs "
            "(compact action_bundles are still recorded for offline replay verification)."
        ),
    )


def add_checkpoint_args(parser: argparse.ArgumentParser) -> None:
    """Register automatic sibling checkpointing (`--checkpoint`) with `--no-checkpoint` opt-out."""
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--checkpoint",
        default=None,
        help="JSONL checkpoint path for resumable runs (defaults to a pack/config-scoped sibling .ckpt.jsonl).",
    )
    group.add_argument(
        "--no-checkpoint",
        action="store_true",
        default=False,
        help="Disable automatic JSONL checkpointing (for ephemeral smoke tests).",
    )


def read_api_key_file(api_key_file: str | Path | None, *, label: str = "--api-key-file") -> str | None:
    """Validate and read an API key file upfront without ever logging raw key contents."""
    if api_key_file is None:
        return None
    p = Path(api_key_file)
    if not p.exists():
        raise SystemExit(f"ERROR: {label} path does not exist: {p}")
    if p.is_dir():
        raise SystemExit(f"ERROR: {label} path is a directory, expected a file: {p}")
    try:
        return p.read_text(encoding="utf-8").strip()
    except (OSError, UnicodeDecodeError) as exc:
        raise SystemExit(f"ERROR: failed to read {label} '{p}': {exc}") from None


def resolve_llm_api_key(
    provider: str,
    *,
    api_key_file: str | Path | None = None,
    base_url: str | None = None,
    allow_empty_api_key: bool = False,
) -> tuple[str | None, bool | None]:
    """Validate and resolve LLM provider credentials upfront before loading packs or spawning threads.

    Returns `(resolved_api_key, allow_empty_flag_for_backend)`.
    """
    key_from_file = read_api_key_file(api_key_file)
    if provider == "mock":
        return key_from_file, None

    if provider == "openrouter":
        or_key = key_from_file if key_from_file is not None else os.environ.get("OPENROUTER_API_KEY", "").strip()
        if not or_key and not allow_empty_api_key:
            raise SystemExit(
                "ERROR: OPENROUTER_API_KEY is not set and --api-key-file was not provided "
                "(refusing to fall back to OPENAI_API_KEY for OpenRouter requests)."
            )
        return or_key, allow_empty_api_key

    if provider == "openai":
        eff_base_url = base_url or "https://api.openai.com/v1"
        is_openrouter = "openrouter.ai" in eff_base_url.lower()
        is_local = _is_local_base_url(eff_base_url)
        allow_empty_arg: bool | None = True if allow_empty_api_key else (None if base_url else False)
        effective_allow_empty = is_local if allow_empty_arg is None else bool(allow_empty_arg)

        if key_from_file is not None:
            resolved_key = key_from_file
        elif is_openrouter:
            resolved_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
        elif is_local:
            resolved_key = ""
        else:
            resolved_key = os.environ.get("OPENAI_API_KEY", "").strip()

        if not resolved_key and not effective_allow_empty:
            env_var = "OPENROUTER_API_KEY" if is_openrouter else "OPENAI_API_KEY"
            raise SystemExit(
                f"ERROR: {env_var} is not set and --api-key-file was not provided. "
                f"Set {env_var}, pass --api-key-file, or pass --allow-empty-api-key for keyless local servers."
            )
        return resolved_key, allow_empty_arg

    if provider == "anthropic":
        anth_key = key_from_file if key_from_file is not None else os.environ.get("ANTHROPIC_API_KEY", "").strip()
        if not anth_key:
            raise SystemExit(
                "ERROR: ANTHROPIC_API_KEY is not set and --api-key-file was not provided."
            )
        return anth_key, None

    if provider == "gemini":
        gem_key = key_from_file if key_from_file is not None else os.environ.get("GEMINI_API_KEY", "").strip()
        if not gem_key:
            raise SystemExit(
                "ERROR: GEMINI_API_KEY is not set and --api-key-file was not provided."
            )
        return gem_key, None

    raise SystemExit(f"ERROR: unsupported provider: {provider!r}")


def resolve_dm_api_key(
    provider: str,
    *,
    api_key_file: str | Path | None = None,
) -> str | None:
    """Validate and resolve Decision Model provider credentials upfront."""
    key_from_file = read_api_key_file(api_key_file)
    if provider == "mock":
        return key_from_file

    if provider == "openrouter":
        or_key = key_from_file if key_from_file is not None else os.environ.get("OPENROUTER_API_KEY", "").strip()
        if not or_key:
            raise SystemExit(
                "ERROR: OPENROUTER_API_KEY is not set and --api-key-file was not provided."
            )
        return or_key

    if provider == "jev":
        if key_from_file is not None:
            jev_key = key_from_file
        elif os.environ.get("JEV_KEY_FILE"):
            jev_key = read_api_key_file(os.environ["JEV_KEY_FILE"], label="JEV_KEY_FILE") or ""
        else:
            jev_key = os.environ.get("TYPESAFE_API_KEY", "").strip()
        if not jev_key:
            raise SystemExit(
                "ERROR: TYPESAFE_API_KEY is not set and neither --api-key-file nor JEV_KEY_FILE was provided."
            )
        return jev_key

    raise SystemExit(f"ERROR: unsupported decision model provider: {provider!r}")


def load_and_filter_pack(
    pack_spec: str | Path,
    *,
    groups: str | None = "base",
    item_ids: str | None = None,
    max_items: int | None = None,
    verify: bool = True,
) -> BenchmarkPack:
    """Resolve, load, and strictly filter a frozen SPOF-Bench pack.

    Validates `--groups` against the pack's distinct groups and rejects empty item sets upfront.
    """
    pack_path = resolve_pack_path(pack_spec)
    pack = BenchmarkPack.load(pack_path, verify=verify)
    available_groups = sorted({it.group for it in pack.items})

    if groups is not None:
        raw_groups = groups.strip()
        if not raw_groups:
            raise SystemExit(
                f"ERROR: --groups must not be empty (available groups for '{pack.pack_name}': {available_groups}; "
                "or pass --groups all)."
            )
        if raw_groups.lower() != "all":
            requested = [g.strip() for g in raw_groups.split(",") if g.strip()]
            if not requested:
                raise SystemExit(
                    f"ERROR: --groups must specify at least one group name "
                    f"(available groups for '{pack.pack_name}': {available_groups}; or pass --groups all)."
                )
            unknown = sorted(set(requested) - set(available_groups))
            if unknown:
                raise SystemExit(
                    f"ERROR: unknown group(s) {unknown} for pack '{pack.pack_name}' "
                    f"(available: {available_groups})."
                )
            keep_g = set(requested)
            pack.items = [it for it in pack.items if it.group in keep_g]

    if item_ids is not None:
        keep_ids = {x.strip() for x in item_ids.split(",") if x.strip()}
        if not keep_ids:
            raise SystemExit("ERROR: --item-ids must specify at least one item_id.")
        pack.items = [it for it in pack.items if it.item_id in keep_ids]

    if max_items is not None:
        if max_items <= 0:
            raise SystemExit(f"ERROR: --max-items must be >= 1, got {max_items}.")
        pack.items = pack.items[:max_items]

    if not pack.items:
        raise SystemExit(
            f"ERROR: no items matched filters (groups={groups!r}, item_ids={item_ids!r}) "
            f"in pack '{pack.pack_name}' (available groups: {available_groups})."
        )

    return pack


def default_eval_output_path(provider: str, model: str) -> Path:
    """Return a deterministic default output path under `artifacts/` for LLM evaluation runs."""
    safe_provider = _UNSAFE_FILENAME_RE.sub("_", provider.strip()).strip("_") or "provider"
    safe_model = _UNSAFE_FILENAME_RE.sub("_", model.strip()).strip("_") or "model"
    return Path("artifacts") / f"eval_{safe_provider}_{safe_model}.json"


def default_dm_output_path(provider: str, model: str) -> Path:
    """Return a deterministic default output path under `artifacts/` for Decision Model runs."""
    safe_provider = _UNSAFE_FILENAME_RE.sub("_", provider.strip()).strip("_") or "provider"
    safe_model = _UNSAFE_FILENAME_RE.sub("_", model.strip()).strip("_") or "model"
    return Path("artifacts") / f"eval_dm_{safe_provider}_{safe_model}.json"


def default_checkpoint_path(
    out_path: Path,
    *,
    pack_hash: str | None = None,
    model: str | None = None,
    save_transcripts: bool | None = None,
    max_tool_rounds: int | None = None,
) -> Path:
    """Return a deterministic sibling JSONL checkpoint path for an output log.

    When pack / runner configuration guard fields are provided, includes a short
    pack-hash and config-fingerprint suffix (`<out>.<pack8>.<cfg6>.ckpt.jsonl`)
    so runs across different packs or incompatible runner configs never collide
    with `BenchmarkRunner.run_pack`'s strict resume guards.
    """
    has_scope = any(v is not None for v in (pack_hash, model, save_transcripts, max_tool_rounds))
    if not has_scope:
        return out_path.with_name(f"{out_path.name}.ckpt.jsonl")
    cfg_payload = json.dumps(
        {
            "pack_hash": pack_hash,
            "model": model,
            "save_transcripts": save_transcripts,
            "max_tool_rounds": max_tool_rounds,
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    cfg_tag = hashlib.sha256(cfg_payload.encode("utf-8")).hexdigest()[:6]
    if pack_hash:
        pack_tag = _UNSAFE_FILENAME_RE.sub("", pack_hash.strip())[:8] or "pack"
        return out_path.with_name(f"{out_path.name}.{pack_tag}.{cfg_tag}.ckpt.jsonl")
    return out_path.with_name(f"{out_path.name}.{cfg_tag}.ckpt.jsonl")


def resolve_checkpoint_path(
    checkpoint: str | None,
    *,
    no_checkpoint: bool,
    out_path: Path | None,
    pack_hash: str | None = None,
    model: str | None = None,
    save_transcripts: bool | None = None,
    max_tool_rounds: int | None = None,
) -> Path | None:
    """Resolve effective JSONL checkpoint path from CLI flags and output path."""
    if no_checkpoint:
        return None
    if checkpoint:
        return Path(checkpoint)
    if out_path is not None:
        return default_checkpoint_path(
            out_path,
            pack_hash=pack_hash,
            model=model,
            save_transcripts=save_transcripts,
            max_tool_rounds=max_tool_rounds,
        )
    return None


def build_resume_command(
    *,
    prog: str,
    raw_argv: list[str] | None,
    out_path: Path | None,
    checkpoint_path: Path | None,
) -> str:
    """Build a copy-pasteable resume CLI command pointing to the checkpoint and output paths."""
    base_tokens = list(raw_argv) if raw_argv is not None else list(sys.argv[1:])
    filtered: list[str] = []
    skip_next = False
    for tok in base_tokens:
        if skip_next:
            skip_next = False
            continue
        if tok == "--no-checkpoint":
            continue
        if tok in ("--checkpoint", "--out"):
            skip_next = True
            continue
        if tok.startswith("--checkpoint=") or tok.startswith("--out="):
            continue
        filtered.append(tok)

    resume_parts = [prog, *filtered]
    if checkpoint_path is not None:
        resume_parts.extend(["--checkpoint", str(checkpoint_path)])
    if out_path is not None:
        resume_parts.extend(["--out", str(out_path)])
    return shlex.join(resume_parts)


def print_resume_hint(
    *,
    prog: str,
    raw_argv: list[str] | None,
    out_path: Path | None,
    checkpoint_path: Path | None,
) -> None:
    """Print a copy-pasteable resume command to stderr when a checkpoint is active."""
    if checkpoint_path is None:
        return
    cmd = build_resume_command(
        prog=prog,
        raw_argv=raw_argv,
        out_path=out_path,
        checkpoint_path=checkpoint_path,
    )
    print(f"\nTo resume completed work, run:\n  {cmd}", file=sys.stderr, flush=True)


def report_failures(
    *,
    prog: str,
    raw_argv: list[str] | None,
    failed_items: list[dict[str, str]],
    out_path: Path | None,
    checkpoint_path: Path | None,
    exit_on_error: bool = False,
) -> None:
    """Print failed item summaries plus a resume command to stderr (and optionally exit non-zero)."""
    if not failed_items:
        return
    failed_ids = [str(f.get("item_id", "<unknown>")) for f in failed_items]
    print(
        f"\nERROR: {len(failed_items)} item(s) failed during evaluation: {', '.join(failed_ids)}",
        file=sys.stderr,
        flush=True,
    )
    for rec in failed_items:
        iid = rec.get("item_id", "<unknown>")
        etype = rec.get("error_type", "Exception")
        emsg = rec.get("error", "")
        print(f"  - {iid}: {etype}: {emsg}", file=sys.stderr, flush=True)

    cmd = build_resume_command(
        prog=prog,
        raw_argv=raw_argv,
        out_path=out_path,
        checkpoint_path=checkpoint_path,
    )
    print(f"\nTo resume completed work, run:\n  {cmd}", file=sys.stderr, flush=True)
    if exit_on_error:
        raise SystemExit(1)


def report_failures_and_exit(
    *,
    prog: str,
    raw_argv: list[str] | None,
    failed_items: list[dict[str, str]],
    out_path: Path | None,
    checkpoint_path: Path | None,
) -> None:
    """Print failed item summaries plus a resume command to stderr and exit non-zero."""
    report_failures(
        prog=prog,
        raw_argv=raw_argv,
        failed_items=failed_items,
        out_path=out_path,
        checkpoint_path=checkpoint_path,
        exit_on_error=True,
    )
