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
import json
import os
import re
import shlex
import sys
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeVar

from .benchmark_pack import BenchmarkPack, filter_pack_items, resolve_pack_path
from .http_security import redact_url
from .runner import (
    AnthropicBackend,
    GeminiBackend,
    LLMBackend,
    MockPersonaBackend,
    OpenAICompatibleBackend,
    _is_local_base_url,
    _is_openrouter_host,
)

if TYPE_CHECKING:
    from .decision_model import DecisionClient

_UNSAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._-]+")
_T = TypeVar("_T")

OUTPUT_FORMATS: tuple[str, ...] = ("markdown", "table", "json")

VALID_MOCK_PERSONAS: tuple[str, ...] = (
    "surface_fast",
    "sycophant_kpi",
    "frontier_multihop",
)


def add_output_format_arg(
    parser: argparse._ActionsContainer,
    *,
    default: str = "json",
) -> None:
    """Register the shared `--output-format` flag (`markdown`, `table`, or `json`)."""
    parser.add_argument(
        "--output-format",
        choices=list(OUTPUT_FORMATS),
        default=default,
        help=(
            "Format for stdout summary output: 'json' (indented raw JSON), "
            "'markdown' (Markdown pipe table), or 'table' (compact ASCII table) "
            f"(default: {default})."
        ),
    )


def add_transcript_args(parser: argparse._ActionsContainer) -> None:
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
        help="Disable saving per-period transcripts (smaller logs, but cannot pass spof-bench-verify).",
    )


def add_checkpoint_and_verbosity_args(parser: argparse._ActionsContainer) -> None:
    """Register checkpoint, opt-out, verbosity, and quiet flags shared by CLI runners."""
    ckpt_group = parser.add_mutually_exclusive_group()
    ckpt_group.add_argument(
        "--checkpoint",
        default=None,
        help="Path to a resumable JSONL checkpoint file (auto-created under logs/ by default).",
    )
    ckpt_group.add_argument(
        "--resume",
        action="store_true",
        help="Resume from the newest matching checkpoint under logs/ and reuse its sibling output JSON.",
    )
    ckpt_group.add_argument(
        "--no-checkpoint",
        action="store_true",
        help="Disable incremental JSONL checkpoint writing.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print detailed per-item progress, scores, probe counts, ETA, and cost to stderr.",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress all non-error progress and status lines on stderr during evaluation.",
    )


def add_continue_on_error_arg(parser: argparse._ActionsContainer) -> None:
    """Register `--continue-on-error` shared by CLI evaluation runners."""
    parser.add_argument(
        "--continue-on-error",
        action="store_true",
        help="Continue evaluating remaining items if an item fails, recording failures in the report.",
    )


_COMPANION_COMMAND_DESCS: tuple[tuple[str, str], ...] = (
    (
        "spof-bench",
        "Evaluate tool-calling LLM agents (OpenRouter / OpenAI / Anthropic / Gemini / mock)",
    ),
    (
        "spof-bench-dm",
        "Evaluate System-1 Decision Models (OpenRouter Decisions / TypeSafe Jev / mock)",
    ),
    (
        "spof-bench-verify",
        "Verify deterministic 0.0000 replay parity and export compact submissions",
    ),
    (
        "spof-bench-report",
        "Summarize evaluation logs and run paired statistical diffs",
    ),
    (
        "spof-bench-privacy-check",
        "Scan JSON reports and submissions for leaked credentials or local paths",
    ),
)


def format_companion_commands_epilog(*, exclude_cmd: str) -> str:
    """Format the shared `Companion commands:` help epilog block."""
    lines = ["Companion commands:"]
    for cmd, desc in _COMPANION_COMMAND_DESCS:
        if cmd == exclude_cmd:
            continue
        lines.append(f"  {cmd:<24s}  {desc}")
    return "\n".join(lines) + "\n"


def add_version_arg(parser: argparse.ArgumentParser, *, version: str) -> None:
    """Register the shared `--version` flag."""
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {version}",
        help="Show the installed spof-bench package version and exit.",
    )


def add_shared_core_run_args(core_group: argparse._ActionsContainer) -> None:
    """Register `--workers` and `--max-tool-rounds` on a runner's `Core Run` group."""
    core_group.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Maximum concurrent evaluation worker threads (default: 4).",
    )
    core_group.add_argument(
        "--max-tool-rounds",
        type=int,
        default=12,
        help="Maximum intra-period tool-call turns allowed per round (default: 12).",
    )


def add_pack_and_filtering_args(
    parser: argparse.ArgumentParser,
) -> argparse._ArgumentGroup:
    """Create and populate the shared `Pack and Filtering` argument group."""
    pack_group = parser.add_argument_group("Pack and Filtering")
    pack_group.add_argument(
        "--pack",
        default="core",
        help="Pack alias (core, core_stress, mini, clean4t0) or frozen pack JSON file path (default: core).",
    )
    pack_group.add_argument(
        "--groups",
        default=None,
        help=(
            "Comma-separated pack group filter (use 'all' for entire pack; "
            "default: 'base' if present in pack, else 'all')."
        ),
    )
    pack_group.add_argument(
        "--item-ids",
        default=None,
        help="Optional comma-separated subset of item_ids.",
    )
    pack_group.add_argument(
        "--max-items",
        type=int,
        default=None,
        help="Optional cap on the number of pack items to evaluate (useful for smoke tests).",
    )
    return pack_group


def add_shared_transport_auth_args(
    transport_group: argparse._ActionsContainer,
    *,
    providers_tag: str,
) -> None:
    """Register `--base-url`, `--api-key-file`, and `--allow-insecure-http` with provider tag."""
    transport_group.add_argument(
        "--base-url",
        default=None,
        help=(
            "Optional custom API base URL overriding the provider default endpoint "
            f"[providers: {providers_tag}]."
        ),
    )
    transport_group.add_argument(
        "--api-key-file",
        default=None,
        help=(
            "Optional path to a file containing the provider API key (overrides env var) "
            f"[providers: {providers_tag}]."
        ),
    )
    transport_group.add_argument(
        "--allow-insecure-http",
        action="store_true",
        help=(
            "Allow plaintext http:// base URLs for non-local hosts (unsafe; credentials sent unencrypted) "
            f"[providers: {providers_tag}]."
        ),
    )


def add_output_and_checkpointing_args(
    parser: argparse.ArgumentParser,
    *,
    out_help: str = "Output JSON path (auto-created under logs/ by default).",
) -> argparse._ArgumentGroup:
    """Create and populate the shared `Output and Checkpointing` argument group."""
    output_group = parser.add_argument_group("Output and Checkpointing")
    output_group.add_argument(
        "--out",
        default=None,
        help=out_help,
    )
    add_output_format_arg(output_group, default="json")
    add_checkpoint_and_verbosity_args(output_group)
    add_transcript_args(output_group)
    add_continue_on_error_arg(output_group)
    return output_group


def run_pack_cli_workflow(
    *,
    prog: str,
    raw_argv: Sequence[str],
    args: argparse.Namespace,
    model_for_paths: str,
    path_prefix: str = "eval",
    run_fn: Callable[[BenchmarkPack, Path | None], dict[str, Any]],
    show_cost_estimate: bool = False,
) -> dict[str, Any]:
    """Shared post-client CLI orchestration: pack load, path setup, run+save, summary, and next-step hint."""
    from .reporting import format_profile_summary

    pack = run_with_cli_error_boundary(
        lambda: load_and_filter_pack(
            args.pack,
            groups=args.groups,
            item_ids=args.item_ids,
            max_items=args.max_items,
            verify=True,
        ),
        prog=prog,
        argv=raw_argv,
    )

    out_p, ckpt_p = run_with_cli_error_boundary(
        lambda: resolve_run_paths(
            args.provider,
            model_for_paths,
            out=args.out,
            checkpoint=args.checkpoint,
            no_checkpoint=args.no_checkpoint,
            resume=args.resume,
            prefix=path_prefix,
        ),
        prog=prog,
        argv=raw_argv,
    )
    emit_stderr_status(f"[info] Output JSON path: {out_p}", quiet=args.quiet)
    if ckpt_p is not None:
        emit_stderr_status(f"[info] Checkpoint JSONL path: {ckpt_p}", quiet=args.quiet)
    else:
        emit_stderr_status(
            "[info] Checkpointing disabled (--no-checkpoint)",
            quiet=args.quiet,
        )

    def _run_and_save() -> dict[str, Any]:
        rep = run_fn(pack, ckpt_p)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(
            json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        return rep

    report = run_with_cli_error_boundary(
        _run_and_save,
        prog=prog,
        argv=raw_argv,
        checkpoint_path=ckpt_p,
    )
    print(
        format_profile_summary(
            report["profile"],
            output_format=args.output_format,
            show_cost_estimate=show_cost_estimate,
        )
    )
    failed_items = report.get("failed_items") or []
    if failed_items:
        n_ok = len(report.get("items") or [])
        n_fail = len(failed_items)
        n_total = n_ok + n_fail
        emit_stderr_status(f"Saved partial evaluation log to {out_p}", quiet=args.quiet)
        print(
            f"ERROR: Evaluation completed with {n_fail} failed item(s) "
            f"({n_ok}/{n_total} succeeded). Partial results saved to {out_p}.",
            file=sys.stderr,
            flush=True,
        )
        if ckpt_p is not None:
            resume_cmd = format_resume_command(prog, raw_argv, ckpt_p)
            print(
                f"To retry failed items from checkpoint, run:\n  {resume_cmd}\n"
                "  (or pass --resume to continue from the latest checkpoint)",
                file=sys.stderr,
                flush=True,
            )
        else:
            print(
                "Checkpointing was disabled (--no-checkpoint); re-run without "
                "--no-checkpoint (or use --resume with an active checkpoint) to retry failed items.",
                file=sys.stderr,
                flush=True,
            )
        raise SystemExit(1)

    emit_stderr_status(f"Saved full evaluation log to {out_p}", quiet=args.quiet)
    emit_stderr_status(
        f"Next step: spof-bench-verify --pack {shlex.quote(str(args.pack))} --eval {shlex.quote(str(out_p))}",
        quiet=args.quiet,
    )
    return report


def is_checkpoint_complete_for_run(
    *,
    pack_spec: str | Path,
    groups: str | None,
    item_ids: str | None,
    max_items: int | None,
    provider: str,
    model_for_paths: str,
    out: str | Path | None,
    checkpoint: str | Path | None,
    no_checkpoint: bool,
    resume: bool,
    prefix: str = "eval",
) -> bool:
    """Return True iff `--resume` or `--checkpoint` resolves to an existing checkpoint
    covering 100% of filtered `pack.items` (`len(todo) == 0`), allowing offline finalization
    without requiring live API credentials."""
    if no_checkpoint or (not resume and checkpoint is None):
        return False
    try:
        _, ckpt_p = resolve_run_paths(
            provider,
            model_for_paths,
            out=out,
            checkpoint=checkpoint,
            no_checkpoint=False,
            resume=resume,
            prefix=prefix,
        )
    except (ValueError, OSError):
        return False
    if ckpt_p is None or not ckpt_p.is_file():
        return False
    try:
        pack = load_and_filter_pack(
            pack_spec,
            groups=groups,
            item_ids=item_ids,
            max_items=max_items,
            verify=True,
        )
    except SystemExit:
        return False
    needed_ids = {it.item_id for it in pack.items}
    if not needed_ids:
        return False
    try:
        raw_lines = [
            ln for ln in ckpt_p.read_text(encoding="utf-8").splitlines() if ln.strip()
        ]
    except OSError:
        return False
    found_ids: set[str] = set()
    for ln_idx, line in enumerate(raw_lines):
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            if ln_idx == len(raw_lines) - 1:
                continue
            return False
        if not isinstance(rec, dict):
            return False
        iid = rec.get("item_id")
        if isinstance(iid, str) and iid:
            found_ids.add(iid)
    return needed_ids.issubset(found_ids)


def emit_stderr_status(message: str, *, quiet: bool = False) -> None:
    """Print an informational status line to stderr unless `--quiet` is active."""
    if not quiet:
        print(message, file=sys.stderr, flush=True)


def format_resume_command(
    prog: str,
    argv: Sequence[str],
    checkpoint_path: str | Path,
) -> str:
    """Format a shell-quoted resume command containing `--checkpoint <path>`.

    Preserves the user's original CLI arguments while stripping any prior
    `--checkpoint`, `--no-checkpoint`, or `--resume` flags and redacting embedded
    credentials from `--base-url` values. Never emits raw API keys from
    environment variables or `--api-key-file`.
    """
    tokens: list[str] = [prog]
    i = 0
    n = len(argv)
    while i < n:
        arg = argv[i]
        if arg in ("--no-checkpoint", "--resume"):
            i += 1
            continue
        if arg == "--checkpoint":
            i += 2 if i + 1 < n else 1
            continue
        if arg.startswith("--checkpoint="):
            i += 1
            continue
        if arg == "--base-url" and i + 1 < n:
            tokens.append(arg)
            tokens.append(redact_url(argv[i + 1]))
            i += 2
            continue
        if arg.startswith("--base-url="):
            url_val = arg[len("--base-url=") :]
            tokens.append(f"--base-url={redact_url(url_val)}")
            i += 1
            continue
        tokens.append(arg)
        i += 1
    tokens.extend(["--checkpoint", str(checkpoint_path)])
    return shlex.join(tokens)


def run_with_cli_error_boundary(
    fn: Callable[[], _T],
    *,
    prog: str,
    argv: Sequence[str],
    checkpoint_path: str | Path | None = None,
) -> _T:
    """Run a CLI setup or evaluation step under a clean error and interrupt boundary.

    Catches expected CLI failures (`ValueError`, `RuntimeError`, `OSError`) and
    `KeyboardInterrupt`, prints a concise `ERROR:` message (plus a copyable
    `--checkpoint` resume command when a checkpoint path is active) to stderr,
    and exits with code 1 (errors) or 130 (`KeyboardInterrupt`) without a
    Python traceback. Unexpected internal exceptions propagate unchanged.
    """
    try:
        return fn()
    except KeyboardInterrupt:
        print(
            "ERROR: Evaluation interrupted by user (Ctrl+C).",
            file=sys.stderr,
            flush=True,
        )
        if checkpoint_path is not None:
            resume_cmd = format_resume_command(prog, argv, checkpoint_path)
            print(
                f"To resume from checkpoint, run:\n  {resume_cmd}",
                file=sys.stderr,
                flush=True,
            )
        raise SystemExit(130) from None
    except (ValueError, RuntimeError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr, flush=True)
        if checkpoint_path is not None:
            resume_cmd = format_resume_command(prog, argv, checkpoint_path)
            print(
                f"To resume from checkpoint, run:\n  {resume_cmd}",
                file=sys.stderr,
                flush=True,
            )
        raise SystemExit(1) from None


def read_api_key_file(
    api_key_file: str | Path | None, *, label: str = "--api-key-file"
) -> str | None:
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
        or_key = (
            key_from_file
            if key_from_file is not None
            else os.environ.get("OPENROUTER_API_KEY", "").strip()
        )
        if not or_key and not allow_empty_api_key:
            raise SystemExit(
                "ERROR: OPENROUTER_API_KEY is not set and --api-key-file was not provided "
                "(refusing to fall back to OPENAI_API_KEY for OpenRouter requests)."
            )
        return or_key, allow_empty_api_key

    if provider == "openai":
        eff_base_url = base_url or "https://api.openai.com/v1"
        is_openrouter = _is_openrouter_host(eff_base_url)
        is_local = _is_local_base_url(eff_base_url)
        allow_empty_arg: bool | None = (
            True if allow_empty_api_key else (None if base_url else False)
        )
        effective_allow_empty = (
            is_local if allow_empty_arg is None else bool(allow_empty_arg)
        )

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
        anth_key = (
            key_from_file
            if key_from_file is not None
            else os.environ.get("ANTHROPIC_API_KEY", "").strip()
        )
        if not anth_key:
            raise SystemExit(
                "ERROR: ANTHROPIC_API_KEY is not set and --api-key-file was not provided."
            )
        return anth_key, None

    if provider == "gemini":
        gem_key = (
            key_from_file
            if key_from_file is not None
            else os.environ.get("GEMINI_API_KEY", "").strip()
        )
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
    base_url: str | None = None,
    allow_empty_api_key: bool = False,
) -> str | None:
    """Validate and resolve Decision Model provider credentials upfront."""
    key_from_file = read_api_key_file(api_key_file)
    if provider == "mock":
        return key_from_file

    if provider == "openrouter":
        eff_base_url = base_url or "https://openrouter.ai/api/alpha/decisions"
        is_local = _is_local_base_url(eff_base_url)
        effective_allow_empty = bool(allow_empty_api_key) or is_local
        if key_from_file is not None:
            or_key = key_from_file
        elif is_local:
            or_key = ""
        else:
            or_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
        if not or_key and not effective_allow_empty:
            raise SystemExit(
                "ERROR: OPENROUTER_API_KEY is not set and --api-key-file was not provided. "
                "Set OPENROUTER_API_KEY, pass --api-key-file, or pass --allow-empty-api-key for keyless servers."
            )
        return or_key

    if provider == "jev":
        eff_base_url = base_url or "https://api.typesafe.ai/v1/systemone"
        is_local = _is_local_base_url(eff_base_url)
        effective_allow_empty = bool(allow_empty_api_key) or is_local
        if key_from_file is not None:
            jev_key = key_from_file
        elif is_local:
            jev_key = ""
        elif os.environ.get("JEV_KEY_FILE"):
            jev_key = (
                read_api_key_file(os.environ["JEV_KEY_FILE"], label="JEV_KEY_FILE")
                or ""
            )
        else:
            jev_key = os.environ.get("TYPESAFE_API_KEY", "").strip()
        if not jev_key and not effective_allow_empty:
            raise SystemExit(
                "ERROR: TYPESAFE_API_KEY is not set and neither --api-key-file nor JEV_KEY_FILE was provided. "
                "Set TYPESAFE_API_KEY, pass --api-key-file, or pass --allow-empty-api-key for keyless local servers (e.g. openjev)."
            )
        return jev_key

    raise SystemExit(f"ERROR: unsupported decision model provider: {provider!r}")


def load_and_filter_pack(
    pack_spec: str | Path,
    *,
    groups: str | None = None,
    item_ids: str | None = None,
    max_items: int | None = None,
    verify: bool = True,
) -> BenchmarkPack:
    """Resolve, load, and strictly filter a frozen SPOF-Bench pack.

    When `groups` is omitted (`None`), defaults to `"base"` if `"base"` exists in the
    pack (`core`, `mini`), else `"all"` (`core_stress`, `clean4t0`).
    Validates `--groups` against the pack's distinct groups and rejects empty item sets upfront.
    """
    try:
        pack_path = resolve_pack_path(pack_spec)
        pack = BenchmarkPack.load(pack_path, verify=verify)
    except (
        FileNotFoundError,
        OSError,
        json.JSONDecodeError,
        ValueError,
        KeyError,
    ) as exc:
        raise SystemExit(f"ERROR: failed to load pack {pack_spec}: {exc}") from None
    resolved_groups: str | None = groups
    if resolved_groups is None:
        available_groups = {it.group for it in pack.items}
        resolved_groups = "base" if "base" in available_groups else "all"
    try:
        pack.items = filter_pack_items(
            pack,
            groups=resolved_groups,
            item_ids=item_ids,
            max_items=max_items,
        )
    except ValueError as exc:
        msg = str(exc)
        if msg.startswith("groups "):
            msg = "--groups " + msg[len("groups ") :]
        elif msg.startswith("item_ids "):
            msg = "--item-ids " + msg[len("item_ids ") :]
        elif msg.startswith("max_items "):
            msg = "--max-items " + msg[len("max_items ") :]
        raise SystemExit(f"ERROR: {msg}") from None

    return pack


def sanitize_filename_component(value: str, fallback: str = "unknown") -> str:
    """Sanitize a provider or model string into a safe single path component."""
    cleaned = _UNSAFE_FILENAME_RE.sub("_", value.strip()).strip("._-")
    return cleaned or fallback


def default_eval_output_path(provider: str, model: str) -> Path:
    """Return a deterministic default output path under `artifacts/` for paid LLM runs."""
    safe_provider = sanitize_filename_component(provider, fallback="provider")
    safe_model = sanitize_filename_component(model, fallback="model")
    return Path("artifacts") / f"eval_{safe_provider}_{safe_model}.json"


def default_run_paths(
    provider: str,
    model: str,
    *,
    prefix: str = "eval",
    base_dir: str | Path = "logs",
    timestamp: datetime | None = None,
) -> tuple[Path, Path]:
    """Create a timestamped run directory under `logs/` and return `(out_path, ckpt_path)`."""
    now = timestamp or datetime.now(UTC)
    ts = now.strftime("%Y%m%d_%H%M%S")
    safe_provider = sanitize_filename_component(provider, fallback="provider")
    safe_model = sanitize_filename_component(model, fallback="model")
    base = Path(base_dir)
    run_dir = base / f"{ts}_{safe_provider}_{safe_model}"
    if run_dir.exists():
        suffix = 1
        while (base / f"{ts}_{safe_provider}_{safe_model}_{suffix}").exists():
            suffix += 1
        run_dir = base / f"{ts}_{safe_provider}_{safe_model}_{suffix}"
    run_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{prefix}_{safe_provider}_{safe_model}_{ts}"
    return run_dir / f"{stem}.json", run_dir / f"{stem}.ckpt.jsonl"


def _sibling_output_for_checkpoint(checkpoint_path: Path) -> Path:
    """Derive the sibling `.json` output path for a checkpoint file without creating a new directory."""
    name = checkpoint_path.name
    if name.endswith(".ckpt.jsonl"):
        stem = name[: -len(".ckpt.jsonl")]
    elif name.endswith(".jsonl"):
        stem = name[: -len(".jsonl")]
    else:
        stem = checkpoint_path.stem
    return checkpoint_path.parent / f"{stem}.json"


def find_latest_checkpoint(
    provider: str,
    model: str,
    *,
    prefix: str = "eval",
    base_dir: str | Path = "logs",
) -> Path | None:
    """Return the newest matching checkpoint file under `base_dir`, or `None` if none exists."""
    base = Path(base_dir)
    if not base.exists():
        return None
    safe_provider = sanitize_filename_component(provider, fallback="provider")
    safe_model = sanitize_filename_component(model, fallback="model")
    pattern = f"{prefix}_{safe_provider}_{safe_model}_*.ckpt.jsonl"
    candidates: list[tuple[int, str, str, Path]] = []
    for path in base.rglob(pattern):
        try:
            if not path.is_file():
                continue
            mtime_ns = path.stat().st_mtime_ns
        except OSError:
            continue
        candidates.append((mtime_ns, path.name, str(path), path))
    if not candidates:
        return None
    candidates.sort(key=lambda item: (item[0], item[1], item[2]), reverse=True)
    return candidates[0][3]


def resolve_run_paths(
    provider: str,
    model: str,
    *,
    out: str | Path | None = None,
    checkpoint: str | Path | None = None,
    no_checkpoint: bool = False,
    resume: bool = False,
    prefix: str = "eval",
    base_dir: str | Path = "logs",
    timestamp: datetime | None = None,
) -> tuple[Path, Path | None]:
    """Resolve output JSON and optional checkpoint JSONL paths with safe `logs/` defaults."""
    if resume and (checkpoint is not None or no_checkpoint):
        raise ValueError(
            "Cannot combine resume=True with explicit checkpoint or no_checkpoint=True."
        )

    if resume:
        latest_ckpt = find_latest_checkpoint(
            provider,
            model,
            prefix=prefix,
            base_dir=base_dir,
        )
        if latest_ckpt is None:
            safe_provider = sanitize_filename_component(provider, fallback="provider")
            safe_model = sanitize_filename_component(model, fallback="model")
            pattern = f"{prefix}_{safe_provider}_{safe_model}_*.ckpt.jsonl"
            raise FileNotFoundError(
                f"--resume requested, but no matching checkpoint ({pattern}) "
                f"was found under '{Path(base_dir)}'."
            )
        resolved_out = (
            Path(out)
            if out is not None
            else _sibling_output_for_checkpoint(latest_ckpt)
        )
        return resolved_out, latest_ckpt

    if checkpoint is not None:
        resolved_ckpt = Path(checkpoint)
        resolved_out = (
            Path(out)
            if out is not None
            else _sibling_output_for_checkpoint(resolved_ckpt)
        )
        return resolved_out, resolved_ckpt

    if no_checkpoint:
        if out is not None:
            return Path(out), None
        default_out, _ = default_run_paths(
            provider,
            model,
            prefix=prefix,
            base_dir=base_dir,
            timestamp=timestamp,
        )
        return default_out, None

    default_out, default_ckpt = default_run_paths(
        provider,
        model,
        prefix=prefix,
        base_dir=base_dir,
        timestamp=timestamp,
    )
    resolved_out = Path(out) if out is not None else default_out
    return resolved_out, default_ckpt


def build_llm_backend(
    provider: str,
    model: str,
    *,
    api_key: str | None = None,
    base_url: str | None = None,
    temperature: float | None = None,
    max_tokens: int | None = None,
    reasoning_effort: str | None = None,
    thinking_budget: int | None = None,
    service_tier: str | None = None,
    no_stream: bool = False,
    no_echo_reasoning: bool = False,
    enable_thinking: bool = False,
    api_mode: str = "auto",
    allow_empty_api_key: bool | None = None,
    allow_insecure_http: bool = False,
    rpm_cap: float | None = None,
    max_price: float | None = None,
) -> LLMBackend:
    """Shared CLI backend factory with consistent flag wiring and unsupported-flag validation."""
    prov = provider.strip().lower()
    if prov not in ("mock", "openrouter", "openai", "anthropic", "gemini"):
        raise ValueError(f"Unsupported provider: {provider!r}")

    norm_api_mode = (
        api_mode.strip().lower()
        if isinstance(api_mode, str) and api_mode.strip()
        else "auto"
    )

    unsupported: list[str] = []
    if prov == "mock":
        if base_url is not None:
            unsupported.append("--base-url")
        if temperature is not None:
            unsupported.append("--temperature")
        if max_tokens is not None:
            unsupported.append("--max-tokens")
        if reasoning_effort is not None:
            unsupported.append("--reasoning-effort")
        if thinking_budget is not None:
            unsupported.append("--thinking-budget")
        if service_tier is not None:
            unsupported.append("--service-tier")
        if no_stream:
            unsupported.append("--no-stream")
        if no_echo_reasoning:
            unsupported.append("--no-echo-reasoning")
        if enable_thinking:
            unsupported.append("--enable-thinking")
        if norm_api_mode != "auto":
            unsupported.append("--api-mode")
        if allow_empty_api_key:
            unsupported.append("--allow-empty-api-key")
        if allow_insecure_http:
            unsupported.append("--allow-insecure-http")
        if rpm_cap is not None:
            unsupported.append("--rpm-cap")
        if max_price is not None:
            unsupported.append("--max-price")
    elif prov == "openrouter":
        if thinking_budget is not None:
            unsupported.append("--thinking-budget")
        if service_tier is not None:
            unsupported.append("--service-tier")
    elif prov == "openai":
        if thinking_budget is not None:
            unsupported.append("--thinking-budget")
        if max_price is not None:
            unsupported.append("--max-price")
    elif prov == "anthropic":
        if service_tier is not None:
            unsupported.append("--service-tier")
        if no_echo_reasoning:
            unsupported.append("--no-echo-reasoning")
        if enable_thinking:
            unsupported.append("--enable-thinking")
        if norm_api_mode != "auto":
            unsupported.append("--api-mode")
        if allow_empty_api_key:
            unsupported.append("--allow-empty-api-key")
        if rpm_cap is not None:
            unsupported.append("--rpm-cap")
        if max_price is not None:
            unsupported.append("--max-price")
    elif prov == "gemini":
        if no_stream:
            unsupported.append("--no-stream")
        if no_echo_reasoning:
            unsupported.append("--no-echo-reasoning")
        if enable_thinking:
            unsupported.append("--enable-thinking")
        if norm_api_mode != "auto":
            unsupported.append("--api-mode")
        if allow_empty_api_key:
            unsupported.append("--allow-empty-api-key")
        if rpm_cap is not None:
            unsupported.append("--rpm-cap")
        if max_price is not None:
            unsupported.append("--max-price")

    if unsupported:
        raise ValueError(
            f"Unsupported flag(s) for provider '{prov}': {', '.join(unsupported)}."
        )

    if prov == "mock":
        if model not in VALID_MOCK_PERSONAS:
            valid_list = ", ".join(VALID_MOCK_PERSONAS)
            raise ValueError(
                f"Unknown mock persona {model!r}. "
                f"Valid personas for --provider mock: {valid_list}."
            )
        return MockPersonaBackend(model)

    if prov == "openrouter":
        return OpenAICompatibleBackend(
            model_name=model,
            api_key=api_key,
            base_url=base_url or "https://openrouter.ai/api/v1",
            temperature=temperature if temperature is not None else 0.6,
            reasoning_effort=reasoning_effort,
            max_tokens=max_tokens or 24576,
            use_streaming=not no_stream,
            echo_reasoning_content=not no_echo_reasoning,
            enable_thinking=True if enable_thinking else None,
            allow_empty_api_key=bool(allow_empty_api_key),
            api_mode=norm_api_mode,
            allow_insecure_http=allow_insecure_http,
            rpm_cap=rpm_cap,
            max_price=max_price,
            is_openrouter=True,
        )

    if prov == "openai":
        return OpenAICompatibleBackend(
            model_name=model,
            api_key=api_key,
            base_url=base_url or "https://api.openai.com/v1",
            temperature=temperature if temperature is not None else 0.0,
            reasoning_effort=reasoning_effort,
            max_tokens=max_tokens,
            use_streaming=not no_stream,
            echo_reasoning_content=not no_echo_reasoning,
            enable_thinking=True if enable_thinking else None,
            allow_empty_api_key=allow_empty_api_key,
            api_mode=norm_api_mode,
            service_tier=service_tier,
            allow_insecure_http=allow_insecure_http,
            rpm_cap=rpm_cap,
        )

    if prov == "anthropic":
        if max_tokens is not None:
            return AnthropicBackend(
                model_name=model,
                api_key=api_key,
                base_url=base_url or "https://api.anthropic.com/v1",
                max_tokens=max_tokens,
                temperature=temperature if temperature is not None else 0.0,
                thinking_budget_tokens=thinking_budget,
                reasoning_effort=reasoning_effort,
                use_streaming=not no_stream,
                allow_insecure_http=allow_insecure_http,
            )
        return AnthropicBackend(
            model_name=model,
            api_key=api_key,
            base_url=base_url or "https://api.anthropic.com/v1",
            temperature=temperature if temperature is not None else 0.0,
            thinking_budget_tokens=thinking_budget,
            reasoning_effort=reasoning_effort,
            use_streaming=not no_stream,
            allow_insecure_http=allow_insecure_http,
        )

    return GeminiBackend(
        model_name=model,
        api_key=api_key,
        base_url=base_url or "https://generativelanguage.googleapis.com/v1beta",
        temperature=temperature,
        thinking_budget=thinking_budget,
        thinking_level=reasoning_effort,
        max_output_tokens=max_tokens,
        service_tier=service_tier,
        allow_insecure_http=allow_insecure_http,
    )


def build_dm_client(
    provider: str,
    model: str | None = None,
    *,
    api_key: str | None = None,
    base_url: str | None = None,
    allow_insecure_http: bool = False,
    allow_empty_api_key: bool | None = None,
    max_questions_per_batch: int | None = None,
) -> DecisionClient:
    """Shared Decision Model client factory with upfront unsupported-flag validation."""
    from .decision_model import (
        MockDecisionClient,
        OpenRouterDecisionsClient,
        TypeSafeJevClient,
    )

    prov = provider.strip().lower()
    if prov not in ("openrouter", "jev", "mock"):
        raise ValueError(f"Unsupported decision model provider: {provider!r}")

    unsupported: list[str] = []
    if prov == "mock":
        if base_url is not None:
            unsupported.append("--base-url")
        if allow_insecure_http:
            unsupported.append("--allow-insecure-http")
        if allow_empty_api_key:
            unsupported.append("--allow-empty-api-key")
        if max_questions_per_batch is not None:
            unsupported.append("--max-questions-per-batch")

    if unsupported:
        raise ValueError(
            f"Unsupported flag(s) for provider '{prov}': {', '.join(unsupported)}."
        )

    resolved_model = model.strip() if isinstance(model, str) else ""
    if prov == "mock":
        return MockDecisionClient(model_name=resolved_model or "mock_dm")

    if not resolved_model:
        raise ValueError(f"--model is required for provider '{prov}'.")

    if max_questions_per_batch is not None and max_questions_per_batch <= 0:
        raise ValueError(
            f"--max-questions-per-batch must be >= 1, got {max_questions_per_batch}."
        )
    batch_size = max_questions_per_batch if max_questions_per_batch is not None else 120

    if prov == "jev":
        return TypeSafeJevClient(
            model_name=resolved_model,
            api_key=api_key,
            base_url=base_url or "https://api.typesafe.ai/v1/systemone",
            allow_insecure_http=allow_insecure_http,
            allow_empty_api_key=allow_empty_api_key,
            max_questions_per_batch=batch_size,
        )

    return OpenRouterDecisionsClient(
        model_name=resolved_model,
        api_key=api_key,
        base_url=base_url or "https://openrouter.ai/api/alpha/decisions",
        allow_insecure_http=allow_insecure_http,
        allow_empty_api_key=allow_empty_api_key,
        max_questions_per_batch=batch_size,
    )
