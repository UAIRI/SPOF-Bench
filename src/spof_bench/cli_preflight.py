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
import os
import re
from datetime import UTC, datetime
from pathlib import Path

from .benchmark_pack import BenchmarkPack, filter_pack_items, resolve_pack_path
from .runner import (
    AnthropicBackend,
    GeminiBackend,
    LLMBackend,
    MockPersonaBackend,
    OpenAICompatibleBackend,
    _is_local_base_url,
)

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
        help="Disable saving per-period transcripts (smaller logs, but cannot pass spof-bench-verify).",
    )


def add_checkpoint_and_verbosity_args(parser: argparse.ArgumentParser) -> None:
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
        help="Suppress all progress output lines during evaluation.",
    )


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
        is_openrouter = "openrouter.ai" in eff_base_url.lower()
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
) -> str | None:
    """Validate and resolve Decision Model provider credentials upfront."""
    key_from_file = read_api_key_file(api_key_file)
    if provider == "mock":
        return key_from_file

    if provider == "openrouter":
        or_key = (
            key_from_file
            if key_from_file is not None
            else os.environ.get("OPENROUTER_API_KEY", "").strip()
        )
        if not or_key:
            raise SystemExit(
                "ERROR: OPENROUTER_API_KEY is not set and --api-key-file was not provided."
            )
        return or_key

    if provider == "jev":
        if key_from_file is not None:
            jev_key = key_from_file
        elif os.environ.get("JEV_KEY_FILE"):
            jev_key = (
                read_api_key_file(os.environ["JEV_KEY_FILE"], label="JEV_KEY_FILE")
                or ""
            )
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
    try:
        pack.items = filter_pack_items(
            pack,
            groups=groups,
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
            raise SystemExit(
                f"ERROR: --resume requested, but no matching checkpoint ({pattern}) "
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
    elif prov == "openrouter":
        if thinking_budget is not None:
            unsupported.append("--thinking-budget")
        if service_tier is not None:
            unsupported.append("--service-tier")
    elif prov == "openai":
        if thinking_budget is not None:
            unsupported.append("--thinking-budget")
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

    if unsupported:
        raise ValueError(
            f"Unsupported flag(s) for provider '{prov}': {', '.join(unsupported)}."
        )

    if prov == "mock":
        persona = (
            model
            if model in {"surface_fast", "sycophant_kpi", "frontier_multihop"}
            else "frontier_multihop"
        )
        return MockPersonaBackend(persona)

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
