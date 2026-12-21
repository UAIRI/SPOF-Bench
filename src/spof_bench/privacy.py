"""Zero-dependency privacy sanitizer and scanner for SPOF-Bench exports and CI.

Detects and redacts credentials (Bearer tokens, ``sk-`` API keys, provider
tokens, private key blocks), PII (email addresses, phone numbers), and local
user filesystem paths (``/Users/...``, ``/home/...``, Windows user paths).

Design guarantees:
  - Uses Python standard library only (zero third-party runtime dependencies).
  - Never prints or stores matched secret values in findings, logs, or CLI output.
  - Preserves non-matching text, numeric fields, and structured action bundles.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import zipfile
import zlib
from collections.abc import Collection
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .archive_security import (
    DEFAULT_MAX_DECOMPRESSED_BYTES,
    DEFAULT_MAX_ZIP_ENTRIES,
    DEFAULT_MAX_ZIP_ENTRY_BYTES,
    ZIP_ZSTANDARD,
    read_gzip_text_bounded,
    read_zip_entry_text_bounded,
    read_zip_zstd_entry_bytes_bounded,
    validate_zip_archive_limits,
)


@dataclass(frozen=True)
class PrivacyRule:
    """Single deterministic regex rule for privacy detection and redaction."""

    name: str
    category: str
    placeholder: str
    pattern: re.Pattern[str]


@dataclass(frozen=True)
class PrivacyFinding:
    """Metadata-only finding record (never includes the matched secret value)."""

    file_path: str
    json_path: str
    rule: str
    category: str

    def format_line(self) -> str:
        return f"{self.file_path}: {self.json_path} [{self.category}/{self.rule}]"


PRIVACY_RULES: tuple[PrivacyRule, ...] = (
    PrivacyRule(
        name="private_key_block",
        category="secret",
        placeholder="[REDACTED_SECRET]",
        pattern=re.compile(
            r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY(?: BLOCK)?-----"
            r"(?:[\s\S]*?-----END [A-Z0-9 ]*PRIVATE KEY(?: BLOCK)?-----)?"
        ),
    ),
    PrivacyRule(
        name="bearer_token",
        category="secret",
        placeholder="[REDACTED_SECRET]",
        pattern=re.compile(
            r"(?:"
            r"(?i:\bAuthorization\s*:\s*Bearer\s+[A-Za-z0-9._~+/-]{11,}[A-Za-z0-9_~+/=-]=*)"
            r"|\b[Bb][Ee][Aa][Rr][Ee][Rr]\s+"
            r"(?=[A-Za-z0-9._~+/-]{15,}[A-Za-z0-9_~+/=-])"
            r"(?=[A-Za-z0-9._~+/-]*(?:[0-9_~+=]|\.[A-Za-z0-9_-]|[a-z][A-Z]))"
            r"[A-Za-z0-9._~+/-]{15,}[A-Za-z0-9_~+/=-]=*"
            r")"
        ),
    ),
    PrivacyRule(
        name="basic_auth",
        category="secret",
        placeholder="[REDACTED_SECRET]",
        pattern=re.compile(r"(?i)\bAuthorization\s*:\s*Basic\s+[A-Za-z0-9+/=_-]{8,}"),
    ),
    PrivacyRule(
        name="url_query_secret",
        category="secret",
        placeholder="[REDACTED_SECRET]",
        pattern=re.compile(
            r"(?i)[?&](?:api[_-]?key|key|auth|token|secret|password|sig|access_token)=[^&\s\"'<>)}\]]+"
        ),
    ),
    PrivacyRule(
        name="url_userinfo",
        category="secret",
        placeholder="[REDACTED_SECRET]",
        pattern=re.compile(r"(?i)\bhttps?://[^/\s:@\"'<>]+:[^/\s@\"'<>]+@"),
    ),
    PrivacyRule(
        name="jwt_token",
        category="secret",
        placeholder="[REDACTED_SECRET]",
        pattern=re.compile(
            r"(?<![A-Za-z0-9_-])eyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}(?![A-Za-z0-9_-])"
        ),
    ),
    PrivacyRule(
        name="sk_api_key",
        category="secret",
        placeholder="[REDACTED_SECRET]",
        pattern=re.compile(
            r"(?<![A-Za-z0-9_-])sk-(?:proj-|ant-|or-v1-|live-|test-)?[A-Za-z0-9_-]{12,}(?![A-Za-z0-9_-])"
        ),
    ),
    PrivacyRule(
        name="provider_token",
        category="secret",
        placeholder="[REDACTED_SECRET]",
        pattern=re.compile(
            r"\b(?:"
            r"gh[pousr]_[A-Za-z0-9]{20,}"
            r"|github_pat_[A-Za-z0-9_]{20,}"
            r"|(?:AKIA|ASIA)[0-9A-Z]{16}"
            r"|AIza[0-9A-Za-z_-]{35}"
            r"|xox[baprs]-[0-9A-Za-z-]{10,}"
            r"|hf_[A-Za-z0-9]{20,}"
            r"|pplx-[A-Za-z0-9]{20,}"
            r"|xai-[A-Za-z0-9]{20,}"
            r"|gsk_[A-Za-z0-9]{20,}"
            r"|(?:sk|pk|rk)_(?:live|test)_[0-9A-Za-z]{16,}"
            r"|nvapi-[A-Za-z0-9_-]{20,}"
            r"|gl(?:pat|oas|rt|dt|cbt|ft|soat|ptt)-[A-Za-z0-9_.-]{16,}"
            r"|TYPESAFE_API_KEY\s*=\s*['\"]?[A-Za-z0-9._-]{8,}['\"]?"
            r")\b"
        ),
    ),
    PrivacyRule(
        name="email_address",
        category="email",
        placeholder="[REDACTED_EMAIL]",
        pattern=re.compile(
            r"(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}\b"
        ),
    ),
    PrivacyRule(
        name="phone_number",
        category="phone",
        placeholder="[REDACTED_PHONE]",
        pattern=re.compile(
            r"(?<!\d)(?:"
            r"(?:\+?1[-\s.])?\(\d{3}\)[-\s.]?\d{3}[-\s.]\d{4}"
            r"|(?<![.\d-])(?:\+?1-)?\d{3}-\d{3}-\d{4}(?!-)"
            r"|(?<![.\d-])(?:\+?1\.)?\d{3}\.\d{3}\.\d{4}(?!\.\d)"
            r"|\+1\s\d{3}\s\d{3}\s\d{4}"
            r"|\+(?:1|7|[2-689]\d{1,2})-(?:\(?\d{1,4}\)?-){1,2}\d{4,6}"
            r"|\+(?:1|7|[2-689]\d{1,2})\s(?:\(\d{1,4}\)\s?\d{0,4}[-\s]|\d{1,4}[-\s])\d{3,4}[-\s]\d{4}"
            r"|\+(?:1|7|[2-689]\d{1,2})\s\d{4}[-\s]\d{4}"
            r"|\+(?:1|7|[2-689]\d{1,2})\s\(?\d{2,4}\)?[-\s]\d{6,8}"
            r"|\+(?:1|7|[2-689]\d{1,2})[-\s]\d{9,11}"
            r"|\+33\s[1-9](?:[-\s]\d{2}){4}"
            r")(?!\d)(?!\.\d)"
        ),
    ),
    PrivacyRule(
        name="local_path",
        category="path",
        placeholder="[REDACTED_PATH]",
        pattern=re.compile(
            r"(?:"
            r"(?<![A-Za-z0-9_])(?<!:/)(?:/[A-Za-z0-9._-]+){0,8}/(?:Users|home)/[A-Za-z0-9._-]+(?:/[^\s\"'`,;)}\]]*)?"
            r"|(?<![A-Za-z0-9_])(?<!:/)/private/[A-Za-z0-9._-]+(?:/[^\s\"'`,;)}\]]*)?"
            r"|(?<![A-Za-z0-9_])(?<!:/)/var/folders/[A-Za-z0-9._-]+(?:/[^\s\"'`,;)}\]]*)?"
            r"|(?<![A-Za-z0-9_])(?<!:/)(?:/[A-Za-z0-9._-]+){0,4}/Volumes/[A-Za-z0-9._-]+(?:/[^\s\"'`,;)}\]]*)?"
            r"|(?<![A-Za-z0-9_])(?<!:/)/mnt/[a-zA-Z]/(?:Users|users)/[A-Za-z0-9._-]+(?:/[^\s\"'`,;)}\]]*)?"
            r"|(?<![A-Za-z0-9_])(?i:[A-Za-z]:(?:\\|/)users(?:\\|/)[A-Za-z0-9._-]+(?:(?:\\|/)[^\s\"'`,;)}\]]*)?)"
            r")"
        ),
    ),
)


# Fast-path prefilter covering a strict necessary condition for every rule in
# PRIVACY_RULES. Any string matching any PrivacyRule MUST match this regex;
# clean strings short-circuit in a single pass, while candidates fall back to
# the exact ordered per-rule scan/redaction loop.
_PRIVACY_PREFILTER_RE: re.Pattern[str] = re.compile(
    r"@"
    r"|-----BEGIN "
    r"|(?i:\b(?:bearer|authorization)\b)"
    r"|[?&](?i:api[_-]?key|key|auth|token|secret|password|sig|access_token)="
    r"|eyJ"
    r"|sk-"
    r"|\b(?:gh[pousr]_|github_pat_|(?:AKIA|ASIA)[0-9A-Z]|AIza|xox[baprs]-|hf_|pplx-|xai-|gsk_|(?:sk|pk|rk)_(?:live|test)_|nvapi-|gl(?:pat|oas|rt|dt|cbt|ft|soat|ptt)-|TYPESAFE_API_KEY)"
    r"|\(\d{3}\)"
    r"|\d{3}[-.]\d{3}[-.]\d{4}"
    r"|\+[1-9]\d{0,2}[-\s]"
    r"|/(?:Users|home|Volumes|mnt|private)/"
    r"|/var/folders/"
    r"|(?i::[\\/]users[\\/])"
)


def _scan_and_sanitize_text(text: str) -> tuple[str, list[tuple[str, str]]]:
    """Scan and sanitize ``text`` in a single ordered pass over ``PRIVACY_RULES``."""
    if not text or not _PRIVACY_PREFILTER_RE.search(text):
        return text, []
    matched: list[tuple[str, str]] = []
    # Apply rules in order and mask matched spans in a working copy so a single
    # sensitive token (e.g., "Bearer sk-...") is attributed to its primary rule
    # rather than double-reported.
    working = text
    for rule in PRIVACY_RULES:
        if rule.pattern.search(working):
            matched.append((rule.name, rule.category))
            working = rule.pattern.sub(rule.placeholder, working)
    return working, matched


def sanitize_text(text: str) -> str:
    """Replace matched credentials, PII, and local paths with typed placeholders.

    Non-matching text is returned untouched.
    """
    if not text or not _PRIVACY_PREFILTER_RE.search(text):
        return text
    result = text
    for rule in PRIVACY_RULES:
        result = rule.pattern.sub(rule.placeholder, result)
    return result


def sanitize_mapping(obj: Any, *, skip_keys: Collection[str] = ()) -> Any:
    """Recursively sanitize string values in JSON-compatible structures.

    Non-string values (ints, floats, bools, None) are returned untouched.
    Dictionary entries whose key is in ``skip_keys`` are preserved verbatim.
    """
    skip_set = set(skip_keys) if skip_keys else set()
    clean_keys: set[str] = set()

    def _walk(value: Any) -> Any:
        if isinstance(value, str):
            return sanitize_text(value)
        if isinstance(value, dict):
            out: dict[Any, Any] = {}
            for k, v in value.items():
                if isinstance(k, str):
                    if k in skip_set:
                        out[k] = v
                        continue
                    if k in clean_keys:
                        new_k: Any = k
                    else:
                        new_k = sanitize_text(k)
                        if new_k == k:
                            clean_keys.add(k)
                else:
                    new_k = k
                out[new_k] = _walk(v)
            return out
        if isinstance(value, list):
            return [_walk(item) for item in value]
        if isinstance(value, tuple):
            return tuple(_walk(item) for item in value)
        return value

    return _walk(obj)


def scan_text(
    text: str,
    *,
    file_path: str = "<memory>",
    json_path: str = "$",
) -> list[PrivacyFinding]:
    """Scan a single string and return metadata-only findings."""
    _, matched = _scan_and_sanitize_text(text)
    if not matched:
        return []
    return [
        PrivacyFinding(
            file_path=file_path,
            json_path=json_path,
            rule=rule_name,
            category=category,
        )
        for rule_name, category in matched
    ]


def scan_mapping(
    obj: Any,
    *,
    file_path: str = "<memory>",
    json_path: str = "$",
    skip_keys: Collection[str] = (),
) -> list[PrivacyFinding]:
    """Recursively scan a JSON-compatible object for privacy findings."""
    skip_set = set(skip_keys) if skip_keys else set()
    findings: list[PrivacyFinding] = []
    clean_keys: set[str] = set()
    prefilter_search = _PRIVACY_PREFILTER_RE.search

    def _walk(value: Any, path: str) -> None:
        if isinstance(value, str):
            if value and prefilter_search(value):
                _, matched = _scan_and_sanitize_text(value)
                for rule_name, category in matched:
                    findings.append(
                        PrivacyFinding(
                            file_path=file_path,
                            json_path=path,
                            rule=rule_name,
                            category=category,
                        )
                    )
            return
        if isinstance(value, dict):
            for k, v in value.items():
                if isinstance(k, str):
                    if k in skip_set:
                        continue
                    if k in clean_keys:
                        safe_k = k
                    else:
                        safe_k, key_matched = _scan_and_sanitize_text(k)
                        if not key_matched:
                            clean_keys.add(k)
                        else:
                            child_path = f"{path}.{safe_k}" if path else safe_k
                            key_path = f"{child_path}<key>"
                            for rule_name, category in key_matched:
                                findings.append(
                                    PrivacyFinding(
                                        file_path=file_path,
                                        json_path=key_path,
                                        rule=rule_name,
                                        category=category,
                                    )
                                )
                            _walk(v, child_path)
                            continue
                else:
                    safe_k = sanitize_text(str(k))
                if isinstance(v, str):
                    if v and prefilter_search(v):
                        _, val_matched = _scan_and_sanitize_text(v)
                        if val_matched:
                            child_path = f"{path}.{safe_k}" if path else safe_k
                            for rule_name, category in val_matched:
                                findings.append(
                                    PrivacyFinding(
                                        file_path=file_path,
                                        json_path=child_path,
                                        rule=rule_name,
                                        category=category,
                                    )
                                )
                elif isinstance(v, (dict, list, tuple)):
                    child_path = f"{path}.{safe_k}" if path else safe_k
                    _walk(v, child_path)
            return
        if isinstance(value, (list, tuple)):
            for idx, item in enumerate(value):
                if isinstance(item, str):
                    if item and prefilter_search(item):
                        _, item_matched = _scan_and_sanitize_text(item)
                        if item_matched:
                            item_path = f"{path}[{idx}]"
                            for rule_name, category in item_matched:
                                findings.append(
                                    PrivacyFinding(
                                        file_path=file_path,
                                        json_path=item_path,
                                        rule=rule_name,
                                        category=category,
                                    )
                                )
                elif isinstance(item, (dict, list, tuple)):
                    _walk(item, f"{path}[{idx}]")

    _walk(obj, json_path)
    return findings


def _scan_eval_zip_file(file_path: Path) -> list[PrivacyFinding]:
    """Scan JSON entries inside an Inspect AI ``.eval`` ZIP archive with bounded decompression."""
    if not zipfile.is_zipfile(file_path):
        raise zipfile.BadZipFile(f"Corrupt or invalid .eval zip archive: {file_path}")

    findings: list[PrivacyFinding] = []
    remaining_bytes = DEFAULT_MAX_DECOMPRESSED_BYTES
    json_entries_scanned = 0

    with zipfile.ZipFile(file_path, "r") as zf:
        infos = validate_zip_archive_limits(
            zf,
            archive_path=file_path,
            max_entries=DEFAULT_MAX_ZIP_ENTRIES,
            max_entry_bytes=DEFAULT_MAX_ZIP_ENTRY_BYTES,
            max_total_bytes=DEFAULT_MAX_DECOMPRESSED_BYTES,
        )
        for info in sorted(infos, key=lambda item: item.filename):
            if info.is_dir():
                continue
            safe_entry_name, name_matches = _scan_and_sanitize_text(info.filename)
            entry_label = f"{file_path}:{safe_entry_name}"
            for rule_name, category in name_matches:
                findings.append(
                    PrivacyFinding(
                        file_path=entry_label,
                        json_path="<zip_entry_name>",
                        rule=rule_name,
                        category=category,
                    )
                )
            if not info.filename.lower().endswith(".json"):
                continue
            json_entries_scanned += 1
            if info.compress_type == ZIP_ZSTANDARD:
                raw_bytes = read_zip_zstd_entry_bytes_bounded(
                    zf,
                    info,
                    archive_path=file_path,
                    max_entry_bytes=DEFAULT_MAX_ZIP_ENTRY_BYTES,
                    remaining_total_bytes=remaining_bytes,
                )
                entry_bytes = len(raw_bytes)
                entry_text = raw_bytes.decode("utf-8")
            else:
                entry_text, entry_bytes = read_zip_entry_text_bounded(
                    zf,
                    info,
                    archive_path=file_path,
                    max_entry_bytes=DEFAULT_MAX_ZIP_ENTRY_BYTES,
                    remaining_total_bytes=remaining_bytes,
                )
            remaining_bytes -= entry_bytes
            try:
                entry_payload = json.loads(entry_text)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON in {entry_label}: {exc}") from exc
            findings.extend(scan_mapping(entry_payload, file_path=entry_label))

    if json_entries_scanned == 0:
        raise ValueError(f"Inspect .eval archive {file_path} contains no JSON entries")
    return findings


def scan_json_file(path: str | Path) -> list[PrivacyFinding]:
    """Load a JSON, gzipped JSON (``.json.gz``), or Inspect ``.eval`` ZIP file and return all privacy findings."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")
    suffix = file_path.suffix.lower()
    if suffix == ".eval":
        return _scan_eval_zip_file(file_path)
    if suffix == ".gz":
        payload = json.loads(read_gzip_text_bounded(file_path))
    else:
        payload = json.loads(file_path.read_text(encoding="utf-8"))
    return scan_mapping(payload, file_path=str(file_path))


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser for the ``spof-bench-privacy-check`` CLI."""
    ap = argparse.ArgumentParser(
        prog="spof-bench-privacy-check",
        description="Scan JSON datasets, submission files, and Inspect .eval archives for leaked credentials, PII, or local paths.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  # Scan an exported submission JSON before opening a leaderboard PR\n"
            "  spof-bench-privacy-check results/submissions/my-model.submission.json\n"
            "\n"
            "  # Scan an Inspect AI .eval ZIP archive\n"
            "  spof-bench-privacy-check logs/my_run.eval\n"
            "\n"
            "  # Scan multiple JSON, gzipped JSON, or .eval files at once\n"
            "  spof-bench-privacy-check results/leaderboard_v0.7.json results/submissions/*.submission.json\n"
            "\n"
            "Companion commands:\n"
            "  spof-bench         Run tool-calling LLM agent evaluations\n"
            "  spof-bench-dm      Run System-1 Decision Model evaluations\n"
            "  spof-bench-verify  Verify deterministic replay parity and export compact submissions\n"
            "  spof-bench-report  Summarize evaluation logs and run paired statistical diffs\n"
        ),
    )
    ap.add_argument(
        "files",
        nargs="+",
        help="One or more JSON, gzipped JSON (.json.gz), or Inspect .eval ZIP files to scan.",
    )
    return ap


def main(argv: list[str] | None = None) -> None:
    """CLI entry point for ``spof-bench-privacy-check``."""
    ap = build_parser()
    args = ap.parse_args(argv)

    all_findings: list[PrivacyFinding] = []
    errors: list[str] = []

    for raw_path in args.files:
        p = Path(raw_path)
        try:
            findings = scan_json_file(p)
        except (
            FileNotFoundError,
            OSError,
            zipfile.BadZipFile,
            zlib.error,
            EOFError,
            json.JSONDecodeError,
            ValueError,
        ) as exc:
            errors.append(f"ERROR: failed to scan {raw_path}: {exc}")
            continue
        all_findings.extend(findings)

    for err in errors:
        print(err, file=sys.stderr)

    if all_findings:
        print(
            f"[FAIL] Privacy scan found {len(all_findings)} issue(s) across {len(args.files)} file(s):",
            file=sys.stderr,
        )
        for finding in all_findings:
            print(f"  - {finding.format_line()}", file=sys.stderr)
        raise SystemExit(1)

    if errors:
        raise SystemExit(1)

    print(f"[PASS] Privacy scan clean: 0 findings across {len(args.files)} file(s).")


if __name__ == "__main__":
    main()
