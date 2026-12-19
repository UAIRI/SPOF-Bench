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
from collections.abc import Collection
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .archive_security import read_gzip_text_bounded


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
            r"(?<![A-Za-z0-9_])/(?:Users|home)/[A-Za-z0-9._-]+(?:/[^\s\"'`,;)}\]]*)?"
            r"|(?<![A-Za-z0-9_])/Volumes/[A-Za-z0-9._-]+(?:/[^\s\"'`,;)}\]]*)?"
            r"|(?<![A-Za-z0-9_])/mnt/[a-zA-Z]/(?:Users|users)/[A-Za-z0-9._-]+(?:/[^\s\"'`,;)}\]]*)?"
            r"|(?<![A-Za-z0-9_])(?i:[A-Za-z]:(?:\\|/)users(?:\\|/)[A-Za-z0-9._-]+(?:(?:\\|/)[^\s\"'`,;)}\]]*)?)"
            r")"
        ),
    ),
)


def sanitize_text(text: str) -> str:
    """Replace matched credentials, PII, and local paths with typed placeholders.

    Non-matching text is returned untouched.
    """
    if not text:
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

    def _walk(value: Any) -> Any:
        if isinstance(value, str):
            return sanitize_text(value)
        if isinstance(value, dict):
            out: dict[Any, Any] = {}
            for k, v in value.items():
                new_k = (
                    sanitize_text(k) if isinstance(k, str) and k not in skip_set else k
                )
                if isinstance(k, str) and k in skip_set:
                    out[k] = v
                else:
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
    if not text:
        return []
    findings: list[PrivacyFinding] = []
    # Apply rules in order and mask matched spans in a working copy so a single
    # sensitive token (e.g., "Bearer sk-...") is attributed to its primary rule
    # rather than double-reported.
    working = text
    for rule in PRIVACY_RULES:
        if rule.pattern.search(working):
            findings.append(
                PrivacyFinding(
                    file_path=file_path,
                    json_path=json_path,
                    rule=rule.name,
                    category=rule.category,
                )
            )
            working = rule.pattern.sub(rule.placeholder, working)
    return findings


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

    def _walk(value: Any, path: str) -> None:
        if isinstance(value, str):
            findings.extend(scan_text(value, file_path=file_path, json_path=path))
            return
        if isinstance(value, dict):
            for k, v in value.items():
                if isinstance(k, str) and k in skip_set:
                    continue
                safe_k = sanitize_text(str(k))
                child_path = f"{path}.{safe_k}" if path else safe_k
                if isinstance(k, str):
                    findings.extend(
                        scan_text(
                            k, file_path=file_path, json_path=f"{child_path}<key>"
                        )
                    )
                _walk(v, child_path)
            return
        if isinstance(value, (list, tuple)):
            for idx, item in enumerate(value):
                _walk(item, f"{path}[{idx}]")

    _walk(obj, json_path)
    return findings


def scan_json_file(path: str | Path) -> list[PrivacyFinding]:
    """Load a JSON (or gzipped JSON) file and return all privacy findings."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")
    if file_path.suffix.lower() == ".gz":
        payload = json.loads(read_gzip_text_bounded(file_path))
    else:
        payload = json.loads(file_path.read_text(encoding="utf-8"))
    return scan_mapping(payload, file_path=str(file_path))


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser for the ``spof-bench-privacy-check`` CLI."""
    ap = argparse.ArgumentParser(
        prog="spof-bench-privacy-check",
        description="Scan JSON datasets and submission files for leaked credentials, PII, or local paths.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  # Scan an exported submission JSON before opening a leaderboard PR\n"
            "  spof-bench-privacy-check results/submissions/my-model.submission.json\n"
            "\n"
            "  # Scan multiple JSON or gzipped JSON files at once\n"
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
        help="One or more JSON (or .json.gz) files to scan.",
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
        except (FileNotFoundError, OSError, json.JSONDecodeError, ValueError) as exc:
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
