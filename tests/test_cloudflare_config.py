"""Offline validation tests for Cloudflare Workers Assets config (wrangler.jsonc and site/_headers)."""

from __future__ import annotations

import datetime as dt
import json
import re
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
WRANGLER_PATH = REPO_ROOT / "wrangler.jsonc"
SITE_DIR = REPO_ROOT / "site"
HEADERS_PATH = SITE_DIR / "_headers"

VALID_NOT_FOUND_HANDLING = frozenset({"none", "404-page", "single-page-application"})
VALID_HTML_HANDLING = frozenset(
    {
        "auto-trailing-slash",
        "force-trailing-slash",
        "drop-trailing-slash",
        "none",
    }
)
VALID_REFERRER_POLICIES = frozenset(
    {
        "no-referrer",
        "no-referrer-when-downgrade",
        "origin",
        "origin-when-cross-origin",
        "same-origin",
        "strict-origin",
        "strict-origin-when-cross-origin",
        "unsafe-url",
    }
)
VALID_CSP_DIRECTIVES = frozenset(
    {
        "default-src",
        "script-src",
        "script-src-elem",
        "script-src-attr",
        "style-src",
        "style-src-elem",
        "style-src-attr",
        "img-src",
        "font-src",
        "connect-src",
        "media-src",
        "object-src",
        "frame-src",
        "child-src",
        "worker-src",
        "manifest-src",
        "prefetch-src",
        "base-uri",
        "form-action",
        "frame-ancestors",
        "sandbox",
        "report-uri",
        "report-to",
        "upgrade-insecure-requests",
        "block-all-mixed-content",
        "require-trusted-types-for",
        "trusted-types",
    }
)
UNQUOTED_CSP_KEYWORDS = frozenset(
    {
        "self",
        "none",
        "unsafe-inline",
        "unsafe-eval",
        "strict-dynamic",
        "unsafe-hashes",
    }
)

WORKER_NAME_RE = re.compile(r"^[a-z0-9](?:[a-z0-9-]*[a-z0-9])?$")
ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
HEADER_LINE_RE = re.compile(r"^([!#$%&'*+\-.^_`|~0-9A-Za-z]+):\s+(.+)$")
PERMISSIONS_ENTRY_RE = re.compile(r"^[a-z0-9-]+=\([^)]*\)$")


def _strip_jsonc_comments(text: str) -> str:
    """Strip // and /* */ comments and trailing commas from JSONC while preserving strings."""
    out: list[str] = []
    i = 0
    n = len(text)
    in_string = False

    while i < n:
        ch = text[i]
        if in_string:
            out.append(ch)
            if ch == "\\" and i + 1 < n:
                out.append(text[i + 1])
                i += 2
                continue
            if ch == '"':
                in_string = False
            i += 1
            continue

        if ch == '"':
            in_string = True
            out.append(ch)
            i += 1
            continue

        if ch == "/" and i + 1 < n and text[i + 1] == "/":
            i += 2
            while i < n and text[i] != "\n":
                i += 1
            continue

        if ch == "/" and i + 1 < n and text[i + 1] == "*":
            end = text.find("*/", i + 2)
            if end == -1:
                raise ValueError("Unterminated /* */ block comment in JSONC")
            # Preserve line breaks for clearer error positions if json.loads fails.
            newlines = text[i + 2 : end].count("\n")
            if newlines:
                out.append("\n" * newlines)
            i = end + 2
            continue

        out.append(ch)
        i += 1

    cleaned = "".join(out)
    # Remove trailing commas before closing } or ] outside strings.
    result: list[str] = []
    i = 0
    n = len(cleaned)
    in_string = False
    while i < n:
        ch = cleaned[i]
        if in_string:
            result.append(ch)
            if ch == "\\" and i + 1 < n:
                result.append(cleaned[i + 1])
                i += 2
                continue
            if ch == '"':
                in_string = False
            i += 1
            continue
        if ch == '"':
            in_string = True
            result.append(ch)
            i += 1
            continue
        if ch == ",":
            j = i + 1
            while j < n and cleaned[j] in " \t\r\n":
                j += 1
            if j < n and cleaned[j] in "}]":
                i += 1
                continue
        result.append(ch)
        i += 1

    return "".join(result)


def _parse_cloudflare_headers(text: str) -> list[tuple[str, list[tuple[str, str]]]]:
    """Validate and parse Cloudflare Pages / Workers Static Assets _headers syntax."""
    if "\r" in text:
        raise ValueError("_headers must use LF line endings (found CR)")
    if "\t" in text:
        raise ValueError("_headers must use 2-space indentation, not tabs")
    if text and not text.endswith("\n"):
        raise ValueError("_headers must end with a trailing newline")

    blocks: list[tuple[str, list[tuple[str, str]]]] = []
    seen_paths: set[str] = set()
    current_path: str | None = None
    current_headers: list[tuple[str, str]] = []

    for lineno, line in enumerate(text.splitlines(), start=1):
        if len(line) > 2000:
            raise ValueError(
                f"_headers line {lineno} exceeds Cloudflare 2000-character limit"
            )
        if line != line.rstrip(" \t"):
            raise ValueError(f"_headers line {lineno} has trailing whitespace")
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue

        if line.startswith(" "):
            if current_path is None:
                raise ValueError(
                    f"_headers line {lineno} defines a header before any path rule: {line!r}"
                )
            if not (line.startswith("  ") and not line.startswith("   ")):
                raise ValueError(
                    f"_headers line {lineno} must use exact 2-space indentation: {line!r}"
                )
            body = line[2:]
            match = HEADER_LINE_RE.match(body)
            if match is None:
                raise ValueError(
                    f"_headers line {lineno} is not a valid 'Header-Name: value' line: {line!r}"
                )
            name, value = match.group(1), match.group(2).strip()
            if not value:
                raise ValueError(
                    f"_headers line {lineno} has an empty header value for {name!r}"
                )
            current_headers.append((name, value))
        else:
            if current_path is not None:
                if not current_headers:
                    raise ValueError(
                        f"_headers path rule {current_path!r} has no header lines"
                    )
                blocks.append((current_path, current_headers))

            if not (line.startswith("/") or line.startswith("https://")):
                raise ValueError(
                    f"_headers line {lineno} path rule must start with '/': {line!r}"
                )
            if any(ch.isspace() for ch in line):
                raise ValueError(
                    f"_headers line {lineno} path rule contains whitespace: {line!r}"
                )
            if ".." in line.split("/"):
                raise ValueError(
                    f"_headers line {lineno} path rule contains '..': {line!r}"
                )
            if line in seen_paths:
                raise ValueError(
                    f"_headers line {lineno} duplicates path rule {line!r}"
                )
            seen_paths.add(line)
            current_path = line
            current_headers = []

    if current_path is not None:
        if not current_headers:
            raise ValueError(f"_headers path rule {current_path!r} has no header lines")
        blocks.append((current_path, current_headers))

    if not blocks:
        raise ValueError("_headers must define at least one rule block")
    if len(blocks) > 100:
        raise ValueError(
            f"_headers defines {len(blocks)} rule blocks (Cloudflare limit is 100)"
        )
    return blocks


def _parse_csp(csp_value: str) -> dict[str, list[str]]:
    """Parse and validate a Content-Security-Policy header value."""
    directives: dict[str, list[str]] = {}
    raw_parts = csp_value.split(";")
    for idx, raw_part in enumerate(raw_parts):
        part = raw_part.strip()
        if not part:
            if idx == len(raw_parts) - 1:
                continue
            raise ValueError(f"Empty directive segment in CSP: {csp_value!r}")
        tokens = part.split()
        name = tokens[0].lower()
        values = tokens[1:]
        if name not in VALID_CSP_DIRECTIVES:
            raise ValueError(f"Unknown or invalid CSP directive {name!r}")
        if name in directives:
            raise ValueError(f"Duplicate CSP directive {name!r}")
        if name not in {
            "upgrade-insecure-requests",
            "block-all-mixed-content",
            "sandbox",
        }:
            if not values:
                raise ValueError(f"CSP directive {name!r} has no source values")
        for tok in values:
            if tok.lower() in UNQUOTED_CSP_KEYWORDS:
                raise ValueError(
                    f"CSP keyword {tok!r} in {name!r} must be single-quoted"
                )
        directives[name] = values
    return directives


def test_strip_jsonc_comments_preserves_strings_and_strips_comments() -> None:
    """JSONC stripper must ignore comment tokens inside strings and reject unterminated blocks."""
    sample = """
    {
      // line comment
      "name": "spof-bench", /* inline block comment */
      "url": "https://spof-bench.uairi.org/*not-a-comment*/",
      "escaped": "quote \\" // still inside string",
      /* multi-line
         block comment */
      "items": [1, 2,],
    }
    """
    parsed = json.loads(_strip_jsonc_comments(sample))
    assert parsed == {
        "name": "spof-bench",
        "url": "https://spof-bench.uairi.org/*not-a-comment*/",
        "escaped": 'quote " // still inside string',
        "items": [1, 2],
    }

    with pytest.raises(ValueError, match="Unterminated"):
        _strip_jsonc_comments('{"a": 1} /* never closed')


def test_wrangler_jsonc_is_valid_and_matches_site_layout() -> None:
    """wrangler.jsonc must parse as valid JSONC and configure Cloudflare Workers Assets for ./site."""
    assert WRANGLER_PATH.is_file(), "wrangler.jsonc must exist at repository root"
    raw = WRANGLER_PATH.read_text(encoding="utf-8")
    cfg = json.loads(_strip_jsonc_comments(raw))
    assert isinstance(cfg, dict), "wrangler.jsonc root must be a JSON object"

    name = cfg.get("name")
    assert name == "spof-bench", f"Unexpected wrangler name: {name!r}"
    assert isinstance(name, str) and WORKER_NAME_RE.match(name)

    compat_date = cfg.get("compatibility_date")
    assert isinstance(compat_date, str) and ISO_DATE_RE.match(compat_date), (
        f"compatibility_date must be YYYY-MM-DD, got {compat_date!r}"
    )
    parsed_date = dt.date.fromisoformat(compat_date)
    assert parsed_date.year >= 2024

    assets = cfg.get("assets")
    assert isinstance(assets, dict), "wrangler.jsonc must define an 'assets' object"
    directory = assets.get("directory")
    assert directory == "./site", f"Unexpected assets.directory: {directory!r}"
    assets_dir = (REPO_ROOT / directory).resolve()
    assert assets_dir == SITE_DIR.resolve()
    assert assets_dir.is_dir(), f"Configured assets directory missing: {assets_dir}"

    not_found_handling = assets.get("not_found_handling")
    assert not_found_handling in VALID_NOT_FOUND_HANDLING, (
        f"Invalid assets.not_found_handling: {not_found_handling!r}"
    )
    if not_found_handling == "404-page":
        not_found_page = assets_dir / "404.html"
        assert not_found_page.is_file(), (
            "site/404.html must exist when assets.not_found_handling == '404-page'"
        )
        assert not_found_page.stat().st_size > 0

    html_handling = assets.get("html_handling")
    assert html_handling in VALID_HTML_HANDLING, (
        f"Invalid assets.html_handling: {html_handling!r}"
    )


def test_site_headers_grammar_and_required_security_headers() -> None:
    """site/_headers must obey Cloudflare rule-block grammar and set hardened security headers."""
    assert HEADERS_PATH.is_file(), "site/_headers must exist"
    blocks = _parse_cloudflare_headers(HEADERS_PATH.read_text(encoding="utf-8"))
    by_path = {path: dict(headers) for path, headers in blocks}

    assert "/*" in by_path, "site/_headers must include a global '/*' rule block"
    global_headers = {k.lower(): v for k, v in by_path["/*"].items()}

    assert global_headers.get("x-content-type-options") == "nosniff"
    assert global_headers.get("x-frame-options") in {"DENY", "SAMEORIGIN"}
    assert global_headers.get("referrer-policy") in VALID_REFERRER_POLICIES

    permissions_policy = global_headers.get("permissions-policy", "")
    assert permissions_policy, "Permissions-Policy header is required on /*"
    perm_entries = [p.strip() for p in permissions_policy.split(",") if p.strip()]
    assert perm_entries, "Permissions-Policy must specify at least one feature policy"
    for entry in perm_entries:
        assert PERMISSIONS_ENTRY_RE.match(entry), (
            f"Malformed Permissions-Policy entry: {entry!r}"
        )
    perm_map = {e.split("=", 1)[0]: e.split("=", 1)[1] for e in perm_entries}
    for feature in ("camera", "microphone", "geolocation"):
        assert perm_map.get(feature) == "()", (
            f"Permissions-Policy should disable {feature!r} with '()'"
        )

    csp_raw = global_headers.get("content-security-policy", "")
    assert csp_raw, "Content-Security-Policy header is required on /*"
    csp = _parse_csp(csp_raw)
    for required_dir in (
        "default-src",
        "script-src",
        "style-src",
        "img-src",
        "connect-src",
        "object-src",
        "base-uri",
        "form-action",
        "frame-ancestors",
    ):
        assert required_dir in csp, f"CSP missing required directive {required_dir!r}"

    for directive, tokens in csp.items():
        lowered = [t.lower() for t in tokens]
        assert "'unsafe-eval'" not in lowered, (
            f"CSP directive {directive!r} must not allow 'unsafe-eval'"
        )

    script_src = [t.lower() for t in csp["script-src"]]
    assert "'unsafe-inline'" not in script_src, (
        "CSP script-src must not allow 'unsafe-inline'"
    )
    assert "*" not in script_src, "CSP script-src must not allow wildcard '*'"
    assert csp["object-src"] == ["'none'"], "CSP object-src must be 'none'"
    assert "*" not in csp["default-src"], "CSP default-src must not allow wildcard '*'"


def test_site_headers_referenced_paths_exist_under_site() -> None:
    """Every static path rule in site/_headers must map to an existing asset or directory under site/."""
    blocks = _parse_cloudflare_headers(HEADERS_PATH.read_text(encoding="utf-8"))
    site_root = SITE_DIR.resolve()
    paths = [path for path, _ in blocks]

    for expected_static in ("/llms.txt", "/llms-full.txt", "/.well-known/security.txt"):
        assert expected_static in paths, (
            f"Expected static header rule {expected_static!r} in site/_headers"
        )

    for path, _headers in blocks:
        assert path.startswith("/"), f"Expected site-relative path rule, got {path!r}"
        rel = path.lstrip("/")
        if "*" in rel or ":" in rel:
            if rel == "*":
                continue
            prefix = rel.split("*", 1)[0].split(":", 1)[0].rstrip("/")
            if prefix:
                target_dir = (site_root / prefix).resolve()
                target_dir.relative_to(site_root)
                assert target_dir.is_dir(), (
                    f"Wildcard rule {path!r} prefix directory does not exist under site/: {target_dir}"
                )
        else:
            candidate = (site_root / rel).resolve()
            candidate.relative_to(site_root)
            exists = (
                candidate.is_file()
                or (site_root / f"{rel}.html").is_file()
                or (candidate / "index.html").is_file()
            )
            assert exists, (
                f"Static header rule {path!r} references missing file under site/"
            )


def test_headers_parser_rejects_malformed_rules_and_unsafe_csp() -> None:
    """Negative tests confirming _parse_cloudflare_headers and _parse_csp catch broken configs."""
    with pytest.raises(ValueError, match="tabs"):
        _parse_cloudflare_headers("/*\n\tX-Frame-Options: DENY\n")

    with pytest.raises(ValueError, match="2-space indentation"):
        _parse_cloudflare_headers("/*\n    X-Frame-Options: DENY\n")

    with pytest.raises(ValueError, match="before any path rule"):
        _parse_cloudflare_headers("  X-Frame-Options: DENY\n")

    with pytest.raises(ValueError, match="Header-Name: value"):
        _parse_cloudflare_headers("/*\n  InvalidHeaderWithoutColon\n")

    with pytest.raises(ValueError, match="no header lines"):
        _parse_cloudflare_headers("/*\n\n/assets/*\n  Cache-Control: public\n")

    with pytest.raises(ValueError, match="duplicates path rule"):
        _parse_cloudflare_headers(
            "/*\n  X-Frame-Options: DENY\n\n/*\n  X-Content-Type-Options: nosniff\n"
        )

    with pytest.raises(ValueError, match="must start with '/'"):
        _parse_cloudflare_headers("assets/*\n  Cache-Control: public\n")

    with pytest.raises(ValueError, match="Unknown or invalid CSP directive"):
        _parse_csp("default-src 'self'; bogus-directive 'none'")

    with pytest.raises(ValueError, match="single-quoted"):
        _parse_csp("default-src self")

    parsed_unsafe = _parse_csp("default-src 'self'; script-src 'self' 'unsafe-eval'")
    assert "'unsafe-eval'" in parsed_unsafe["script-src"]
