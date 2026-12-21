#!/usr/bin/env python3
"""Submit canonical URLs from site/sitemap.xml to IndexNow (Bing, Yandex, Seznam, Naver).

Reads the public 32-hex IndexNow verification key file under site/<key>.txt and
submits every matching <loc> URL from site/sitemap.xml to https://api.indexnow.org/indexnow.
Use --dry-run to inspect the JSON payload locally without making network requests.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if _SRC_DIR.is_dir() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from spof_bench.http_security import (  # noqa: E402
    read_http_error_detail,
    read_http_response_bytes,
    safe_urlopen,
)

DEFAULT_HOST = "spof-bench.uairi.org"
DEFAULT_ENDPOINT = "https://api.indexnow.org/indexnow"
MAX_INDEXNOW_RESPONSE_BYTES = 65536
_KEY_FILENAME_RE = re.compile(r"^[0-9a-f]{32}\.txt$")
_KEY_VALUE_RE = re.compile(r"^[0-9a-fA-F]{8,128}$")
_SITEMAP_NS = {"sm": "http://www.sitemaps.org/schemas/sitemap/0.9"}


def discover_key_file(site_dir: Path) -> Path:
    """Locate the public 32-hex IndexNow verification key file under site_dir."""
    matches = sorted(
        p
        for p in site_dir.iterdir()
        if p.is_file() and _KEY_FILENAME_RE.fullmatch(p.name)
    )
    if not matches:
        raise FileNotFoundError(
            f"No 32-hex IndexNow key file (<32-hex>.txt) found under {site_dir}"
        )
    if len(matches) > 1:
        raise ValueError(
            f"Multiple IndexNow key files found under {site_dir}: {[p.name for p in matches]}"
        )
    return matches[0]


def load_indexnow_key(key_file: Path) -> str:
    """Read and validate a public IndexNow key file."""
    key = key_file.read_text(encoding="utf-8").strip()
    if not _KEY_VALUE_RE.fullmatch(key):
        raise ValueError(
            f"Invalid IndexNow key in {key_file}: must be 8-128 hex characters"
        )
    if key_file.stem != key:
        raise ValueError(
            f"IndexNow key filename {key_file.name!r} does not match key content {key!r}"
        )
    return key


def parse_sitemap_urls(sitemap_path: Path, *, host: str = DEFAULT_HOST) -> list[str]:
    """Extract and validate canonical URLs belonging to host from site/sitemap.xml."""
    root = ET.fromstring(sitemap_path.read_text(encoding="utf-8"))
    urls: list[str] = []
    seen: set[str] = set()
    for elem in root.findall("sm:url/sm:loc", _SITEMAP_NS):
        if elem.text is None:
            continue
        url = elem.text.strip()
        if not url or url in seen:
            continue
        parsed = urllib.parse.urlparse(url)
        if parsed.scheme != "https" or parsed.netloc != host:
            raise ValueError(
                f"Sitemap URL {url!r} does not match expected https://{host}"
            )
        seen.add(url)
        urls.append(url)
    if not urls:
        raise ValueError(f"No <loc> URLs found in {sitemap_path}")
    return urls


def build_indexnow_payload(
    *,
    sitemap_path: Path = Path("site/sitemap.xml"),
    key_file: Path | None = None,
    host: str = DEFAULT_HOST,
) -> dict[str, Any]:
    """Build the JSON request payload for the IndexNow batch submission API."""
    resolved_key_file = (
        key_file if key_file is not None else discover_key_file(sitemap_path.parent)
    )
    key = load_indexnow_key(resolved_key_file)
    url_list = parse_sitemap_urls(sitemap_path, host=host)
    return {
        "host": host,
        "key": key,
        "keyLocation": f"https://{host}/{resolved_key_file.name}",
        "urlList": url_list,
    }


def submit_indexnow(
    payload: dict[str, Any],
    *,
    endpoint: str = DEFAULT_ENDPOINT,
    timeout: float = 15.0,
) -> tuple[int, str]:
    """POST the IndexNow JSON payload to the target endpoint and return (status, body)."""
    parsed_ep = urllib.parse.urlparse(endpoint)
    if parsed_ep.scheme != "https":
        raise ValueError(f"IndexNow endpoint must use HTTPS: {endpoint!r}")
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        endpoint,
        data=body,
        headers={
            "Content-Type": "application/json; charset=utf-8",
            "User-Agent": "SPOF-Bench-IndexNow/1.0 (+https://spof-bench.uairi.org/)",
        },
        method="POST",
    )
    try:
        with safe_urlopen(
            req,
            timeout=timeout,
            allow_redirects=False,
            allow_insecure_http=False,
        ) as resp:
            status = int(resp.status)
            raw = read_http_response_bytes(resp, max_bytes=MAX_INDEXNOW_RESPONSE_BYTES)
            text = raw.decode("utf-8", errors="replace").strip()
            return status, text
    except urllib.error.HTTPError as exc:
        err_text = read_http_error_detail(
            exc,
            max_chars=1000,
            max_read_bytes=MAX_INDEXNOW_RESPONSE_BYTES,
        ).strip()
        return int(exc.code), err_text


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Submit canonical URLs from site/sitemap.xml to IndexNow."
    )
    parser.add_argument(
        "--sitemap",
        type=Path,
        default=Path("site/sitemap.xml"),
        help="Path to sitemap.xml (default: site/sitemap.xml).",
    )
    parser.add_argument(
        "--key-file",
        type=Path,
        default=None,
        help="Path to public IndexNow key file (default: auto-discover site/<32-hex>.txt).",
    )
    parser.add_argument(
        "--host",
        default=DEFAULT_HOST,
        help=f"Site host name (default: {DEFAULT_HOST}).",
    )
    parser.add_argument(
        "--endpoint",
        default=DEFAULT_ENDPOINT,
        help=f"IndexNow API endpoint (default: {DEFAULT_ENDPOINT}).",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=15.0,
        help="HTTP request timeout in seconds (default: 15.0).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the IndexNow JSON payload without sending an HTTP request.",
    )
    args = parser.parse_args(argv)

    payload = build_indexnow_payload(
        sitemap_path=args.sitemap,
        key_file=args.key_file,
        host=args.host,
    )
    if args.dry_run:
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return 0

    status, resp_body = submit_indexnow(
        payload, endpoint=args.endpoint, timeout=args.timeout
    )
    if status in (200, 202):
        print(
            f"[OK] IndexNow accepted {len(payload['urlList'])} URLs "
            f"(HTTP {status}) via {args.endpoint}"
        )
        return 0

    print(
        f"[ERROR] IndexNow submission failed (HTTP {status}): {resp_body or '(empty body)'}",
        file=sys.stderr,
    )
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
