"""Regression tests for UAIRI attribution card containment and preserved mobile nav layout."""

from __future__ import annotations

import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SITE_DIR = REPO_ROOT / "site"
STYLES_CSS = SITE_DIR / "assets" / "styles.css"
INDEX_HTML = SITE_DIR / "index.html"


def _extract_mobile_media_block(css: str) -> str:
    marker = "@media (max-width: 680px)"
    start = css.find(marker)
    assert start != -1, f"Missing {marker} block in styles.css"
    brace_start = css.find("{", start)
    assert brace_start != -1
    depth = 0
    for idx in range(brace_start, len(css)):
        if css[idx] == "{":
            depth += 1
        elif css[idx] == "}":
            depth -= 1
            if depth == 0:
                return css[brace_start + 1 : idx]
    raise AssertionError(f"Unclosed {marker} block in styles.css")


def test_uairi_strip_uses_semantic_containment_and_wrapping_pill() -> None:
    """Homepage declutter removes redundant banners while preserving CSS pill containment and Quick Start / BibTeX."""
    html = INDEX_HTML.read_text(encoding="utf-8")
    css = STYLES_CSS.read_text(encoding="utf-8")

    # Redundant verbose homepage sections removed per minimalist declutter
    assert 'data-i18n-html="home.proto.notice"' not in html
    assert 'class="kpi-strip"' not in html
    assert 'id="how-it-works"' not in html
    assert 'class="featured-case-box"' not in html
    # Quick Start, BibTeX, Overview+X-Ray hero, and UAIRI footer attribution preserved
    assert 'id="home-quickstart"' in html
    assert 'id="home-bibtex"' in html
    assert 'id="hero-xray-card"' in html
    assert "https://uairi.org/" in html

    uairi_meta_match = re.search(r"\.uairi-strip-meta\s*\{([^}]*)\}", css)
    assert uairi_meta_match, "Missing .uairi-strip-meta rule in styles.css"
    assert "min-width: 0" in uairi_meta_match.group(1)

    uairi_body_match = re.search(r"\.uairi-strip-body\s*\{([^}]*)\}", css)
    assert uairi_body_match, "Missing .uairi-strip-body rule in styles.css"
    assert "min-width: 0" in uairi_body_match.group(1)

    uairi_head_match = re.search(r"\.uairi-strip-head\s*\{([^}]*)\}", css)
    assert uairi_head_match, "Missing .uairi-strip-head rule in styles.css"
    assert "flex-wrap: wrap" in uairi_head_match.group(1)
    assert "min-width: 0" in uairi_head_match.group(1)

    uairi_pill_match = re.search(r"\.uairi-strip\s+\.pill\s*\{([^}]*)\}", css)
    assert uairi_pill_match, "Missing .uairi-strip .pill rule in styles.css"
    pill_body = uairi_pill_match.group(1)
    assert "white-space: normal" in pill_body
    assert "max-width: 100%" in pill_body

    mobile_css = _extract_mobile_media_block(css)
    card_pill_match = re.search(r"\.card\s+\.pill\s*\{([^}]*)\}", mobile_css)
    assert card_pill_match, "Missing .card .pill mobile wrapping rule"
    assert "white-space: normal" in card_pill_match.group(1)
    assert "max-width: 100%" in card_pill_match.group(1)


def test_mobile_nav_preserves_horizontal_scroll_layout() -> None:
    """PR #80's compact mobile nav (--nav-height: 82px and horizontal-scroll .nav-links) must stay intact."""
    css = STYLES_CSS.read_text(encoding="utf-8")
    mobile_css = _extract_mobile_media_block(css)

    assert "--nav-height: 82px;" in mobile_css
    nav_links_match = re.search(r"\.nav-links\s*\{([^}]*)\}", mobile_css)
    assert nav_links_match, "Missing .nav-links rule in @media (max-width: 680px)"
    nav_links_body = nav_links_match.group(1)
    assert "flex-wrap: nowrap" in nav_links_body
    assert "overflow-x: auto" in nav_links_body
