"""Regression tests for mobile navigation wrapping and UAIRI attribution card containment."""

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


def test_mobile_nav_wraps_without_horizontal_scroll_or_mask() -> None:
    """Mobile .nav-links must wrap across rows with no hidden scrollbar, mask-image, or trailing spacer."""
    css = STYLES_CSS.read_text(encoding="utf-8")
    mobile_css = _extract_mobile_media_block(css)

    nav_links_match = re.search(r"\.nav-links\s*\{([^}]*)\}", mobile_css)
    assert nav_links_match, "Missing .nav-links rule in @media (max-width: 680px)"
    nav_links_body = nav_links_match.group(1)

    assert "flex-wrap: wrap" in nav_links_body
    assert "flex-wrap: nowrap" not in nav_links_body
    assert "overflow-x: auto" not in nav_links_body
    assert "mask-image" not in nav_links_body
    assert "scrollbar-width" not in nav_links_body

    assert ".nav-links::-webkit-scrollbar" not in mobile_css
    assert ".nav-links::after" not in mobile_css

    nav_link_item_match = re.search(r"\.nav-links\s+a\s*\{([^}]*)\}", mobile_css)
    assert nav_link_item_match, "Missing .nav-links a rule in @media (max-width: 680px)"
    min_height_match = re.search(r"min-height:\s*(\d+)px", nav_link_item_match.group(1))
    assert min_height_match, "Mobile .nav-links a must specify min-height"
    assert int(min_height_match.group(1)) >= 34

    nav_height_match = re.search(r"--nav-height:\s*(\d+)px", mobile_css)
    assert nav_height_match, "Mobile @media block must define --nav-height"
    assert int(nav_height_match.group(1)) >= 110


def test_uairi_strip_uses_semantic_containment_and_wrapping_pill() -> None:
    """UAIRI attribution card must use semantic flex/grid containment with min-width: 0 and wrapping .pill."""
    html = INDEX_HTML.read_text(encoding="utf-8")
    css = STYLES_CSS.read_text(encoding="utf-8")

    assert 'class="uairi-strip-body"' in html
    assert 'class="uairi-strip-head"' in html

    uairi_meta_match = re.search(r"\.uairi-strip-meta\s*\{([^}]*)\}", css)
    assert uairi_meta_match, "Missing .uairi-strip-meta rule in styles.css"
    assert "min-width: 0" in uairi_meta_match.group(1)

    uairi_body_match = re.search(r"\.uairi-strip-body\s*\{([^}]*)\}", css)
    assert uairi_body_match, "Missing .uairi-strip-body rule in styles.css"
    assert "min-width: 0" in uairi_body_match.group(1)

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
