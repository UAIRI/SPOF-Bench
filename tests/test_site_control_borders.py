"""Regression tests for WCAG 2.2 SC 1.4.11 semantic control border tokens and forced-colors support."""

from __future__ import annotations

import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
STYLES_CSS = REPO_ROOT / "site" / "assets" / "styles.css"


def _extract_rule_body(css: str, selector: str) -> str:
    pattern = rf"(?m)^{re.escape(selector)}\s*\{{([^}}]*)\}}"
    match = re.search(pattern, css)
    assert match, f"Missing CSS rule for selector: {selector}"
    return match.group(1)


def test_root_defines_semantic_control_border_tokens_with_fallbacks() -> None:
    """`:root` must define sRGB hex fallbacks directly before oklch() overrides for control borders."""
    css = STYLES_CSS.read_text(encoding="utf-8")
    root_match = re.search(r":root\s*\{([^}]*)\}", css, re.DOTALL)
    assert root_match, "Missing :root block in site/assets/styles.css"
    root_body = root_match.group(1)

    assert re.search(
        r"--color-kumo-control-border:\s*#717171;\s*--color-kumo-control-border:\s*oklch\(55%\s+0\s+0\);",
        root_body,
    ), "Missing --color-kumo-control-border (#717171 + oklch(55% 0 0))"

    assert re.search(
        r"--color-kumo-control-border-active:\s*#808080;\s*--color-kumo-control-border-active:\s*oklch\(60%\s+0\s+0\);",
        root_body,
    ), "Missing --color-kumo-control-border-active (#808080 + oklch(60% 0 0))"

    # Decorative border tokens must remain unchanged
    assert "--color-kumo-hairline: oklch(26.9% 0 0);" in root_body
    assert "--color-kumo-line: oklch(32% 0 0);" in root_body


def test_resting_interactive_controls_use_control_border_token() -> None:
    """Resting bordered interactive controls must bind to --color-kumo-control-border."""
    css = STYLES_CSS.read_text(encoding="utf-8")
    resting_selectors = [
        ".btn",
        ".case-tab",
        ".replay-search-input",
        ".period-pill",
        ".wizard-step",
        ".doc-btn",
        ".doc-btn.memo-btn",
        ".dec-btn",
        ".field input, .field select",
        ".tip-badge-icon",
    ]
    for selector in resting_selectors:
        body = _extract_rule_body(css, selector)
        assert "var(--color-kumo-control-border)" in body, (
            f"{selector} must use var(--color-kumo-control-border)"
        )

    # Hovering .case-tab must not regress contrast back to --color-kumo-line
    case_tab_hover = _extract_rule_body(css, ".case-tab:hover")
    assert "var(--color-kumo-control-border-active)" in case_tab_hover


def test_active_neutral_controls_use_control_border_active_token() -> None:
    """Active neutral controls must bind to --color-kumo-control-border-active."""
    css = STYLES_CSS.read_text(encoding="utf-8")
    active_selectors = [
        ".nav-links a.active",
        ".lang-btn.active",
        ".tab-btn.active",
    ]
    for selector in active_selectors:
        body = _extract_rule_body(css, selector)
        assert "var(--color-kumo-control-border-active)" in body, (
            f"{selector} must use var(--color-kumo-control-border-active)"
        )


def test_decorative_containers_preserve_hairline_token() -> None:
    """Decorative containers must retain --color-kumo-hairline rather than control-border."""
    css = STYLES_CSS.read_text(encoding="utf-8")
    layer_card = _extract_rule_body(css, ".kumo-layer-card")
    assert "var(--color-kumo-hairline)" in layer_card
    assert "var(--color-kumo-control-border)" not in layer_card


def test_forced_colors_media_query_restores_control_outlines() -> None:
    """`@media (forced-colors: active)` must apply ButtonBorder and Highlight outlines."""
    css = STYLES_CSS.read_text(encoding="utf-8")
    fc_match = re.search(
        r"@media\s*\(\s*forced-colors:\s*active\s*\)\s*\{(.+)\}\s*$",
        css,
        re.DOTALL,
    )
    assert fc_match, "Missing @media (forced-colors: active) block in styles.css"
    fc_body = fc_match.group(1)

    assert "outline: 1px solid ButtonBorder;" in fc_body
    assert "outline: 2px solid Highlight;" in fc_body

    for required_selector in (
        ".btn",
        ".case-tab",
        ".replay-search-input",
        ".period-pill",
        ".wizard-step",
        ".doc-btn",
        ".dec-btn",
        ".field input",
        ".field select",
        ".tip-badge-icon",
        ".nav-links a.active",
        ".lang-btn.active",
        ".tab-btn.active",
    ):
        assert required_selector in fc_body, (
            f"Missing {required_selector} inside @media (forced-colors: active)"
        )


def test_existing_focus_indicators_preserved() -> None:
    """Existing :focus-visible and :focus brand/warning rings must remain intact."""
    css = STYLES_CSS.read_text(encoding="utf-8")
    assert "box-shadow: 0 0 0 2px var(--color-kumo-brand);" in _extract_rule_body(
        css, ".nav-links a:focus-visible"
    )
    assert "box-shadow: 0 0 0 2px var(--color-kumo-brand);" in _extract_rule_body(
        css, ".btn:focus-visible"
    )
    assert "box-shadow: 0 0 0 2px var(--color-kumo-brand);" in _extract_rule_body(
        css, ".lang-btn:focus-visible"
    )
    assert "box-shadow: 0 0 0 1.5px var(--color-kumo-warning);" in _extract_rule_body(
        css, ".replay-search-input:focus"
    )
    assert "box-shadow: 0 0 0 2px var(--color-kumo-brand);" in _extract_rule_body(
        css, ".field input:focus, .field select:focus"
    )


def test_phase4_support_css_tokens_and_guards() -> None:
    """Phase 4 support classes exist, reuse Kumo tokens, and keep --color-kumo-brand and .ann-warning intact."""
    css = STYLES_CSS.read_text(encoding="utf-8")
    assert "--color-kumo-brand: #059669;" in css
    assert ".ann-warning {" in css
    for selector in (
        ".provider-logo--zhipu",
        ".est-preset.active",
        ".est-validation-hint",
        ".play-model-meta",
        ".play-model-links",
        ".replay-toolbar-actions",
        ".replay-audit-drawer",
        ".replay-compact-note",
        ".kline-legend-btn",
        ".probe-doc-preview",
    ):
        _extract_rule_body(css, selector)
    assert "var(--color-kumo-control-border)" in _extract_rule_body(
        css, ".kline-legend-btn"
    )
    assert "#1a2234" in _extract_rule_body(css, ".provider-logo--zhipu")
    assert ".pareto-svg.pareto-svg-compact" in css
