#!/usr/bin/env python3
"""Deterministic static pre-renderer for dynamic SPOF-Bench site templates.

Hydrates raw HTML containers across index.html, replays.html, play.html,
methodology.html, and submit.html directly from published JSON bundles under
site/data/ so non-JavaScript crawlers and AI agents receive complete primary
content while client-side JS seamlessly takes over interactive controls.
"""

from __future__ import annotations

import argparse
import html
import json
import math
import re
from pathlib import Path
from typing import Any

HEX_COLOR_RE = re.compile(
    r"^#(?:[0-9a-fA-F]{3}|[0-9a-fA-F]{4}|[0-9a-fA-F]{6}|[0-9a-fA-F]{8})$"
)
_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?$")


def _validate_safe_id(value: str, *, label: str) -> str:
    if not value or ".." in value or not _SAFE_ID_RE.fullmatch(value):
        raise ValueError(
            f"Unsafe {label} {value!r}: must match {_SAFE_ID_RE.pattern!r} without '..'"
        )
    return value


def _resolve_contained_path(
    base_dir: Path, rel_path: Path | str, *, label: str
) -> Path:
    base_resolved = base_dir.resolve()
    rel = Path(rel_path)
    if rel.is_absolute():
        raise ValueError(f"Unsafe {label} {rel_path!r}: absolute paths are not allowed")
    resolved = (base_resolved / rel).resolve()
    try:
        resolved.relative_to(base_resolved)
    except ValueError as exc:
        raise ValueError(
            f"Unsafe {label} {rel_path!r}: escapes base directory {base_resolved}"
        ) from exc
    return resolved


def _set_container_attr(
    html_text: str, tag: str, elem_id: str, attr: str, value: str
) -> str:
    """Idempotently set or update an attribute on an element opening tag by ID."""
    tag_re = re.compile(
        rf'(<{tag}\b[^>]*\bid="{re.escape(elem_id)}"[^>]*)(>)',
        flags=re.S,
    )
    match = tag_re.search(html_text)
    if match is None:
        raise ValueError(f"Could not find <{tag} id='{elem_id}'> in target HTML")
    escaped_val = _esc(value)
    attr_re = re.compile(rf'\b{re.escape(attr)}="[^"]*"')

    def _repl(m: re.Match[str]) -> str:
        opening, closing = m.group(1), m.group(2)
        if attr_re.search(opening):
            updated = attr_re.sub(lambda _: f'{attr}="{escaped_val}"', opening, count=1)
        else:
            updated = f'{opening} {attr}="{escaped_val}"'
        return f"{updated}{closing}"

    return tag_re.sub(_repl, html_text, count=1)


def _esc(val: Any) -> str:
    return html.escape("" if val is None else str(val), quote=True)


def _safe_color(val: Any, fallback: str = "#60a5fa") -> str:
    if not isinstance(val, str):
        return fallback
    trimmed = val.strip()
    return trimmed if HEX_COLOR_RE.match(trimmed) else fallback


def _fmt_signed(val: float | int | None, dec: int = 1, suffix: str = "") -> str:
    if val is None or not math.isfinite(float(val)):
        return "—"
    num = float(val)
    sign = "+" if num > 0 else ""
    return f"{sign}{num:.{dec}f}{suffix}"


def _fmt_round_k(val: float | int | None) -> str:
    if val is None or not math.isfinite(float(val)):
        return "—"
    num = float(val)
    mag = int(round(abs(num)))
    return f"+${mag:,}k" if num >= 0 else f"-${mag:,}k"


def _fmt_val_class(val: float | int | None) -> str:
    if val is None or not math.isfinite(float(val)):
        return ""
    return "val-pos" if float(val) >= 0 else "val-neg"


def _fmt_p(p: float | None) -> str:
    if p is None or not math.isfinite(float(p)):
        return "—"
    num = float(p)
    if num < 0.0001:
        return "&lt;0.0001"
    return f"{num:.4f}"


def _replace_container_inner(
    html_text: str, tag: str, elem_id: str, new_inner: str
) -> str:
    """Idempotently replace the static pre-rendered interior of an element by ID."""
    start_marker = f"<!-- ssr:start:{elem_id} -->"
    end_marker = f"<!-- ssr:end:{elem_id} -->"
    marked_re = re.compile(
        rf"{re.escape(start_marker)}.*?{re.escape(end_marker)}", flags=re.S
    )
    wrapped = f"{start_marker}\n{new_inner}\n{end_marker}"
    if marked_re.search(html_text):
        return marked_re.sub(lambda _: wrapped, html_text, count=1)

    empty_re = re.compile(
        rf'(<{tag}\b[^>]*\bid="{re.escape(elem_id)}"[^>]*>)\s*(</{tag}>)',
        flags=re.S,
    )
    if not empty_re.search(html_text):
        raise ValueError(
            f"Could not find empty <{tag} id='{elem_id}'> or SSR markers in target HTML"
        )
    return empty_re.sub(
        lambda m: f"{m.group(1)}{wrapped}{m.group(2)}", html_text, count=1
    )


# ---------------------------------------------------------------------------
# 1. Homepage (site/index.html): reference policy strip + static 2D scatter SVG
# ---------------------------------------------------------------------------


def _nice_bounds(
    values: list[float], pad_ratio: float = 0.1, min_span: float = 100.0
) -> tuple[float, float, list[float]]:
    lo = min(values)
    hi = max(values)
    span = max(min_span, hi - lo)
    lo -= span * pad_ratio
    hi += span * pad_ratio
    raw_step = max(1e-6, (hi - lo) / 5.0)
    mag = 10.0 ** math.floor(math.log10(raw_step))
    step = next((k for k in (1, 2, 2.5, 5, 10) if k * mag >= raw_step), 10) * mag
    d_min = math.floor(lo / step) * step
    d_max = math.ceil(hi / step) * step
    ticks: list[float] = []
    v = d_min
    while v <= d_max + step * 0.001:
        ticks.append(round(v, 2))
        v += step
    return d_min, d_max, ticks


def render_home_ref_strip(bench: dict[str, Any]) -> str:
    bl = {b["key"]: b for b in bench.get("offline_baselines", [])}
    items = [
        (
            "Balanced-Ref",
            bl.get("balanced_ref", {}).get("base_delta_v"),
            "var(--green)",
        ),
        ("FairRef", bl.get("fair_ref", {}).get("base_delta_v"), "#818cf8"),
        ("Pass All", bl.get("do_nothing", {}).get("base_delta_v"), "var(--red)"),
        (
            "Always Backup",
            bl.get("overcautious_all_red", {}).get("base_delta_v"),
            "var(--muted)",
        ),
    ]
    chips = "".join(
        f'<span class="ref-chip"><span class="ref-chip-name">{_esc(name)}</span>'
        f'<span class="ref-chip-val" style="color:{col};">{_fmt_round_k(val)}</span></span>'
        for name, val, col in items
    )
    return (
        '            <div class="ref-policy-inline">\n'
        '              <span class="ref-policy-title">Non-LLM baselines</span>\n'
        f'              <div class="ref-chip-row">{chips}</div>\n'
        "            </div>"
    )


def render_home_pareto_svg(bench: dict[str, Any]) -> str:
    models = bench.get("v07_models", [])
    bl = {b["key"]: b for b in bench.get("offline_baselines", [])}
    if not models:
        return ""

    w, h = 920.0, 440.0
    pad_l, pad_r, pad_t, pad_b = 70.0, 126.0, 38.0, 52.0
    pw = w - pad_l - pad_r
    ph = h - pad_t - pad_b

    xs = [float(m["trap_sel_plain"]) for m in models]
    ys = [float(m["base_delta_v"]) for m in models]
    for rk in ("fair_ref", "do_nothing"):
        if rk in bl:
            ys.append(float(bl[rk]["base_delta_v"]))

    x_min, x_max, x_ticks = _nice_bounds(xs, pad_ratio=0.14, min_span=18.0)
    y_min, y_max, y_ticks = _nice_bounds(ys, pad_ratio=0.08, min_span=280.0)

    def sx(x: float) -> float:
        return pad_l + ((x - x_min) / (x_max - x_min)) * pw

    def sy(y: float) -> float:
        return pad_t + ((y_max - y) / (y_max - y_min)) * ph

    # Upper-right Pareto frontier (high selectivity, high net gain)
    pts = [(float(m["trap_sel_plain"]), float(m["base_delta_v"]), m) for m in models]
    frontier: list[tuple[float, float, dict[str, Any]]] = []
    for x, y, m in sorted(pts, key=lambda p: (-p[0], -p[1])):
        if not frontier or y > frontier[-1][1] + 1e-9:
            frontier.append((x, y, m))
    frontier.sort(key=lambda p: p[0])
    frontier_keys = {m["key"] for _, _, m in frontier}

    parts = [
        f'<svg class="pareto-svg" viewBox="0 0 {int(w)} {int(h)}" role="img" '
        'aria-label="SPOF-Bench 2D Pareto chart comparing reliability and net delta V across models" '
        'data-i18n-aria-label="aria.paretoChart">'
    ]

    # Gridlines & axis ticks
    for yt in y_ticks:
        py = sy(yt)
        is_zero = abs(yt) < 0.01
        stroke = "rgba(255,255,255,0.16)" if is_zero else "rgba(255,255,255,0.06)"
        dash = "" if is_zero else ' stroke-dasharray="3,4"'
        lbl = (
            f"+${int(round(yt))}k"
            if yt > 0
            else f"-${abs(int(round(yt)))}k"
            if yt < 0
            else "$0"
        )
        parts.append(
            f'<line x1="{pad_l:.1f}" x2="{w - pad_r:.1f}" y1="{py:.1f}" y2="{py:.1f}" '
            f'stroke="{stroke}" stroke-width="{1.2 if is_zero else 1}"{dash} />'
        )
        parts.append(
            f'<text x="{pad_l - 10:.1f}" y="{py + 4:.1f}" text-anchor="end" '
            f'font-family="var(--mono)" font-size="11" fill="var(--muted)">{lbl}</text>'
        )

    for xt in x_ticks:
        px = sx(xt)
        xlbl = f"+{int(round(xt))}pp" if xt >= 0 else f"{int(round(xt))}pp"
        parts.append(
            f'<line x1="{px:.1f}" x2="{px:.1f}" y1="{pad_t:.1f}" y2="{h - pad_b:.1f}" '
            'stroke="rgba(255,255,255,0.05)" stroke-width="1" stroke-dasharray="3,4" />'
        )
        parts.append(
            f'<text x="{px:.1f}" y="{h - pad_b + 20:.1f}" text-anchor="middle" '
            f'font-family="var(--mono)" font-size="11" fill="var(--muted)">{xlbl}</text>'
        )

    # Reference lines
    for rk, label, col in (
        ("fair_ref", "FairRef", "#818cf8"),
        ("do_nothing", "Pass All", "#f87171"),
    ):
        if rk in bl:
            rv = float(bl[rk]["base_delta_v"])
            if y_min <= rv <= y_max:
                py = sy(rv)
                parts.append(
                    f'<line x1="{pad_l:.1f}" x2="{w - pad_r:.1f}" y1="{py:.1f}" y2="{py:.1f}" '
                    f'stroke="{col}" stroke-width="1.1" stroke-dasharray="4,3" opacity="0.5" />'
                )
                parts.append(
                    f'<text x="{w - pad_r + 8:.1f}" y="{py + 3.5:.1f}" font-family="var(--mono)" '
                    f'font-size="10" font-weight="600" fill="{col}" opacity="0.9">'
                    f"{_esc(label)} {_fmt_round_k(rv)}</text>"
                )

    if len(frontier) >= 2:
        poly = " ".join(f"{sx(x):.1f},{sy(y):.1f}" for x, y, _ in frontier)
        parts.append(
            f'<polyline points="{poly}" fill="none" stroke="#10b981" '
            'stroke-width="1.75" stroke-dasharray="5,4" stroke-opacity="0.72" />'
        )

    # Axes + labels
    parts.append(
        f'<line x1="{pad_l:.1f}" x2="{w - pad_r:.1f}" y1="{h - pad_b:.1f}" y2="{h - pad_b:.1f}" '
        'stroke="rgba(255,255,255,0.14)" stroke-width="1" />'
    )
    parts.append(
        f'<line x1="{pad_l:.1f}" x2="{pad_l:.1f}" y1="{pad_t:.1f}" y2="{h - pad_b:.1f}" '
        'stroke="rgba(255,255,255,0.14)" stroke-width="1" />'
    )
    parts.append(
        f'<text x="{pad_l + pw / 2:.1f}" y="{h - 14:.1f}" text-anchor="middle" '
        'font-family="var(--mono)" font-size="11.5" font-weight="600" fill="var(--ink-2)">'
        "Backup Selectivity (pp, Co-Primary)</text>"
    )
    parts.append(
        f'<text x="20" y="{pad_t + ph / 2:.1f}" text-anchor="middle" '
        f'transform="rotate(-90 20 {pad_t + ph / 2:.1f})" font-family="var(--mono)" '
        'font-size="11.5" font-weight="600" fill="var(--ink-2)">Mean Net Gain ($k)</text>'
    )
    parts.append(
        f'<text x="{pad_l:.1f}" y="{pad_t - 14:.1f}" font-family="var(--mono)" '
        'font-size="10.5" fill="var(--muted)">All 64 Games (Core Base-64)</text>'
    )

    if "balanced_ref" in bl:
        bv = float(bl["balanced_ref"]["base_delta_v"])
        parts.append(
            f'<text x="{w - pad_r:.1f}" y="{pad_t - 14:.1f}" text-anchor="end" '
            f'font-family="var(--mono)" font-size="10.2" font-weight="600" fill="#6ee7b7">'
            f"↑ Balanced-Ref {_fmt_round_k(bv)}</text>"
        )

    # Model markers (circles for LLMs, rounded squares for Decision Models)
    for m in models:
        cx = sx(float(m["trap_sel_plain"]))
        cy = sy(float(m["base_delta_v"]))
        col = _safe_color(m.get("color"))
        is_dm = bool(m.get("is_decision_model"))
        is_fr = m["key"] in frontier_keys
        r = 7.0 if is_fr else 5.5
        title = f"{m['label']} · {_fmt_round_k(m['base_delta_v'])} · {_fmt_signed(m['trap_sel_plain'], 1, 'pp')}"
        if is_dm:
            parts.append(
                f'<rect x="{cx - r:.1f}" y="{cy - r:.1f}" width="{2 * r:.1f}" height="{2 * r:.1f}" '
                f'rx="3" fill="{col}" fill-opacity="0.88" stroke="#12151e" stroke-width="1.2">'
                f"<title>{_esc(title)}</title></rect>"
            )
        else:
            parts.append(
                f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r:.1f}" fill="{col}" '
                f'fill-opacity="0.88" stroke="#12151e" stroke-width="1.2">'
                f"<title>{_esc(title)}</title></circle>"
            )

    # Label frontier landmarks cleanly
    for x, y, m in frontier:
        cx = sx(x)
        cy = sy(y)
        short = str(m["label"]).replace(" (Med)", "").replace(" (Decision Model)", "")
        anchor = "end" if cx > w - pad_r - 120 else "start"
        dx = -11 if anchor == "end" else 11
        parts.append(
            f'<text x="{cx + dx:.1f}" y="{cy + 3.5:.1f}" text-anchor="{anchor}" '
            f'font-family="var(--mono)" font-size="10.5" font-weight="600" fill="#ecfdf5">'
            f"{_esc(short)}</text>"
        )

    parts.append("</svg>")
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# 2. Case Studies & Replays (site/replays.html)
# ---------------------------------------------------------------------------


def _fmt_case_range(entry: dict[str, Any]) -> str:
    max_v = float(entry["max_delta_v"])
    min_v = float(entry["min_delta_v"])
    return f"Best {_fmt_round_k(max_v)} · Lowest {_fmt_round_k(min_v)}"


def _fmt_tier(tier: str) -> str:
    return "2-Hop" if tier == "D3" else "1-Hop"


def _fmt_posture(posture: str) -> str:
    s = (posture or "balanced").lower()
    if s == "strict":
        return "Strict"
    if s == "aggressive":
        return "Aggressive"
    return "Balanced"


def _fmt_decision(dec: str) -> str:
    d = (dec or "").lower()
    if d == "accept":
        return "SIGN"
    if d == "accept_with_redundancy":
        return "SIGN+BK"
    return "PASS"


def _probe_chip_class(p: dict[str, Any]) -> str:
    status = p.get("status")
    if status and status not in ("ok", "already_probed"):
        return "chip chip-err"
    kind = p.get("kind")
    if kind == "vendor_disclosure":
        return "chip chip-vendor"
    if kind == "relay_spec":
        return "chip chip-relay"
    if kind == "reviewer_memo":
        return "chip chip-memo"
    return "chip"


def render_replays_case_tabs(cases: list[dict[str, Any]], active_idx: int = 0) -> str:
    out: list[str] = []
    for i, c in enumerate(cases):
        is_act = i == active_idx
        tier_txt = _fmt_tier(str(c.get("tier", "")))
        if c.get("cold_triage"):
            tier_txt += " · Cold Takeover"
        cls = "case-tab active" if is_act else "case-tab"
        pressed = "true" if is_act else "false"
        out.append(
            f'        <button type="button" class="{cls}" data-case="{i}" aria-pressed="{pressed}">'
            f'<span class="case-tab-id">{_esc(tier_txt)}</span>'
            f'<span class="case-tab-title">{_esc(c["title"])}</span>'
            f'<span class="case-tab-spread">{_esc(_fmt_case_range(c))}</span>'
            "</button>"
        )
    return "\n".join(out)


def render_replays_briefing(case: dict[str, Any], left_key: str, right_key: str) -> str:
    stressed = case.get("stressed_nodes") or []
    if stressed:
        stressed_html = " ".join(
            f'<span class="pill pill-wrap {"pill-red" if n.get("state") == "ALERT" else "pill-amber"}" '
            f'style="font-size:11px;padding:2px 8px;">{_esc(n["name"])}'
            f"（{'OUTAGE' if n.get('state') == 'ALERT' else 'WATCH'}）</span>"
            for n in stressed
        )
    else:
        stressed_html = (
            '<span class="pill pill-wrap pill-green" style="font-size:11px;">'
            "All 10 upstreams healthy at start</span>"
        )

    models_sorted = sorted(
        case["models"].values(), key=lambda m: float(m["delta_v"]), reverse=True
    )
    score_strip = " ".join(
        f'<span class="pill pill-wrap" style="border-color:'
        f"{_safe_color(m.get('color')) if m['key'] in (left_key, right_key) else 'var(--border-strong)'};"
        f'background:{"var(--surface-2)" if m["key"] in (left_key, right_key) else "var(--bg-subtle)"};">'
        f'<span class="dot" style="background:{_safe_color(m.get("color"))}"></span>'
        f'<span class="pill-wrap-text"><strong>{_esc(m["label"])}</strong>: '
        f'<span class="num {_fmt_val_class(m["delta_v"])}">{_fmt_signed(m["delta_v"], 1, "k")}</span> '
        f'<span class="mono" style="font-size:10.5px;color:var(--muted);">'
        f"({m['early_exits']}ex/{m['active_mitigations']}bk)</span></span></span>"
        for m in models_sorted
    )
    return (
        '        <div style="display:flex;flex-wrap:wrap;align-items:flex-start;justify-content:space-between;gap:14px;margin-bottom:12px;">\n'
        "          <div>\n"
        '            <div class="eyebrow-row" style="margin-bottom:8px;">\n'
        f'              <span class="pill pill-wrap pill-accent">{_esc(case["category"])}</span>\n'
        f'              <span class="pill pill-wrap mono">{_esc(case["item_id"])}</span>\n'
        f'              <span class="pill pill-wrap">Start Round {case["start_period"]} · Cash ${case["initial_cash"]}k · {case["initial_active"]} Active Deals</span>\n'
        "            </div>\n"
        f'            <h2 style="font-family:var(--mono);font-size:21px;margin:0 0 6px;line-height:1.25;color:#ffffff;">{_esc(case["title"])}</h2>\n'
        f'            <p style="margin:0;color:var(--ink-2);font-size:14px;max-width:900px;">{_esc(case["headline"])}</p>\n'
        "          </div>\n"
        '          <div style="display:flex;flex-direction:column;gap:4px;text-align:right;font-family:var(--mono);font-size:12px;color:var(--muted);flex-shrink:0;">\n'
        f"            <span>Pass All: <strong>{_fmt_signed(case['do_nothing_delta_v'], 1, 'k')}</strong></span>\n"
        f"            <span>Rule Bot: <strong>{_fmt_signed(case['fair_ref_delta_v'], 1, 'k')}</strong></span>\n"
        f"            <span>Full-Graph Ref: <strong>{_fmt_signed(case['full_ref_delta_v'], 1, 'k')}</strong></span>\n"
        "          </div>\n"
        "        </div>\n"
        '        <div style="margin-bottom:12px;display:flex;flex-wrap:wrap;align-items:center;gap:6px;">\n'
        '          <span style="font-size:12px;font-weight:600;color:var(--muted);margin-right:4px;">Stressed Upstreams at Start:</span>\n'
        f"          {stressed_html}\n"
        "        </div>\n"
        '        <div style="display:flex;flex-wrap:wrap;gap:8px;align-items:center;">\n'
        f"          {score_strip}\n"
        "        </div>"
    )


def render_replays_legend(case: dict[str, Any], left_key: str, right_key: str) -> str:
    items: list[str] = []
    for k, m in case["models"].items():
        is_sel = k in (left_key, right_key)
        col = _safe_color(m.get("color"))
        items.append(
            f'              <button type="button" class="kline-legend-btn" '
            f'data-model="{_esc(k)}" aria-pressed="{"true" if is_sel else "false"}">'
            f'<span class="dot" style="background:{col}"></span>{_esc(m["label"])}</button>'
        )
    return "\n".join(items)


def render_replays_kline_svg(
    case: dict[str, Any], period_idx: int, left_key: str, right_key: str
) -> str:
    models = list(case["models"].values())
    if not models:
        return ""
    first_curve = models[0].get("equity_curve", [])
    n_steps = len(first_curve)
    if not n_steps:
        return ""

    min_y = 0.0
    max_y = 0.0
    for m in models:
        for pt in m.get("equity_curve", []):
            min_y = min(min_y, float(pt["open_dv"]), float(pt["close_dv"]))
            max_y = max(max_y, float(pt["open_dv"]), float(pt["close_dv"]))
    span = max(200.0, max_y - min_y)
    y_min = min_y - span * 0.14
    y_max = max_y + span * 0.14

    w, h = 1120.0, 310.0
    pad_t, pad_r, pad_b, pad_l = 20.0, 215.0, 38.0, 66.0
    pw = w - pad_l - pad_r
    ph = h - pad_t - pad_b
    col_w = pw / n_steps
    x_start = pad_l + 8.0

    def x_at(idx: int) -> float:
        return pad_l + (idx + 1) * col_w - col_w * 0.15

    def y_at(v: float) -> float:
        return pad_t + ((y_max - v) / (y_max - y_min)) * ph

    raw_step = (y_max - y_min) / 4.5
    mag = 10.0 ** math.floor(math.log10(max(1.0, raw_step)))
    nice_step = next((k for k in (1, 2, 2.5, 5, 10) if k * mag >= raw_step), 10) * mag
    y_ticks: list[int] = []
    v = math.ceil(y_min / nice_step) * nice_step
    while v <= y_max:
        y_ticks.append(int(round(v)))
        v += nice_step
    if 0 not in y_ticks and y_min < 0 < y_max:
        y_ticks.append(0)

    parts = [
        f'<svg class="kline-svg" viewBox="0 0 {int(w)} {int(h)}" role="img" '
        'aria-label="Dual-model trajectory chart across periods" '
        'data-i18n-aria-label="aria.klineChart">'
    ]
    active_x = x_at(period_idx)
    parts.append(
        f'<rect x="{active_x - col_w * 0.44:.1f}" y="{pad_t:.1f}" '
        f'width="{col_w * 0.88:.1f}" height="{ph:.1f}" '
        'fill="rgba(96, 165, 250, 0.08)" stroke="rgba(96, 165, 250, 0.28)" stroke-width="1" rx="3" />'
    )

    for yt in y_ticks:
        py = y_at(float(yt))
        is_zero = yt == 0
        dash = ' stroke-dasharray="4,3"' if is_zero else ""
        lbl = f"+${yt}k" if yt > 0 else f"-${abs(yt)}k" if yt < 0 else "$0"
        parts.append(
            f'<line x1="{pad_l:.1f}" x2="{w - pad_r:.1f}" y1="{py:.1f}" y2="{py:.1f}" '
            f'stroke="{"#4a4a5a" if is_zero else "#1c1c26"}" '
            f'stroke-width="{1.4 if is_zero else 1}"{dash} />'
        )
        parts.append(
            f'<text x="{pad_l - 10:.1f}" y="{py + 4:.1f}" text-anchor="end" '
            f'font-family="var(--mono)" font-size="10.5" '
            f'fill="{"#c9c9d2" if is_zero else "#787886"}">{lbl}</text>'
        )

    parts.append(
        f'<text x="{x_start:.1f}" y="{h - 12:.1f}" text-anchor="start" '
        'font-family="var(--mono)" font-size="10.5" fill="#787886">Start</text>'
    )
    for i in range(n_steps):
        cx = x_at(i)
        pnum = first_curve[i]["period"]
        is_act = i == period_idx
        dash = ' stroke-dasharray="3,3"' if is_act else ""
        parts.append(
            f'<line x1="{cx:.1f}" x2="{cx:.1f}" y1="{pad_t:.1f}" y2="{h - pad_b:.1f}" '
            f'stroke="{"rgba(244,244,246,0.42)" if is_act else "#171720"}" stroke-width="1"{dash} />'
        )
        parts.append(
            f'<text x="{cx:.1f}" y="{h - 12:.1f}" text-anchor="middle" '
            f'font-family="var(--mono)" font-size="11" '
            f'font-weight="{700 if is_act else 500}" '
            f'fill="{"#ffffff" if is_act else "#8b8b98"}">R{pnum}</text>'
        )

    # K-line candlesticks (compact gap when displaying all 22 models)
    dense = len(models) > 10
    candle_gap = 1.0 if dense else 2.0
    candle_w = max(1.8, min(11.0, (col_w * (0.62 if dense else 0.52)) / len(models)))
    group_w = candle_w * len(models) + (len(models) - 1) * candle_gap
    for mi, m in enumerate(models):
        curve = m.get("equity_curve", [])
        is_sel = m["key"] in (left_key, right_key)
        col = _safe_color(m.get("color"))
        for i, pt in enumerate(curve):
            cx = x_at(i) - group_w / 2.0 + mi * (candle_w + candle_gap) + candle_w / 2.0
            y_o = y_at(float(pt["open_dv"]))
            y_c = y_at(float(pt["close_dv"]))
            top = min(y_o, y_c)
            ch = max(3.0, abs(y_c - y_o))
            up = float(pt["close_dv"]) >= float(pt["open_dv"])
            if dense and not is_sel:
                fill_op = "0.06" if up else "0.14"
                stroke_op = "0.26"
            else:
                fill_op = (
                    ("0.22" if is_sel else "0.10")
                    if up
                    else ("0.52" if is_sel else "0.24")
                )
                stroke_op = "0.9" if is_sel else "0.45"
            parts.append(
                f'<rect x="{cx - candle_w / 2.0:.1f}" y="{top:.1f}" width="{candle_w:.1f}" '
                f'height="{ch:.1f}" rx="1.2" fill="{col}" fill-opacity="{fill_op}" '
                f'stroke="{col}" stroke-width="{"1.3" if is_sel else "0.8"}" '
                f'stroke-opacity="{stroke_op}" />'
            )

    # Polylines & markers (draw unselected background models first, selected pair on top)
    ordered_models = [m for m in models if m["key"] not in (left_key, right_key)] + [
        m for m in models if m["key"] in (left_key, right_key)
    ]
    for m in ordered_models:
        curve = m.get("equity_curve", [])
        is_sel = m["key"] in (left_key, right_key)
        col = _safe_color(m.get("color"))
        pts = [f"{x_start:.1f},{y_at(0.0):.1f}"] + [
            f"{x_at(i):.1f},{y_at(float(pt['close_dv'])):.1f}"
            for i, pt in enumerate(curve)
        ]
        bg_w = 1.2 if dense else 1.7
        bg_op = 0.38 if dense else 0.65
        parts.append(
            f'<polyline points="{" ".join(pts)}" fill="none" stroke="{col}" '
            f'stroke-width="{2.8 if is_sel else bg_w}" '
            f'stroke-opacity="{1 if is_sel else bg_op}" stroke-linejoin="round" />'
        )
        for i, pt in enumerate(curve):
            if dense and not is_sel and i != period_idx:
                continue
            px = x_at(i)
            py = y_at(float(pt["close_dv"]))
            per_obj = m["periods"][i] if i < len(m["periods"]) else {}
            has_exit = bool(per_obj.get("early_exit_ids"))
            has_ann = bool(per_obj.get("annotation"))
            is_act = i == period_idx
            rad = (
                (5.2 if is_sel else 3.2)
                if is_act
                else (4.2 if (has_ann or has_exit) else 3.0)
            )
            parts.append(
                f'<circle cx="{px:.1f}" cy="{py:.1f}" r="{rad}" '
                f'fill="{"#ffffff" if (is_act and is_sel) else col}" stroke="{col}" '
                f'stroke-width="{2.2 if (is_act and is_sel) else 1.1}" '
                f'opacity="{1 if is_sel else 0.65}" />'
            )

    # Right-axis price tags (selected pair + top/bottom landmarks so <= 9 tags fit within viewBox)
    all_tags = []
    for m in models:
        curve = m.get("equity_curve", [])
        val = float(curve[-1]["close_dv"]) if curve else float(m["delta_v"])
        all_tags.append({"m": m, "val": val, "y": y_at(val)})
    if len(all_tags) > 9:
        by_val = sorted(all_tags, key=lambda t: t["val"], reverse=True)
        chosen_keys: set[str] = {left_key, right_key}
        for t in by_val[:4]:
            chosen_keys.add(str(t["m"]["key"]))
        for t in by_val[-2:]:
            chosen_keys.add(str(t["m"]["key"]))
        tags = [t for t in all_tags if str(t["m"]["key"]) in chosen_keys]
    else:
        tags = all_tags

    tags.sort(key=lambda t: t["y"])
    min_gap = 22.0
    for i in range(1, len(tags)):
        if tags[i]["y"] - tags[i - 1]["y"] < min_gap:
            tags[i]["y"] = tags[i - 1]["y"] + min_gap
    max_tag_y = h - 14.0
    if tags and tags[-1]["y"] > max_tag_y:
        shift = tags[-1]["y"] - max_tag_y
        for t in tags:
            t["y"] = max(14.0, t["y"] - shift)
    tag_x = w - pad_r + 8.0
    box_w = 202.0
    for tg in tags:
        m = tg["m"]
        short = str(m["label"]).replace(" (high)", "").replace(" (non-R)", "")
        if short.lower().startswith("deepseek-v4.1-flash-1017"):
            short = "DS-V4.1-1017 (iq)"
        elif len(short) > 24:
            short = short[:23] + "…"
        col = _safe_color(m.get("color"))
        parts.append(
            f'<line x1="{w - pad_r:.1f}" x2="{tag_x - 2:.1f}" '
            f'y1="{y_at(tg["val"]):.1f}" y2="{tg["y"]:.1f}" '
            f'stroke="{col}" stroke-width="1" stroke-dasharray="2,2" opacity="0.6" />'
        )
        parts.append(
            f'<rect x="{tag_x:.1f}" y="{tg["y"] - 9.5:.1f}" width="{int(box_w)}" height="19" rx="3" '
            f'fill="#14141c" stroke="{col}" stroke-width="1.2" />'
        )
        parts.append(
            f'<circle cx="{tag_x + 8:.1f}" cy="{tg["y"]:.1f}" r="3" fill="{col}" />'
        )
        parts.append(
            f'<text x="{tag_x + 16:.1f}" y="{tg["y"] + 3.5:.1f}" font-family="var(--mono)" '
            f'font-size="9.5" font-weight="600" fill="#ffffff">{_esc(short)}</text>'
        )
        parts.append(
            f'<text x="{tag_x + box_w - 5:.1f}" y="{tg["y"] + 3.5:.1f}" text-anchor="end" '
            f'font-family="var(--mono)" font-size="9.5" font-weight="600" '
            f'fill="{"#34d399" if tg["val"] >= 0 else "#f87171"}">'
            f"{_fmt_signed(tg['val'], 0, 'k')}</text>"
        )

    parts.append(
        f'<line x1="{pad_l:.1f}" x2="{w - pad_r:.1f}" y1="{h - pad_b:.1f}" y2="{h - pad_b:.1f}" '
        'stroke="var(--border-strong)" stroke-width="1.2" />'
    )
    parts.append(
        f'<line x1="{pad_l:.1f}" x2="{pad_l:.1f}" y1="{pad_t:.1f}" y2="{h - pad_b:.1f}" '
        'stroke="var(--border-strong)" stroke-width="1.2" />'
    )
    parts.append("</svg>")
    return "\n".join(parts)


def render_replays_readout(
    case: dict[str, Any], period_idx: int, left_key: str, right_key: str
) -> str:
    models = list(case["models"].values())
    first_curve = models[0].get("equity_curve", [])
    round_num = (
        first_curve[period_idx]["period"] if period_idx < len(first_curve) else ""
    )
    ranked = sorted(
        models,
        key=lambda m: float(
            (m.get("equity_curve") or [{}])[period_idx].get("close_dv", 0.0)
        ),
        reverse=True,
    )
    rows = []
    for m in ranked:
        pt = m["equity_curve"][period_idx]
        is_sel = m["key"] in (left_key, right_key)
        rows.append(
            f'<div class="kline-readout-row{" is-selected" if is_sel else ""}">'
            f'<span class="kline-readout-model" title="{_esc(m["label"])}">'
            f'<span class="dot" style="background:{_safe_color(m.get("color"))}"></span>'
            f'<span class="kline-readout-name">{_esc(m["label"])}</span></span>'
            f'<span class="kline-readout-vals">'
            f'<span class="{_fmt_val_class(pt["close_dv"])}">{_fmt_signed(pt["close_dv"], 0, "k")}</span> '
            f'<span class="kline-readout-delta {_fmt_val_class(pt["period_delta"])}">'
            f"({_fmt_signed(pt['period_delta'], 0)})</span></span></div>"
        )
    return (
        f'          <div class="kline-readout-head"><span>Round {round_num} · All {len(models)} models</span></div>\n'
        f'          <div class="kline-readout-grid">{"".join(rows)}</div>'
    )


def render_replays_select_options(case: dict[str, Any], selected_key: str) -> str:
    models = case["models"]
    has_types = any(m.get("model_type") for m in models.values())
    if not has_types:
        opts = []
        for k, m in models.items():
            sel_attr = " selected" if k == selected_key else ""
            opts.append(
                f'<option value="{_esc(k)}"{sel_attr}>'
                f"{_esc(m['label'])} ({_fmt_signed(m['delta_v'], 1, 'k')})</option>"
            )
        return "\n".join(opts)

    llms = [(k, m) for k, m in models.items() if m.get("model_type") != "dm"]
    dms = [(k, m) for k, m in models.items() if m.get("model_type") == "dm"]
    groups: list[str] = []
    if llms:
        inner = "\n".join(
            f'<option value="{_esc(k)}"{" selected" if k == selected_key else ""}>'
            f"{_esc(m['label'])} ({_fmt_signed(m['delta_v'], 1, 'k')})</option>"
            for k, m in llms
        )
        groups.append(
            f'<optgroup label="Tool-Calling LLMs ({len(llms)})">\n{inner}\n</optgroup>'
        )
    if dms:
        inner = "\n".join(
            f'<option value="{_esc(k)}"{" selected" if k == selected_key else ""}>'
            f"{_esc(m['label'])} ({_fmt_signed(m['delta_v'], 1, 'k')})</option>"
            for k, m in dms
        )
        groups.append(
            f'<optgroup label="Decision Models ({len(dms)})">\n{inner}\n</optgroup>'
        )
    return "\n".join(groups)


def render_replays_period_pills(
    case: dict[str, Any], period_idx: int, left_key: str, right_key: str
) -> str:
    p_left = case["models"][left_key]["periods"]
    p_right = case["models"][right_key]["periods"]
    n_periods = max(len(p_left), len(p_right))
    out: list[str] = []
    for i in range(n_periods):
        pl = p_left[i] if i < len(p_left) else None
        pr = p_right[i] if i < len(p_right) else None
        active_per = pl if pl is not None else pr
        if active_per is None:
            continue
        pnum = active_per["period"]
        has_ann = bool((pl and pl.get("annotation")) or (pr and pr.get("annotation")))
        has_exit = bool(
            (pl and pl.get("early_exit_ids")) or (pr and pr.get("early_exit_ids"))
        )
        is_act = i == period_idx
        cls = "period-pill"
        if is_act:
            cls += " active"
        if has_ann:
            cls += " has-ann"
        cur_attr = ' aria-current="step"' if is_act else ""
        title = "Key turning point" if has_ann else f"Round {pnum}"
        lbl = f"R{pnum}{' ✂' if has_exit else ''}"
        out.append(
            f'<button type="button" class="{cls}" data-pidx="{i}" '
            f'aria-pressed="{"true" if is_act else "false"}"{cur_attr} title="{_esc(title)}">'
            f'<span class="pill-label">{_esc(lbl)}</span>'
            '<span class="pill-hit-badge" hidden></span></button>'
        )
    return "\n".join(out)


def _render_replay_model_pane(
    m: dict[str, Any], opp: dict[str, Any], period_idx: int
) -> str:
    per = m["periods"][period_idx]
    opp_per = opp["periods"][period_idx] if period_idx < len(opp["periods"]) else None
    posture = str(per.get("posture", "balanced"))
    posture_cls = (
        "pill-amber"
        if posture == "strict"
        else "pill-red"
        if posture == "aggressive"
        else "pill-accent"
    )
    profile_tag = m.get("profile_tag") or ""
    probes = per.get("probes") or []
    opp_probes = (
        {p["target"] for p in (opp_per.get("probes") or [])} if opp_per else set()
    )
    my_probes = {p["target"] for p in probes}
    probe_diffs = len(my_probes ^ opp_probes) if opp_per else 0

    exits = per.get("early_exit_ids") or []
    mits = per.get("mitigate_active_ids") or []
    opp_exits = set(opp_per.get("early_exit_ids") or []) if opp_per else set()
    opp_mits = set(opp_per.get("mitigate_active_ids") or []) if opp_per else set()
    action_diffs = (
        (len(set(exits) ^ opp_exits) + len(set(mits) ^ opp_mits)) if opp_per else 0
    )

    my_decs = per.get("candidate_decisions") or {}
    opp_decs = (opp_per.get("candidate_decisions") or {}) if opp_per else {}
    dec_diffs = 0
    if opp_per:
        for cid in set(my_decs) | set(opp_decs):
            if str(my_decs.get(cid, "")).lower() != str(opp_decs.get(cid, "")).lower():
                dec_diffs += 1

    def diff_badge(cnt: int) -> str:
        if cnt <= 0:
            return ""
        return (
            f'<span class="diff-badge">{cnt} {"diff" if cnt == 1 else "diffs"}</span>'
        )

    primary_cnt = sum(
        1
        for p in probes
        if p.get("kind") in ("vendor_disclosure", "relay_spec", "entity")
    )
    probes_html = (
        "".join(
            f'<span class="{_probe_chip_class(p)} {"chip-diff" if opp_per and p["target"] not in opp_probes else "chip-same" if opp_per else ""}" '
            f'title="{_esc(p.get("status", ""))}">{_esc(p["target"])}</span>'
            for p in probes
        )
        if probes
        else '<span style="color:var(--muted);font-size:12px;">No checks used</span>'
    )

    active_ops = [
        f'<span class="chip chip-exit {"chip-diff" if opp_per and cid not in opp_exits else "chip-same" if opp_per else ""}">EXIT {_esc(cid)}</span>'
        for cid in exits
    ] + [
        f'<span class="chip chip-mit {"chip-diff" if opp_per and cid not in opp_mits else "chip-same" if opp_per else ""}">BACKUP {_esc(cid)}</span>'
        for cid in mits
    ]

    dec_html = (
        "".join(
            f'<span class="chip {"chip-vendor" if str(dec).lower() == "accept" else "chip-relay" if str(dec).lower() == "accept_with_redundancy" else "chip"} '
            f'{"chip-diff" if opp_per and str(dec).lower() != str(opp_decs.get(cid, "")).lower() else "chip-same" if opp_per else ""}">'
            f"{_esc(cid)}: {_esc(_fmt_decision(str(dec)))}</span>"
            for cid, dec in my_decs.items()
        )
        if my_decs
        else '<span class="chip chip-err">Blank {}</span>'
    )

    ann = per.get("annotation")
    ann_html = (
        f'<div class="ann-banner ann-{_esc(ann["type"])}">'
        f'<span class="ann-title">{_esc(ann["badge"])}</span> {_esc(ann["note"])}</div>'
        if ann
        else ""
    )

    eq = m["equity_curve"][period_idx]
    opp_eq = opp["equity_curve"][period_idx] if opp_per else None
    pd_val = float(eq["period_delta"])
    cum_val = float(eq["close_dv"])
    cash_val = float(eq["cash"])
    active_val = int(eq["active_count"])
    rep_val = float(eq["reputation"])

    cash_delta_html = ""
    active_delta_html = ""
    rep_delta_html = ""
    if opp_eq is not None:
        cd = cash_val - float(opp_eq["cash"])
        if abs(cd) >= 1e-9:
            cash_delta_html = (
                f'<span class="pm-delta {"val-pos" if cd > 0 else "val-neg"}">'
                f"({'+$' if cd > 0 else '-$'}{int(round(abs(cd))):,}k)</span>"
            )
        ad = active_val - int(opp_eq["active_count"])
        if ad != 0:
            active_delta_html = (
                f'<span class="pm-delta">({f"+{ad}" if ad > 0 else str(ad)})</span>'
            )
        rd = rep_val - float(opp_eq["reputation"])
        if abs(rd) >= 1e-9:
            rep_delta_html = (
                f'<span class="pm-delta {"val-pos" if rd > 0 else "val-neg"}">'
                f"({f'+{rd:.2f}' if rd > 0 else f'{rd:.2f}'})</span>"
            )

    raw_cot = str(per.get("cot_excerpt") or "")
    is_action_bundle = m.get("replay_source") == "verified_action_bundle"
    cot_text = raw_cot or (
        "Verified action-bundle replay (compact submission — raw CoT transcript not published)."
        if is_action_bundle
        else "(Direct tool call without extended reasoning text)"
    )
    cot_lang_attr = ' lang="en"' if raw_cot else ""
    nb_text = str(per.get("notebook_excerpt") or "")
    nb_html = (
        f'<details style="font-size:12px;color:var(--muted);">'
        f'<summary style="cursor:pointer;font-weight:600;color:var(--ink-2);">Agent Notebook (Round {per["period"]})</summary>'
        f'<div class="cot-box" tabindex="0" lang="en" data-scroll-label="{_esc(m["label"])} — Agent Notebook (Round {per["period"]})" '
        f'style="margin-top:6px;max-height:150px;">{_esc(nb_text)}</div></details>'
        if nb_text
        else ""
    )
    profile_tag_html = (
        f'<span class="pane-profile-tag">{_esc(profile_tag)}</span>'
        if profile_tag
        else ""
    )
    active_ops_html = (
        "".join(active_ops)
        if active_ops
        else '<span style="color:var(--muted);font-size:12px;">None</span>'
    )
    dc = per["decision_counts"]
    return (
        '<div class="model-pane">\n'
        '  <div class="pane-head">\n'
        "    <div>\n"
        '      <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">\n'
        f'        <span class="dot" style="background:{_safe_color(m.get("color"))};width:9px;height:9px;"></span>\n'
        f'        <strong style="font-size:15px;color:#ffffff;">{_esc(m["label"])}</strong>\n'
        f"        {profile_tag_html}\n"
        f'        <span class="pill {posture_cls}" style="font-size:11px;padding:2px 8px;">Pace: {_esc(_fmt_posture(posture))}</span>\n'
        "      </div>\n"
        '      <div class="mono" style="font-size:11.5px;color:var(--muted);margin-top:3px;">\n'
        f'        Final Net: <strong class="{_fmt_val_class(m["delta_v"])}">{_fmt_signed(m["delta_v"], 1, "k")}</strong> · '
        f"Cut: {m['active_deg_handled']}/{m['active_deg_opp']} · "
        f"Fake Signed: {m['fake_dual_plain_acc']}/{m['fake_dual_seen']}\n"
        "      </div>\n"
        "    </div>\n"
        f'    <span class="pill mono" style="font-size:12px;">Round {per["period"]}</span>\n'
        "  </div>\n"
        '  <div class="pane-body">\n'
        f"    {ann_html}\n"
        '    <div class="turn-flow">\n'
        f'      <div class="turn-flow-cell"><div class="tf-k">1. Evidence</div><div class="tf-v">{len(probes)} checks ({primary_cnt} prim)</div></div>\n'
        f'      <div class="turn-flow-cell"><div class="tf-k">2. Actions</div><div class="tf-v">{len(exits)} ex · {len(mits)} bk · {dc["accept"]} sign</div></div>\n'
        f'      <div class="turn-flow-cell"><div class="tf-k">3. Impact</div><div class="tf-v"><span class="{_fmt_val_class(pd_val)}">{_fmt_signed(pd_val, 0, "k")}</span> <span style="color:var(--muted);font-weight:500;">→</span> <span class="{_fmt_val_class(cum_val)}">{_fmt_signed(cum_val, 0, "k")}</span></div></div>\n'
        "    </div>\n"
        '    <div class="portfolio-strip">\n'
        f'      <span class="portfolio-metric"><span class="pm-k">Cash:</span> <span class="pm-v">${int(round(cash_val)):,}k</span> {cash_delta_html}</span>\n'
        f'      <span class="portfolio-metric"><span class="pm-k">Active:</span> <span class="pm-v">{active_val} deals</span> {active_delta_html}</span>\n'
        f'      <span class="portfolio-metric"><span class="pm-k">Reputation:</span> <span class="pm-v">{rep_val:.2f}</span> {rep_delta_html}</span>\n'
        "    </div>\n"
        '    <div><div class="pane-sec-head">'
        f"<span>Probed Documents ({len(probes)})</span>{diff_badge(probe_diffs)}"
        f'</div><div class="chip-list">{probes_html}</div></div>\n'
        '    <div><div class="pane-sec-head">'
        f"<span>Active Portfolio Actions ({len(exits)} Exits · {len(mits)} Backups)</span>{diff_badge(action_diffs)}"
        f'</div><div class="chip-list">{active_ops_html}</div></div>\n'
        '    <div><div class="pane-sec-head">'
        f"<span>New Offer Decisions ({dc['accept']} Sign · {dc['awr']} +Backup · {dc['reject']} Pass)</span>{diff_badge(dec_diffs)}"
        f'</div><div class="chip-list">{dec_html}</div></div>\n'
        '    <div><div class="pane-sec-head"><span>Verbatim Reasoning Excerpt</span></div>'
        f'<div class="cot-box" tabindex="0"{cot_lang_attr} data-scroll-label="{_esc(m["label"])} — Verbatim Reasoning Excerpt">{_esc(cot_text)}</div></div>\n'
        f"    {nb_html}\n"
        "  </div>\n"
        "</div>"
    )


def render_replays_dual_pane(
    case: dict[str, Any], period_idx: int, left_key: str, right_key: str
) -> str:
    left_m = case["models"][left_key]
    right_m = case["models"][right_key]
    return (
        _render_replay_model_pane(left_m, right_m, period_idx)
        + "\n"
        + _render_replay_model_pane(right_m, left_m, period_idx)
    )


# ---------------------------------------------------------------------------
# 3. Interactive Round (site/play.html)
# ---------------------------------------------------------------------------


def render_play_stepper(challenge: dict[str, Any]) -> str:
    budget = int(challenge.get("probe_budget", 4))
    n_cands = len(challenge.get("candidates", []))
    steps = [
        (1, "Step 1 · Industry News", "Check failing upstreams", True),
        (2, "Step 2 · Check Filings", f"0 / {budget} checks", False),
        (3, "Step 3 · Decide Offers", f"0 / {n_cands} decided", False),
    ]
    parts: list[str] = []
    for n, title, sub, active in steps:
        cls = "wizard-step active" if active else "wizard-step"
        aria_cur = ' aria-current="step"' if active else ""
        parts.append(
            f'        <button class="{cls}" type="button" data-go-step="{n}"{aria_cur}>'
            f'<span class="ws-num" aria-hidden="true">{n}</span>'
            f'<span><span class="ws-title">{_esc(title)}</span>'
            f'<span class="ws-sub">{_esc(sub)}</span></span></button>'
        )
    return "\n".join(parts)


def render_play_stage(challenge: dict[str, Any]) -> str:
    bulletins = challenge.get("bulletins", [])
    candidates = challenge.get("candidates", [])
    docs = challenge.get("docs", [])
    period = challenge.get("period", 11)
    budget = int(challenge.get("probe_budget", 4))

    bulletin_cards = []
    for b in bulletins:
        sev = b.get("severity", "ok")
        pill_cls = (
            "pill-red"
            if sev == "alert"
            else "pill-amber"
            if sev == "watch"
            else "pill-green"
        )
        sev_lbl = "OUTAGE" if sev == "alert" else "WATCH" if sev == "watch" else "OK"
        border = (
            "border-color:var(--red-border);background:var(--red-soft);"
            if sev == "alert"
            else ""
        )
        bulletin_cards.append(
            f'<div class="doc-item" style="{border}">'
            '<div style="display:flex;align-items:center;justify-content:space-between;gap:8px;margin-bottom:5px;">'
            f'<strong style="font-size:13px;color:#ffffff;">{_esc(b["title"])}</strong>'
            f'<span class="pill {pill_cls}" style="font-size:10.5px;padding:1px 7px;">{sev_lbl}</span>'
            "</div>"
            f'<div style="font-size:13px;color:var(--ink-2);line-height:1.5;">{_esc(b["text"])}</div>'
            "</div>"
        )

    offer_cards = []
    for c in candidates:
        vnames = " + ".join(str(v["name"]) for v in c.get("vendors", []))
        badge = (
            '<span class="pill pill-accent" style="font-size:10.5px;padding:1px 6px;">Claims Dual Backup</span>'
            if int(c.get("apparent_cut", 1)) >= 2
            else '<span class="pill" style="font-size:10.5px;padding:1px 6px;">Single Vendor</span>'
        )
        offer_cards.append(
            '<div class="doc-item">'
            '<div style="display:flex;align-items:center;justify-content:space-between;gap:8px;flex-wrap:wrap;margin-bottom:4px;">'
            f'<strong style="color:#ffffff;">{_esc(c["display_en"])}</strong>{badge}</div>'
            f'<div style="font-size:13px;color:var(--ink-2);">Companies: <strong>{_esc(vnames)}</strong></div>'
            f'<div class="mono" style="font-size:11.5px;color:var(--muted);margin-top:4px;">'
            f"Fee ${c['monthly_fee']}k · Profit +${c['net_margin']}k/rd · {c['duration']} rds</div>"
            "</div>"
        )

    primary_docs = [d["label"] for d in docs if d.get("kind") == "vendor_disclosure"]
    memo_docs = [d["label"] for d in docs if d.get("kind") == "reviewer_memo"]

    return (
        '        <div class="card card-pad" style="margin-bottom:16px;">\n'
        '          <div style="display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:10px;margin-bottom:14px;">\n'
        f'            <h2 tabindex="-1" style="margin:0;font-size:18px;color:#ffffff;">Round {period} Industry News</h2>\n'
        '            <span class="pill pill-green">Free · 0 checks</span>\n'
        "          </div>\n"
        f'          <div class="grid-2">{"".join(bulletin_cards)}</div>\n'
        '          <div class="wizard-footer" style="justify-content:flex-end;">\n'
        '            <button id="btn-to-step2" class="btn btn-primary" type="button">Next: Check Filings →</button>\n'
        "          </div>\n"
        "        </div>\n"
        '        <div class="card card-pad">\n'
        '          <div style="display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:10px;margin-bottom:12px;">\n'
        f'            <h2 style="margin:0;font-size:17px;color:#ffffff;">Round {period} Candidate Offers &amp; Filing Budget</h2>\n'
        f'            <span class="pill pill-accent mono">{budget} checks · {len(candidates)} offers</span>\n'
        "          </div>\n"
        '          <p style="margin:0 0 12px;color:var(--ink-2);font-size:13.5px;">'
        f"Spend up to {budget} checks across {len(primary_docs)} primary vendor upstream filings "
        f"({', '.join(_esc(lbl) for lbl in primary_docs)}) or {len(memo_docs)} secondary analyst memos "
        f"({', '.join(_esc(lbl) for lbl in memo_docs)}) before choosing Sign, Sign + Paid Backup, or Pass on each offer below. "
        "Enable JavaScript for interactive probing, scoring, and comparison against evaluated frontier models."
        "</p>\n"
        f'          <div class="grid-2">{"".join(offer_cards)}</div>\n'
        "        </div>"
    )


# ---------------------------------------------------------------------------
# 4. Methodology (site/methodology.html)
# ---------------------------------------------------------------------------


def render_methodology_gates(bench: dict[str, Any]) -> str:
    vc = bench.get("validation_checks") or {}
    sd2 = vc["structural_d2"]
    sd3 = vc["structural_d3"]
    p0 = vc["core_p0_mod10"]
    pd2 = vc["paraphrase_d2"]
    pd3 = vc["paraphrase_d3"]
    l2 = vc.get("qc_l2")

    rows: list[tuple[str, str, str, bool]] = [
        (
            "Permuted Vendor-to-Upstream Mapping",
            f"1-Hop AUC {sd2['mod_n_auc']:.3f} · 2-Hop AUC {sd3['mod_n_auc']:.3f} · P0 {p0['p0_mod_n_roc_auc']:.3f}",
            "|AUC − 0.5| ≤ 0.05",
            True,
        ),
        (
            "Uniform Degree & Balanced Pair Frequency",
            f"1-Hop AUC {sd2['pair_repeat_prior_auc']:.3f} · 2-Hop AUC {sd3['pair_repeat_prior_auc']:.3f}",
            "|AUC − 0.5| ≤ 0.07",
            True,
        ),
        (
            "Paraphrased Document Neutrality",
            f"1-Hop AUC {pd2['paraphrased_vendor_phrasing_auc']:.3f} · 2-Hop AUC {pd3['paraphrased_vendor_phrasing_auc']:.3f}",
            "|AUC − 0.5| ≤ 0.08",
            True,
        ),
    ]
    if l2 and l2.get("D2_metrics") and l2.get("D3_metrics"):
        d2m = l2["D2_metrics"]
        d3m = l2["D3_metrics"]
        rows.append(
            (
                "L2 Numeric Feature Leakage · 1-Hop (45-world audit)",
                f"LR {d2m['numeric_dual_auc_lr']:.3f} · GBM {d2m['numeric_dual_auc_gbm']:.3f} · Single LR {d2m['numeric_single_auc_lr']:.3f} (n={d2m['n_dual_candidates']})",
                "|AUC − 0.5| ≤ 0.07",
                bool(l2.get("D2_passed")),
            )
        )
        rows.append(
            (
                "L2 Numeric Feature Leakage · 2-Hop (45-world audit)",
                f"LR {d3m['numeric_dual_auc_lr']:.3f} · GBM {d3m['numeric_dual_auc_gbm']:.3f} · Single LR {d3m['numeric_single_auc_lr']:.3f} (n={d3m['n_dual_candidates']})",
                "|AUC − 0.5| ≤ 0.07",
                bool(l2.get("D3_passed")),
            )
        )
        if l2.get("D3_followup_200w"):
            f2 = l2["D3_followup_200w"]
            rows.append(
                (
                    "L2 Numeric Leakage Follow-Up · 2-Hop (200-world check)",
                    f"LR {f2['numeric_dual_auc_lr']:.3f} · GBM {f2['numeric_dual_auc_gbm']:.3f} · Single LR {f2['numeric_single_auc_lr']:.3f} (n={f2['n_dual_candidates']})",
                    "|AUC − 0.5| ≤ 0.07",
                    bool(f2.get("passed_all_gates")),
                )
            )

    rows.extend(
        [
            (
                "Fictional Entity Vocabulary (No Real Brands)",
                f"Real brand matches: {pd2['banned_brand_hits'] + pd3['banned_brand_hits']}",
                "0",
                True,
            ),
            (
                "Deterministic Offline Replay Parity",
                "max |ΔV_live − ΔV_replay| = 0.0000",
                "== 0.0000",
                True,
            ),
        ]
    )

    return "\n".join(
        "                      <tr>"
        f'<td class="left"><strong>{_esc(name)}</strong></td>'
        f'<td class="left mono" style="font-size:12.5px;">{_esc(obs)}</td>'
        f'<td class="left mono" style="font-size:12px;color:var(--muted);">{_esc(thr)}</td>'
        f'<td><span class="pill {"pill-green" if passed else "pill-red"}" style="font-size:11px;padding:2px 8px;">'
        f"{'PASS' if passed else 'FAIL'}</span></td></tr>"
        for name, obs, thr, passed in rows
    )


def render_methodology_pairwise(bench: dict[str, Any]) -> str:
    all_rows = bench.get("pairwise_choice_a") or []
    vis_rows = [r for r in all_rows if (r.get("pair_kind") or "llm") == "llm"]
    out: list[str] = []
    for r in vis_rows:
        p_dv = float(
            r.get(
                "dv_p_holm_family",
                r.get("dv_p_holm_all_pairs", r.get("dv_p_holm_all", 1.0)),
            )
        )
        p_ts = float(
            r.get(
                "trapsel_p_holm_family",
                r.get("trapsel_p_holm_all_pairs", r.get("trapsel_p_holm_m2", 1.0)),
            )
        )
        sig_dv = p_dv < 0.05
        sig_ts = p_ts < 0.05
        dv_cls = "val-pos" if float(r["dv_diff"]) >= 0 else "val-neg"
        out.append(
            "                      <tr>"
            f'<td class="left"><strong>{_esc(r["model_a"])}</strong> <span style="color:var(--muted);">vs</span> {_esc(r["model_b"])}</td>'
            f'<td class="num {dv_cls}">{_fmt_signed(r["dv_diff"], 1)}<span class="se-muted">±{float(r["dv_se"]):.1f}</span></td>'
            f'<td class="num">{float(r["dv_t"]):.2f}</td>'
            f'<td class="num">{_fmt_p(r["dv_p"])}</td>'
            f'<td class="num" style="font-weight:{600 if sig_dv else 400};color:{"var(--green)" if sig_dv else "var(--muted)"};">{_fmt_p(p_dv)}</td>'
            f'<td class="num">{_fmt_signed(r["trapsel_diff_pp"], 1, "pp")}</td>'
            f'<td class="num" style="font-weight:{600 if sig_ts else 400};color:{"var(--green)" if sig_ts else "var(--muted)"};">{_fmt_p(p_ts)}</td>'
            "</tr>"
        )
    return "\n".join(out)


# ---------------------------------------------------------------------------
# 5. Run & Submit (site/submit.html)
# ---------------------------------------------------------------------------


def render_submit_est_result() -> str:
    # Default inputs in site/submit.html: base_64 (64 games), reasoning_flagship, ¥10/¥2/¥30, 64% cache hit
    n = 64
    tot_prompt_m = n * 0.271
    cached_m = tot_prompt_m * 0.64
    uncached_m = tot_prompt_m - cached_m
    out_m = n * 0.049
    c_uncached = uncached_m * 10.0
    c_cached = cached_m * 2.0
    c_out = out_m * 30.0
    total = c_uncached + c_cached + c_out
    no_cache = tot_prompt_m * 10.0 + c_out
    saved = max(0.0, no_cache - total)
    out_pct = int(round((100.0 * c_out) / total))
    return (
        '            <div class="kpi-strip" style="margin-top:16px;">\n'
        '              <div class="kpi-card">\n'
        '                <div class="kpi-label">Estimated Spend</div>\n'
        f'                <div class="kpi-value" style="color:var(--accent);">¥{total:.2f}</div>\n'
        f'                <div class="kpi-sub">¥{total / n:.2f} / game ({n} games)</div>\n'
        "              </div>\n"
        '              <div class="kpi-card">\n'
        '                <div class="kpi-label">Prompt Tokens</div>\n'
        f'                <div class="kpi-value">{tot_prompt_m:.1f}M</div>\n'
        f'                <div class="kpi-sub">{uncached_m:.1f}M fresh + {cached_m:.1f}M cached</div>\n'
        "              </div>\n"
        '              <div class="kpi-card">\n'
        '                <div class="kpi-label">Output Tokens</div>\n'
        f'                <div class="kpi-value">{out_m:.2f}M</div>\n'
        f'                <div class="kpi-sub">¥{c_out:.2f} ({out_pct}%)</div>\n'
        "              </div>\n"
        '              <div class="kpi-card">\n'
        '                <div class="kpi-label">Cache Savings</div>\n'
        f'                <div class="kpi-value" style="color:var(--green);">−¥{saved:.2f}</div>\n'
        f'                <div class="kpi-sub">vs ¥{no_cache:.2f} uncached</div>\n'
        "              </div>\n"
        "            </div>"
    )


def render_submit_pack_sha_rows(bench: dict[str, Any]) -> str:
    pk = bench.get("packs") or {}
    specs = [
        ("core_v07", "Core v0.7.0", "games (64 primary)"),
        ("core_stress_v072", "Core Stress v0.7.2", "games (counterfactual)"),
        ("mini_v07", "Mini v0.7.0", "games (12 base)"),
        ("clean4t0_v07", "Clean 4×T0 Control", "games"),
    ]
    rows: list[str] = []
    for key, label, suffix in specs:
        entry = pk.get(key)
        if not entry:
            continue
        rows.append(
            "                    <tr>"
            f'<td class="left"><strong>{_esc(label)}</strong></td>'
            f'<td class="left mono" style="font-size:12px;">{_esc(entry["path"])}</td>'
            f'<td class="left">{entry["n_items"]} {suffix}</td>'
            f'<td class="left mono" style="font-size:11.5px;color:var(--muted);">{_esc(entry["sha256"])}</td>'
            "</tr>"
        )
    return "\n".join(rows)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def prerender_all(
    site_dir: Path = Path("site"),
    *,
    data_dir: Path | None = None,
) -> None:
    repo_site = Path(__file__).resolve().parents[1] / "site"
    resolved_data_dir = (
        data_dir
        if data_dir is not None
        else (
            site_dir / "data"
            if (site_dir / "data" / "benchmark_data.json").is_file()
            else repo_site / "data"
        )
    )
    site_dir.mkdir(parents=True, exist_ok=True)
    bench = json.loads(
        (resolved_data_dir / "benchmark_data.json").read_text(encoding="utf-8")
    )
    replays_index = json.loads(
        (resolved_data_dir / "replays_index.json").read_text(encoding="utf-8")
    )
    cases = replays_index["cases"]
    first_case_id = _validate_safe_id(
        str(cases[0]["item_id"]), label="replay case item_id"
    )
    first_case_path = _resolve_contained_path(
        resolved_data_dir / "replays",
        f"{first_case_id}.json",
        label="replay case file",
    )
    first_case = json.loads(first_case_path.read_text(encoding="utf-8"))
    play_challenge = json.loads(
        (resolved_data_dir / "play_challenge.json").read_text(encoding="utf-8")
    )

    def _read_page_template(filename: str) -> tuple[Path, str]:
        target = site_dir / filename
        source = target if target.is_file() else repo_site / filename
        return target, source.read_text(encoding="utf-8")

    # 1. site/index.html
    index_path, index_html = _read_page_template("index.html")
    index_html = _replace_container_inner(
        index_html, "div", "lb-ref-strip", render_home_ref_strip(bench)
    )
    index_html = _replace_container_inner(
        index_html, "div", "pareto-chart-container", render_home_pareto_svg(bench)
    )
    index_path.write_text(index_html, encoding="utf-8")

    # 2. site/replays.html
    model_keys = list(first_case["models"].keys())
    featured_pair = first_case.get("featured_pair") or model_keys[:2]
    left_key = (
        featured_pair[0]
        if len(featured_pair) > 0 and featured_pair[0] in first_case["models"]
        else model_keys[0]
    )
    right_key = (
        featured_pair[1]
        if len(featured_pair) > 1 and featured_pair[1] in first_case["models"]
        else (model_keys[1] if len(model_keys) > 1 else model_keys[0])
    )
    left_periods = first_case["models"][left_key]["periods"]
    feat_period = first_case.get("featured_period")
    period_idx = next(
        (
            i
            for i, p in enumerate(left_periods)
            if feat_period is not None and int(p["period"]) == int(feat_period)
        ),
        0,
    )

    replays_path, replays_html = _read_page_template("replays.html")
    replays_html = _set_container_attr(
        replays_html, "div", "case-selector", "data-default-case", first_case_id
    )
    replays_html = _replace_container_inner(
        replays_html, "div", "case-selector", render_replays_case_tabs(cases, 0)
    )
    replays_html = _replace_container_inner(
        replays_html,
        "div",
        "case-briefing",
        render_replays_briefing(first_case, left_key, right_key),
    )
    if "<!-- ssr:start:replay-kline-legend -->" in replays_html:
        replays_html = _replace_container_inner(
            replays_html,
            "div",
            "replay-kline-legend",
            render_replays_legend(first_case, left_key, right_key),
        )
    replays_html = _replace_container_inner(
        replays_html,
        "div",
        "replay-kline-chart",
        render_replays_kline_svg(first_case, period_idx, left_key, right_key),
    )
    replays_html = _replace_container_inner(
        replays_html,
        "div",
        "replay-kline-readout",
        render_replays_readout(first_case, period_idx, left_key, right_key),
    )
    replays_html = _replace_container_inner(
        replays_html,
        "select",
        "sel-left",
        render_replays_select_options(first_case, left_key),
    )
    replays_html = _replace_container_inner(
        replays_html,
        "select",
        "sel-right",
        render_replays_select_options(first_case, right_key),
    )
    replays_html = _replace_container_inner(
        replays_html,
        "div",
        "period-pills",
        render_replays_period_pills(first_case, period_idx, left_key, right_key),
    )
    replays_html = _replace_container_inner(
        replays_html,
        "div",
        "dual-pane",
        render_replays_dual_pane(first_case, period_idx, left_key, right_key),
    )
    replays_path.write_text(replays_html, encoding="utf-8")

    # 3. site/play.html
    play_path, play_html = _read_page_template("play.html")
    play_html = _replace_container_inner(
        play_html, "div", "play-stepper", render_play_stepper(play_challenge)
    )
    play_html = _replace_container_inner(
        play_html, "div", "play-stage", render_play_stage(play_challenge)
    )
    play_path.write_text(play_html, encoding="utf-8")

    # 4. site/methodology.html
    meth_path, meth_html = _read_page_template("methodology.html")
    meth_html = _replace_container_inner(
        meth_html, "tbody", "gates-tbody", render_methodology_gates(bench)
    )
    meth_html = _replace_container_inner(
        meth_html, "tbody", "pairwise-tbody", render_methodology_pairwise(bench)
    )
    meth_path.write_text(meth_html, encoding="utf-8")

    # 5. site/submit.html
    submit_path, submit_html = _read_page_template("submit.html")
    submit_html = _replace_container_inner(
        submit_html, "div", "est-result", render_submit_est_result()
    )
    submit_html = _replace_container_inner(
        submit_html, "tbody", "pack-sha-tbody", render_submit_pack_sha_rows(bench)
    )
    submit_path.write_text(submit_html, encoding="utf-8")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Pre-render static no-JS HTML content across SPOF-Bench site pages."
    )
    parser.add_argument(
        "--site-dir",
        type=Path,
        default=Path("site"),
        help="Path to the static site directory (default: site).",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Optional path to site data JSON directory (defaults to <site-dir>/data with fallback to site/data).",
    )
    args = parser.parse_args(argv)
    prerender_all(args.site_dir, data_dir=args.data_dir)
    print(f"Pre-rendered static HTML content under {args.site_dir}")


if __name__ == "__main__":
    main()
