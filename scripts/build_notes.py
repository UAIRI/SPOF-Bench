#!/usr/bin/env python3
"""Compile Markdown research notes under docs/notes/ into static HTML pages under site/notes/.

All generated pages comply with site/_headers CSP (`script-src 'self'`, zero inline
executable JavaScript), support bilingual EN/ZH UI chrome via site/assets/i18n.js +
site/assets/model-page.js, pull live metrics for featured models directly from
results/leaderboard_v0.7.json, and emit site/data/notes/index.json so sitemap.xml
and llms.txt stay in sync automatically.
"""

from __future__ import annotations

import argparse
import html
import json
import re
from pathlib import Path
from typing import Any
from urllib.parse import quote

SITE_DOMAIN = "https://spof-bench.uairi.org"
ZENODO_CONCEPT_DOI = "10.5281/zenodo.25221039"
ZENODO_CONCEPT_URL = f"https://doi.org/{ZENODO_CONCEPT_DOI}"

_HEX_COLOR_RE = re.compile(r"^#(?:[0-9a-fA-F]{3}|[0-9a-fA-F]{6})$")
_INLINE_LINK_RE = re.compile(r"\[([^\]]+)\]\(([^)\s]+)\)")
_INLINE_CODE_RE = re.compile(r"`([^`]+)`")
_INLINE_BOLD_RE = re.compile(r"\*\*([^*]+)\*\*")
_INLINE_ITALIC_RE = re.compile(r"(?<!\*)\*([^*]+)\*(?!\*)")
_ORDERED_LI_RE = re.compile(r"^\d+\.\s+(.*)$")


def _esc(val: Any) -> str:
    return html.escape("" if val is None else str(val), quote=True)


def _safe_color(val: Any, fallback: str = "#60a5fa") -> str:
    s = str(val or "").strip()
    return s if _HEX_COLOR_RE.fullmatch(s) else fallback


def _fmt_signed_k(val: float | None, dec: int = 1) -> str:
    if val is None:
        return "—"
    sign = "+" if val >= 0 else "-"
    return f"{sign}${abs(val):.{dec}f}k"


def _fmt_signed_pp(val: float | None) -> str:
    if val is None:
        return "—"
    sign = "+" if val >= 0 else ""
    return f"{sign}{val:.1f}pp"


def parse_frontmatter(
    raw_text: str, *, source_name: str = "<string>"
) -> tuple[dict[str, str], str]:
    """Parse simple YAML-style key: value frontmatter delimited by --- lines."""
    lines = raw_text.splitlines()
    if not lines or lines[0].strip() != "---":
        raise ValueError(f"{source_name}: missing opening '---' frontmatter delimiter")
    end_idx: int | None = None
    for idx in range(1, len(lines)):
        if lines[idx].strip() == "---":
            end_idx = idx
            break
    if end_idx is None:
        raise ValueError(f"{source_name}: missing closing '---' frontmatter delimiter")

    meta: dict[str, str] = {}
    for line in lines[1:end_idx]:
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if ":" not in stripped:
            raise ValueError(f"{source_name}: malformed frontmatter line: {line!r}")
        key, val = stripped.split(":", 1)
        meta[key.strip()] = val.strip().strip('"').strip("'")

    body = "\n".join(lines[end_idx + 1 :]).strip()
    if "```mermaid" in body.lower():
        raise ValueError(
            f"{source_name}: Mermaid blocks are disallowed in published notes; use editorial illustrations instead"
        )
    return meta, body


def _render_inline(text: str) -> str:
    """Render inline Markdown (code, links, bold, italic) safely with full HTML escaping."""
    placeholders: dict[str, str] = {}

    def _stash(rendered: str) -> str:
        token = f"\x00MD{len(placeholders)}\x00"
        placeholders[token] = rendered
        return token

    # 1. Inline code first so asterisks/brackets inside backticks are never re-parsed.
    def _code_repl(m: re.Match[str]) -> str:
        return _stash(f"<code>{_esc(m.group(1))}</code>")

    work = _INLINE_CODE_RE.sub(_code_repl, text)

    # 2. Markdown links
    def _link_repl(m: re.Match[str]) -> str:
        label_raw = m.group(1)
        href_raw = m.group(2).strip()
        label_html = _render_inline_emph(_esc(label_raw))
        is_ext = href_raw.startswith(("http://", "https://"))
        attrs = ' target="_blank" rel="noopener noreferrer"' if is_ext else ""
        return _stash(f'<a href="{_esc(href_raw)}"{attrs}>{label_html}</a>')

    work = _INLINE_LINK_RE.sub(_link_repl, work)

    # 3. Escape remaining literal text, then apply bold & italic
    work = _esc(work)
    work = _render_inline_emph(work)

    # 4. Restore stashed spans
    for token, rendered in placeholders.items():
        work = work.replace(_esc(token), rendered).replace(token, rendered)
    return work


def _render_inline_emph(escaped_text: str) -> str:
    out = _INLINE_BOLD_RE.sub(r"<strong>\1</strong>", escaped_text)
    out = _INLINE_ITALIC_RE.sub(r"<em>\1</em>", out)
    return out


def _split_md_table_row(line: str) -> list[str]:
    stripped = line.strip()
    if stripped.startswith("|"):
        stripped = stripped[1:]
    if stripped.endswith("|"):
        stripped = stripped[:-1]
    return [cell.strip() for cell in stripped.split("|")]


def _parse_table_alignments(sep_line: str) -> list[str]:
    cells = _split_md_table_row(sep_line)
    aligns: list[str] = []
    for cell in cells:
        c = cell.strip()
        if c.startswith(":") and c.endswith(":"):
            aligns.append("center")
        elif c.endswith(":"):
            aligns.append("right")
        else:
            aligns.append("left")
    return aligns


def _is_table_sep(line: str) -> bool:
    stripped = line.strip()
    if "|" not in stripped:
        return False
    cells = _split_md_table_row(stripped)
    return bool(cells) and all(
        bool(re.fullmatch(r":?-{3,}:?", c.strip())) for c in cells
    )


def render_markdown_to_html(body: str) -> tuple[str, list[dict[str, str]]]:
    """Convert clean Markdown body into semantic HTML and collect h2 headings."""
    lines = body.splitlines()
    blocks: list[str] = []
    headings: list[dict[str, str]] = []
    i = 0
    n = len(lines)

    while i < n:
        line = lines[i]
        stripped = line.strip()

        if not stripped:
            i += 1
            continue

        # Horizontal rule
        if stripped in {"---", "***", "___"}:
            blocks.append('<hr class="note-divider" />')
            i += 1
            continue

        # Fenced code block
        if stripped.startswith("```"):
            lang = stripped[3:].strip()
            code_lines: list[str] = []
            i += 1
            while i < n and not lines[i].strip().startswith("```"):
                code_lines.append(lines[i])
                i += 1
            if i < n:
                i += 1
            cls = (
                f' class="code-block lang-{_esc(lang)}"'
                if lang
                else ' class="code-block"'
            )
            blocks.append(f"<pre{cls}>{_esc(chr(10).join(code_lines))}</pre>")
            continue

        # Headings (h2 / h3)
        if stripped.startswith("## "):
            title = stripped[3:].strip()
            hid = f"sec-{len(headings) + 1}"
            headings.append({"id": hid, "title": title})
            blocks.append(f'<h2 id="{hid}">{_render_inline(title)}</h2>')
            i += 1
            continue
        if stripped.startswith("### "):
            title = stripped[4:].strip()
            blocks.append(f"<h3>{_render_inline(title)}</h3>")
            i += 1
            continue

        # Blockquote
        if stripped.startswith("> "):
            quote_lines: list[str] = []
            while i < n and lines[i].strip().startswith("> "):
                quote_lines.append(lines[i].strip()[2:].strip())
                i += 1
            q_html = "<br />".join(_render_inline(ql) for ql in quote_lines)
            blocks.append(f'<blockquote class="note-callout">{q_html}</blockquote>')
            continue

        # Markdown Table
        if "|" in stripped and i + 1 < n and _is_table_sep(lines[i + 1]):
            headers = _split_md_table_row(lines[i])
            aligns = _parse_table_alignments(lines[i + 1])
            i += 2
            body_rows: list[list[str]] = []
            while i < n and lines[i].strip() and "|" in lines[i]:
                body_rows.append(_split_md_table_row(lines[i]))
                i += 1

            def _cell_cls(col_idx: int, col_aligns: list[str] = aligns) -> str:
                al = col_aligns[col_idx] if col_idx < len(col_aligns) else "left"
                if al == "right":
                    return "num"
                if al == "center":
                    return "center"
                return "left"

            th_html = "".join(
                f'<th class="{_cell_cls(idx)}" scope="col">{_render_inline(h)}</th>'
                for idx, h in enumerate(headers)
            )
            tr_list: list[str] = []
            for row in body_rows:
                tds = "".join(
                    f'<td class="{_cell_cls(idx)}">{_render_inline(cell)}</td>'
                    for idx, cell in enumerate(row)
                )
                tr_list.append(f"<tr>{tds}</tr>")
            blocks.append(
                '<div class="table-wrap note-table-wrap">'
                '<div class="table-scroll">'
                '<table class="lb-table note-table">'
                f"<thead><tr>{th_html}</tr></thead>"
                f"<tbody>{''.join(tr_list)}</tbody>"
                "</table></div></div>"
            )
            continue

        # Unordered list
        if stripped.startswith("- "):
            items: list[str] = []
            while i < n and lines[i].strip().startswith("- "):
                items.append(f"<li>{_render_inline(lines[i].strip()[2:].strip())}</li>")
                i += 1
            blocks.append(f'<ul class="note-list">{"".join(items)}</ul>')
            continue

        # Ordered list
        if _ORDERED_LI_RE.match(stripped):
            items = []
            while i < n:
                m = _ORDERED_LI_RE.match(lines[i].strip())
                if not m:
                    break
                items.append(f"<li>{_render_inline(m.group(1).strip())}</li>")
                i += 1
            blocks.append(f'<ol class="note-list">{"".join(items)}</ol>')
            continue

        # Paragraph (join consecutive plain text lines)
        para_lines: list[str] = []
        while i < n:
            cur = lines[i].strip()
            if (
                not cur
                or cur.startswith(("#", "- ", "> ", "```"))
                or cur in {"---", "***", "___"}
                or _ORDERED_LI_RE.match(cur)
                or ("|" in cur and i + 1 < n and _is_table_sep(lines[i + 1]))
            ):
                break
            para_lines.append(cur)
            i += 1
        blocks.append(f"<p>{_render_inline(' '.join(para_lines))}</p>")

    return "\n        ".join(blocks), headings


def load_notes(notes_src_dir: Path = Path("docs/notes")) -> list[dict[str, Any]]:
    """Load and parse all Markdown research notes from docs/notes/*.md sorted by order."""
    if not notes_src_dir.is_dir():
        return []
    records: list[dict[str, Any]] = []
    for md_path in sorted(notes_src_dir.glob("*.md")):
        raw = md_path.read_text(encoding="utf-8")
        meta, body = parse_frontmatter(raw, source_name=str(md_path))
        slug = meta["slug"].strip()
        featured_models = [
            k.strip() for k in meta.get("featured_models", "").split(",") if k.strip()
        ]
        body_html, headings = render_markdown_to_html(body)
        records.append(
            {
                "source_file": md_path.as_posix(),
                "slug": slug,
                "order": int(meta.get("order", "999")),
                "date": meta.get("date", "2026-12-17"),
                "reading_min": int(meta.get("reading_min", "5")),
                "category_en": meta["category_en"],
                "category_zh": meta["category_zh"],
                "title_en": meta["title_en"],
                "title_zh": meta["title_zh"],
                "deck_en": meta["deck_en"],
                "deck_zh": meta["deck_zh"],
                "hero_image": meta["hero_image"],
                "hero_alt_en": meta.get("hero_alt_en", meta["title_en"]),
                "hero_alt_zh": meta.get("hero_alt_zh", meta["title_zh"]),
                "hero_caption_en": meta.get("hero_caption_en", ""),
                "hero_caption_zh": meta.get("hero_caption_zh", ""),
                "featured_models": featured_models,
                "featured_replay": meta.get("featured_replay", "").strip(),
                "body_html": body_html,
                "headings": headings,
                "canonical_url": f"{SITE_DOMAIN}/notes/{quote(slug)}.html",
                "hero_image_url": f"{SITE_DOMAIN}/assets/notes/{quote(meta['hero_image'])}",
            }
        )
    records.sort(key=lambda r: (r["order"], r["slug"]))
    return records


def _render_nav_html(prefix: str = "../") -> str:
    return f"""  <a class="skip-link" href="#main-content" data-i18n="nav.skip">Skip to main content</a>
  <nav class="site-nav" aria-label="Primary navigation" data-i18n-aria-label="nav.ariaPrimary">
    <div class="container nav-inner">
      <div class="brand-cluster">
        <a class="uairi-parent-link" href="https://uairi.org/" target="_blank" rel="noopener noreferrer" title="Universal Artificial Intelligence Research Institute">
          <svg viewBox="0 0 24 24" width="15" height="15" aria-hidden="true"><circle cx="12" cy="12" r="9" fill="none" stroke="currentColor" stroke-width="1.6"/><path d="M3 12h18M12 3c2.5 2.6 3.8 5.6 3.8 9s-1.3 6.4-3.8 9c-2.5-2.6-3.8-5.6-3.8-9S9.5 5.6 12 3z" fill="none" stroke="currentColor" stroke-width="1.6"/></svg>
          <span>UAIRI</span>
        </a>
        <span class="brand-sep">/</span>
        <a class="brand" href="{prefix}index.html">
          <img src="{prefix}favicon.svg" alt="SPOF-Bench logo" />
          <span>SPOF-Bench</span>
          <span class="brand-ver">v0.7</span>
        </a>
      </div>
      <div class="nav-links">
        <a href="{prefix}index.html" data-i18n="nav.leaderboard">Leaderboard</a>
        <a href="{prefix}models/index.html" data-i18n="nav.models">Models</a>
        <a href="{prefix}replays.html" data-i18n="nav.replays">Case studies</a>
        <a href="{prefix}submit.html" data-i18n="nav.submit">Run &amp; submit</a>
        <div class="nav-dropdown">
          <button type="button" class="nav-dropdown-trigger active" aria-expanded="false" aria-haspopup="true">
            <span data-i18n="nav.more">More</span>
            <svg class="nav-dropdown-caret" viewBox="0 0 12 12" width="11" height="11" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M3 4.5L6 7.5L9 4.5"/></svg>
          </button>
          <div class="nav-dropdown-menu" hidden>
            <a href="index.html" class="active" aria-current="page" data-i18n="nav.notes">Notes</a>
            <a href="{prefix}play.html" data-i18n="nav.play">Try a round</a>
            <a href="{prefix}methodology.html" data-i18n="nav.methodology">Methodology</a>
          </div>
        </div>
      </div>
      <div class="nav-right">
        <a class="btn btn-sm" href="https://github.com/UAIRI/SPOF-Bench" target="_blank" rel="noopener noreferrer">
          <svg viewBox="0 0 16 16" width="14" height="14" fill="currentColor" aria-hidden="true"><path d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 2-.27.68 0 1.36.09 2 .27 1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.013 8.013 0 0016 8c0-4.42-3.58-8-8-8z"/></svg>
          <span>GitHub</span>
        </a>
        <div class="lang-switch" role="group" aria-label="Language switcher" data-i18n-aria-label="nav.ariaLangSwitch">
          <button type="button" class="lang-btn active" data-lang="en" aria-pressed="true">EN</button>
          <button type="button" class="lang-btn" data-lang="zh" aria-pressed="false">中文</button>
        </div>
      </div>
    </div>
  </nav>"""


def _render_footer_html(prefix: str = "../") -> str:
    return f"""  <footer class="site-footer">
    <div class="container">
      <div class="footer-grid">
        <div style="display:grid;gap:6px;">
          <div class="brand-cluster">
            <a class="uairi-parent-link" style="padding:0;" href="https://uairi.org/" target="_blank" rel="noopener noreferrer">
              <svg viewBox="0 0 24 24" width="16" height="16" aria-hidden="true"><circle cx="12" cy="12" r="9" fill="none" stroke="currentColor" stroke-width="1.6"/><path d="M3 12h18M12 3c2.5 2.6 3.8 5.6 3.8 9s-1.3 6.4-3.8 9c-2.5-2.6-3.8-5.6-3.8-9S9.5 5.6 12 3z" fill="none" stroke="currentColor" stroke-width="1.6"/></svg>
              <span style="color:var(--text-color-kumo-strong);font-weight:600;">UAIRI</span>
            </a>
            <span class="brand-sep">/</span>
            <span style="font-weight:600;color:var(--text-color-kumo-strong);">SPOF-Bench 0.7</span>
          </div>
          <div data-i18n="footer.orgLine">Universal Artificial Intelligence Research Institute · Open methods for reliable AI systems.</div>
        </div>
        <div class="footer-links">
          <a href="https://uairi.org/" target="_blank" rel="noopener noreferrer">UAIRI ↗</a>
          <a href="{prefix}index.html" data-i18n="nav.leaderboard">Leaderboard</a>
          <a href="{prefix}models/index.html" data-i18n="nav.models">Models</a>
          <a href="index.html" data-i18n="nav.notes">Notes</a>
          <a href="{prefix}replays.html" data-i18n="nav.replays">Case studies</a>
          <a href="{prefix}play.html" data-i18n="nav.play">Try a round</a>
          <a href="{prefix}methodology.html" data-i18n="nav.methodology">Methodology</a>
          <a href="{prefix}submit.html" data-i18n="nav.submit">Run &amp; submit</a>
          <a href="{prefix}cited-by.html" data-i18n="nav.citedBy">Cited By</a>
          <a href="{ZENODO_CONCEPT_URL}" target="_blank" rel="noopener noreferrer">Zenodo DOI ↗</a>
          <a href="https://pypi.org/project/spof-bench/" target="_blank" rel="noopener noreferrer">PyPI ↗</a>
          <a href="https://github.com/UAIRI/SPOF-Bench" target="_blank" rel="noopener noreferrer">GitHub ↗</a>
          <a href="mailto:contact@uairi.org">contact@uairi.org</a>
        </div>
      </div>
      <div class="footer-bottom">
        <span data-i18n="footer.copyright">© 2026 Universal Artificial Intelligence Research Institute, Inc. All rights reserved.</span>
        <div style="display:flex;gap:14px;">
          <a href="{prefix}data/benchmark_data.json" data-i18n="footer.rawData">Leaderboard JSON</a>
          <a href="{prefix}data/notes/index.json" data-en="Notes JSON" data-zh="研究笔记 JSON">Notes JSON</a>
          <a href="{prefix}llms.txt">llms.txt</a>
        </div>
      </div>
    </div>
  </footer>"""


def render_note_html(
    note: dict[str, Any],
    *,
    models_by_key: dict[str, dict[str, Any]],
    rank_by_key: dict[str, int],
    n_models: int,
    prev_note: dict[str, Any] | None,
    next_note: dict[str, Any] | None,
) -> str:
    """Render one static editorial research note page under site/notes/<slug>.html."""
    canonical_url = str(note["canonical_url"])
    hero_rel = f"../assets/notes/{quote(str(note['hero_image']))}"
    hero_url = str(note["hero_image_url"])
    title_en = f"{note['title_en']} — SPOF-Bench Notes · UAIRI"
    title_zh = f"{note['title_zh']} — SPOF-Bench 研究笔记 · UAIRI"

    ld_json = json.dumps(
        {
            "@context": "https://schema.org",
            "@graph": [
                {
                    "@type": "TechArticle",
                    "@id": f"{canonical_url}#article",
                    "headline": note["title_en"],
                    "alternativeHeadline": note["title_zh"],
                    "description": note["deck_en"],
                    "url": canonical_url,
                    "image": {
                        "@type": "ImageObject",
                        "url": hero_url,
                        "width": 1344,
                        "height": 756,
                    },
                    "datePublished": note["date"],
                    "dateModified": note["date"],
                    "inLanguage": "zh-Hans",
                    "author": {
                        "@type": "Organization",
                        "@id": "https://uairi.org/#organization",
                        "name": "Universal Artificial Intelligence Research Institute",
                        "url": "https://uairi.org/",
                    },
                    "publisher": {
                        "@type": "Organization",
                        "@id": "https://uairi.org/#organization",
                        "name": "Universal Artificial Intelligence Research Institute",
                        "url": "https://uairi.org/",
                    },
                    "isPartOf": {"@id": f"{SITE_DOMAIN}/#website"},
                    "about": {"@id": f"{SITE_DOMAIN}/#dataset"},
                },
                {
                    "@type": "BreadcrumbList",
                    "itemListElement": [
                        {
                            "@type": "ListItem",
                            "position": 1,
                            "name": "SPOF-Bench",
                            "item": f"{SITE_DOMAIN}/",
                        },
                        {
                            "@type": "ListItem",
                            "position": 2,
                            "name": "Research Notes",
                            "item": f"{SITE_DOMAIN}/notes/",
                        },
                        {
                            "@type": "ListItem",
                            "position": 3,
                            "name": note["title_en"],
                            "item": canonical_url,
                        },
                    ],
                },
            ],
        },
        indent=2,
        ensure_ascii=False,
    )

    # Optional replay link banner
    replay_banner_html = ""
    if note["featured_replay"]:
        replay_href = f"../replays.html?case={note['featured_replay']}"
        replay_banner_html = f"""
      <div class="note-replay-banner">
        <div>
          <div class="mono" style="font-size:11.5px;color:var(--text-color-kumo-link);letter-spacing:0.04em;text-transform:uppercase;" data-en="Interactive decision trace" data-zh="配套交互式回放轨迹">Interactive decision trace</div>
          <p style="margin:4px 0 0;color:var(--ink-2);font-size:14px;" data-en="Step round by round through the exact tool calls, notes, and actions discussed in this piece." data-zh="打开完整病例回放，逐回合检视文中所讨论的查档调用、智能体笔记与原始推理日志。">Step round by round through the exact tool calls, notes, and actions discussed in this piece.</p>
        </div>
        <a class="btn btn-primary btn-sm" href="{_esc(replay_href)}" data-en="Inspect live replay →" data-zh="查看逐期回放 →">Inspect live replay →</a>
      </div>"""

    # Referenced Models grid (live metrics from leaderboard JSON)
    ref_cards: list[str] = []
    for mkey in note["featured_models"]:
        m = models_by_key.get(mkey)
        if m is None:
            continue
        rank = rank_by_key[mkey]
        dv = float(m["base_delta_v"])
        dv_cls = "val-pos" if dv >= 0 else "val-neg"
        sel_val = (
            float(m["trap_sel_plain"]) if m.get("trap_sel_plain") is not None else None
        )
        is_dm = bool(m.get("is_decision_model"))
        color = _safe_color(m.get("color"))
        ref_cards.append(
            f"""          <a class="note-model-card" href="../models/{_esc(quote(mkey))}.html">
            <div class="note-model-head">
              <span style="display:inline-flex;align-items:center;gap:8px;min-width:0;">
                <span class="model-dot {"model-dot-diamond" if is_dm else ""}" style="background:{_esc(color)}" aria-hidden="true"></span>
                <strong class="note-model-name">{_esc(m["label"])}</strong>
              </span>
              <span class="mono note-model-rank">#{rank}/{n_models}</span>
            </div>
            <div class="note-model-stats">
              <span class="mono {dv_cls}">{_esc(_fmt_signed_k(dv))}</span>
              <span class="mono" style="color:var(--text-color-kumo-subtle);">Sel {_esc(_fmt_signed_pp(sel_val))}</span>
              <span class="note-model-cta" data-en="Report →" data-zh="模型档案 →">Report →</span>
            </div>
          </a>"""
        )

    referenced_models_html = ""
    if ref_cards:
        referenced_models_html = f"""
    <section class="section" id="referenced-models" style="padding-top:24px;">
      <div class="container">
        <div class="note-article-shell">
          <div class="section-head" style="margin-bottom:14px;">
            <div class="section-head-text">
              <div class="section-kicker" data-en="Referenced models" data-zh="文中涉及模型">Referenced models</div>
              <h2 class="section-title" style="font-size:20px;" data-en="Explore full verified reports &amp; downloadable charts" data-zh="查看对应模型完整档案与可下载图表">Explore full verified reports &amp; downloadable charts</h2>
            </div>
            <a class="btn btn-sm" href="../index.html#leaderboard" data-en="Full leaderboard →" data-zh="返回总榜 →">Full leaderboard →</a>
          </div>
          <div class="note-model-grid">
{chr(10).join(ref_cards)}
          </div>
        </div>
      </div>
    </section>"""

    # Prev / Next note nav
    prev_html = (
        f'<a class="note-pager-card" href="{_esc(quote(str(prev_note["slug"])))}.html">'
        f'<span class="note-pager-dir" data-en="← Previous note" data-zh="← 上一篇研究笔记">← Previous note</span>'
        f'<strong data-en="{_esc(prev_note["title_en"])}" data-zh="{_esc(prev_note["title_zh"])}">{_esc(prev_note["title_zh"])}</strong>'
        "</a>"
        if prev_note
        else "<div></div>"
    )
    next_html = (
        f'<a class="note-pager-card note-pager-next" href="{_esc(quote(str(next_note["slug"])))}.html">'
        f'<span class="note-pager-dir" data-en="Next note →" data-zh="下一篇研究笔记 →">Next note →</span>'
        f'<strong data-en="{_esc(next_note["title_en"])}" data-zh="{_esc(next_note["title_zh"])}">{_esc(next_note["title_zh"])}</strong>'
        "</a>"
        if next_note
        else "<div></div>"
    )

    caption_html = ""
    if note["hero_caption_en"] or note["hero_caption_zh"]:
        caption_html = (
            f'<figcaption data-en="{_esc(note["hero_caption_en"])}" '
            f'data-zh="{_esc(note["hero_caption_zh"])}">{_esc(note["hero_caption_zh"] or note["hero_caption_en"])}</figcaption>'
        )

    return f"""<!DOCTYPE html>
<html lang="zh-Hans" data-mode="dark">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0, viewport-fit=cover" />
  <meta name="theme-color" content="#09090b" />
  <title>{_esc(title_en)}</title>
  <meta name="description" content="{_esc(note["deck_en"])}" />
  <meta name="author" content="Universal Artificial Intelligence Research Institute (UAIRI)" />
  <meta name="robots" content="index, follow, max-snippet:-1, max-image-preview:large, max-video-preview:-1" />
  <link rel="canonical" href="{_esc(canonical_url)}" />
  <link rel="alternate" hreflang="en" href="{_esc(canonical_url)}" />
  <link rel="alternate" hreflang="zh-Hans" href="{_esc(canonical_url)}?lang=zh" />
  <link rel="alternate" hreflang="x-default" href="{_esc(canonical_url)}" />
  <link rel="alternate" type="text/markdown" href="{SITE_DOMAIN}/llms.txt" title="LLM summary" />
  <link rel="alternate" type="text/markdown" href="{SITE_DOMAIN}/llms-full.txt" title="Full LLM reference" />
  <link rel="alternate" type="application/json" href="{SITE_DOMAIN}/data/notes/index.json" title="SPOF-Bench Research Notes JSON" />
  <meta property="og:type" content="article" />
  <meta property="og:site_name" content="SPOF-Bench · UAIRI" />
  <meta property="og:title" content="{_esc(note["title_en"])}" />
  <meta property="og:description" content="{_esc(note["deck_en"])}" />
  <meta property="og:url" content="{_esc(canonical_url)}" />
  <meta property="og:image" content="{_esc(hero_url)}" />
  <meta property="og:image:width" content="1344" />
  <meta property="og:image:height" content="756" />
  <meta property="og:image:alt" content="{_esc(note["hero_alt_en"])}" />
  <meta name="twitter:card" content="summary_large_image" />
  <meta name="twitter:title" content="{_esc(note["title_en"])}" />
  <meta name="twitter:description" content="{_esc(note["deck_en"])}" />
  <meta name="twitter:image" content="{_esc(hero_url)}" />
  <meta name="twitter:image:alt" content="{_esc(note["hero_alt_en"])}" />
  <script type="application/ld+json">
{ld_json}
  </script>
  <link rel="icon" type="image/svg+xml" href="../favicon.svg" />
  <link rel="preconnect" href="https://fonts.googleapis.com" />
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
  <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400;500;600&display=swap" rel="stylesheet" />
  <link rel="stylesheet" href="../assets/styles.css" />
</head>
<body data-title-en="{_esc(title_en)}" data-title-zh="{_esc(title_zh)}">
{_render_nav_html("../")}

  <header class="hero note-hero" style="padding:28px 0 12px;">
    <div class="container">
      <div class="note-article-shell">
        <div class="model-breadcrumb">
          <a href="../index.html" data-en="← SPOF-Bench" data-zh="← 返回官网首页">← SPOF-Bench</a>
          <span class="brand-sep">/</span>
          <a href="index.html" data-en="Research Notes" data-zh="研究笔记">Research Notes</a>
        </div>
        <div class="eyebrow-row" style="margin-top:12px;">
          <span class="pill pill-accent" data-en="{_esc(note["category_en"])}" data-zh="{_esc(note["category_zh"])}">{_esc(note["category_zh"])}</span>
          <span class="pill mono">{_esc(note["date"])}</span>
          <span class="pill mono" data-en="{note["reading_min"]} min read" data-zh="阅读约 {note["reading_min"]} 分钟">{note["reading_min"]} min read</span>
          <span class="pill mono">v0.7.0 · {n_models} models</span>
        </div>
        <h1 class="note-title" data-en="{_esc(note["title_en"])}" data-zh="{_esc(note["title_zh"])}">{_esc(note["title_zh"])}</h1>
        <p class="hero-lead note-deck" data-en="{_esc(note["deck_en"])}" data-zh="{_esc(note["deck_zh"])}">{_esc(note["deck_zh"])}</p>

        <figure class="note-hero-figure">
          <img src="{_esc(hero_rel)}" alt="{_esc(note["hero_alt_zh"])}" width="1344" height="756" loading="eager" />
          {caption_html}
        </figure>
      </div>
    </div>
  </header>

  <main id="main-content" tabindex="-1">
    <article class="section" style="padding-top:12px;padding-bottom:24px;">
      <div class="container">
        <div class="note-article-shell">
          <div class="note-prose">
            {note["body_html"]}
          </div>
          {replay_banner_html}
        </div>
      </div>
    </article>
{referenced_models_html}
    <section class="section" style="padding-top:12px;">
      <div class="container">
        <div class="note-article-shell">
          <nav class="note-pager" aria-label="Adjacent research notes">
            {prev_html}
            {next_html}
          </nav>
        </div>
      </div>
    </section>
  </main>

{_render_footer_html("../")}

  <script src="../assets/common.js"></script>
  <script src="../assets/i18n.js"></script>
  <script src="../assets/model-page.js"></script>
</body>
</html>
"""


def render_notes_index_html(
    notes: list[dict[str, Any]],
    *,
    updated_date: str,
    n_models: int,
) -> str:
    """Render static index page site/notes/index.html displaying all research notes."""
    canonical_url = f"{SITE_DOMAIN}/notes/"
    title_en = "Research Notes — SPOF-Bench · UAIRI"
    title_zh = "研究笔记 — SPOF-Bench · UAIRI"
    n_notes = len(notes)

    ld_json = json.dumps(
        {
            "@context": "https://schema.org",
            "@graph": [
                {
                    "@type": "CollectionPage",
                    "@id": f"{canonical_url}#collection",
                    "name": "SPOF-Bench Research Notes",
                    "url": canonical_url,
                    "description": f"Empirical findings, generational model analyses, and benchmark methodology essays grounded in SPOF-Bench v0.7.0 ({n_models} verified models).",
                    "dateModified": updated_date,
                    "isPartOf": {"@id": f"{SITE_DOMAIN}/#website"},
                    "about": {"@id": f"{SITE_DOMAIN}/#dataset"},
                    "publisher": {
                        "@type": "Organization",
                        "@id": "https://uairi.org/#organization",
                        "name": "Universal Artificial Intelligence Research Institute",
                        "url": "https://uairi.org/",
                    },
                },
                {
                    "@type": "BreadcrumbList",
                    "itemListElement": [
                        {
                            "@type": "ListItem",
                            "position": 1,
                            "name": "SPOF-Bench",
                            "item": f"{SITE_DOMAIN}/",
                        },
                        {
                            "@type": "ListItem",
                            "position": 2,
                            "name": "Research Notes",
                            "item": canonical_url,
                        },
                    ],
                },
            ],
        },
        indent=2,
        ensure_ascii=False,
    )

    cards_html: list[str] = []
    for note in notes:
        slug = str(note["slug"])
        hero_rel = f"../assets/notes/{quote(str(note['hero_image']))}"
        cards_html.append(
            f"""          <a class="note-card" href="{_esc(quote(slug))}.html">
            <div class="note-card-media">
              <img src="{_esc(hero_rel)}" alt="{_esc(note["hero_alt_zh"])}" width="1344" height="756" loading="lazy" />
            </div>
            <div class="note-card-body">
              <div class="note-card-meta">
                <span class="pill pill-accent" data-en="{_esc(note["category_en"])}" data-zh="{_esc(note["category_zh"])}">{_esc(note["category_en"])}</span>
                <span class="mono" style="font-size:11.5px;color:var(--text-color-kumo-subtle);">{_esc(note["date"])} · <span data-en="{note["reading_min"]} min" data-zh="{note["reading_min"]} 分钟">{note["reading_min"]} min</span></span>
              </div>
              <h2 class="note-card-title" data-en="{_esc(note["title_en"])}" data-zh="{_esc(note["title_zh"])}">{_esc(note["title_en"])}</h2>
              <p class="note-card-deck" data-en="{_esc(note["deck_en"])}" data-zh="{_esc(note["deck_zh"])}">{_esc(note["deck_en"])}</p>
              <div class="note-card-link" data-en="Read note →" data-zh="阅读全文 →">Read note →</div>
            </div>
          </a>"""
        )

    return f"""<!DOCTYPE html>
<html lang="en" data-mode="dark">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0, viewport-fit=cover" />
  <meta name="theme-color" content="#09090b" />
  <title>{_esc(title_en)}</title>
  <meta name="description" content="Empirical research notes from UAIRI SPOF-Bench v0.7.0 covering context distraction, fast vs. slow decision economics, diagnosis-to-action gaps, generational upgrades, cold takeover, and replay-verified benchmark design." />
  <meta name="author" content="Universal Artificial Intelligence Research Institute (UAIRI)" />
  <meta name="robots" content="index, follow, max-snippet:-1, max-image-preview:large, max-video-preview:-1" />
  <link rel="canonical" href="{_esc(canonical_url)}" />
  <link rel="alternate" hreflang="en" href="{_esc(canonical_url)}" />
  <link rel="alternate" hreflang="zh-Hans" href="{_esc(canonical_url)}?lang=zh" />
  <link rel="alternate" hreflang="x-default" href="{_esc(canonical_url)}" />
  <link rel="alternate" type="text/markdown" href="{SITE_DOMAIN}/llms.txt" title="LLM summary" />
  <link rel="alternate" type="text/markdown" href="{SITE_DOMAIN}/llms-full.txt" title="Full LLM reference" />
  <link rel="alternate" type="application/json" href="{SITE_DOMAIN}/data/notes/index.json" title="SPOF-Bench Research Notes JSON" />
  <meta property="og:type" content="website" />
  <meta property="og:site_name" content="SPOF-Bench · UAIRI" />
  <meta property="og:title" content="{_esc(title_en)}" />
  <meta property="og:description" content="Six empirical essays dissecting hidden single points of failure across {n_models} verified AI models on SPOF-Bench v0.7.0." />
  <meta property="og:url" content="{_esc(canonical_url)}" />
  <meta property="og:image" content="{SITE_DOMAIN}/assets/notes/context-distraction.jpg" />
  <meta property="og:image:alt" content="SPOF-Bench Research Notes cover art" />
  <meta name="twitter:card" content="summary_large_image" />
  <meta name="twitter:title" content="{_esc(title_en)}" />
  <meta name="twitter:description" content="Six empirical essays grounded in {n_models} replay-verified models on SPOF-Bench v0.7.0." />
  <meta name="twitter:image" content="{SITE_DOMAIN}/assets/notes/context-distraction.jpg" />
  <meta name="twitter:image:alt" content="SPOF-Bench Research Notes cover art" />
  <script type="application/ld+json">
{ld_json}
  </script>
  <link rel="icon" type="image/svg+xml" href="../favicon.svg" />
  <link rel="preconnect" href="https://fonts.googleapis.com" />
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
  <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400;500;600&display=swap" rel="stylesheet" />
  <link rel="stylesheet" href="../assets/styles.css" />
</head>
<body data-title-en="{_esc(title_en)}" data-title-zh="{_esc(title_zh)}">
{_render_nav_html("../")}

  <header class="hero" style="padding:28px 0 20px;">
    <div class="container">
      <div class="eyebrow-row">
        <span class="pill pill-accent" data-en="UAIRI Research Notes" data-zh="UAIRI 研究笔记">UAIRI Research Notes</span>
        <span class="pill mono">{n_notes} notes · {n_models} verified models · {_esc(updated_date)}</span>
      </div>
      <h1 data-en="Empirical Research Notes" data-zh="SPOF-Bench 实证研究笔记">Empirical Research Notes</h1>
      <p class="hero-lead" data-en="Deep-dive analyses of multi-hop context distraction, fast vs. slow model economics, diagnosis-to-action gaps, generational upgrades, and contamination-resistant benchmark design—every claim backed by 0.0000 replay-verified runs." data-zh="基于 {n_models} 款通过 0.0000 离线重放校验的模型实测数据，逐篇剖析上下文干扰、快慢思考经济学、诊断—行动鸿沟、代际演进、冷接管与评测方法论。">
        Deep-dive analyses of multi-hop context distraction, fast vs. slow model economics, diagnosis-to-action gaps, generational upgrades, and contamination-resistant benchmark design—every claim backed by 0.0000 replay-verified runs.
      </p>
      <div class="hero-actions" style="justify-content:flex-start;margin-top:12px;">
        <a class="btn btn-primary" href="../index.html#leaderboard" data-en="Interactive Leaderboard →" data-zh="查看交互主榜 →">Interactive Leaderboard →</a>
        <a class="btn" href="../models/index.html" data-en="All {n_models} Model Reports" data-zh="全部 {n_models} 款模型档案">All {n_models} Model Reports</a>
        <a class="btn" href="../data/notes/index.json" data-en="Notes JSON" data-zh="笔记目录 JSON">Notes JSON</a>
      </div>
    </div>
  </header>

  <main id="main-content" tabindex="-1">
    <section class="section" style="padding-top:12px;">
      <div class="container">
        <div class="notes-grid">
{chr(10).join(cards_html)}
        </div>
      </div>
    </section>
  </main>

{_render_footer_html("../")}

  <script src="../assets/common.js"></script>
  <script src="../assets/i18n.js"></script>
  <script src="../assets/model-page.js"></script>
</body>
</html>
"""


def build_all_notes(
    benchmark_data: dict[str, Any],
    *,
    notes_src_dir: Path = Path("docs/notes"),
    site_dir: Path = Path("site"),
    data_dir: Path | None = None,
) -> dict[str, Any]:
    """Compile all docs/notes/*.md files into site/notes/*.html + index.html + site/data/notes/index.json."""
    resolved_data_dir = data_dir if data_dir is not None else site_dir / "data"
    notes = load_notes(notes_src_dir)
    models = list(benchmark_data.get("v07_models", []))
    models_by_key = {str(m["key"]): m for m in models}
    rank_by_key = {str(m["key"]): idx for idx, m in enumerate(models, start=1)}
    updated_date = str(benchmark_data.get("site", {}).get("updated", "2026-12-17"))

    notes_html_dir = site_dir / "notes"
    notes_json_dir = resolved_data_dir / "notes"
    notes_html_dir.mkdir(parents=True, exist_ok=True)
    notes_json_dir.mkdir(parents=True, exist_ok=True)

    written_html: list[Path] = []
    index_entries: list[dict[str, Any]] = []

    for idx, note in enumerate(notes):
        hero_path = site_dir / "assets" / "notes" / str(note["hero_image"])
        if not hero_path.is_file():
            raise FileNotFoundError(
                f"Missing editorial illustration for {note['slug']}: {hero_path}"
            )
        prev_note = notes[idx - 1] if idx > 0 else None
        next_note = notes[idx + 1] if idx + 1 < len(notes) else None
        page_html = render_note_html(
            note,
            models_by_key=models_by_key,
            rank_by_key=rank_by_key,
            n_models=len(models),
            prev_note=prev_note,
            next_note=next_note,
        )
        out_path = notes_html_dir / f"{note['slug']}.html"
        out_path.write_text(page_html, encoding="utf-8")
        written_html.append(out_path)

        index_entries.append(
            {
                "slug": note["slug"],
                "order": note["order"],
                "date": note["date"],
                "reading_min": note["reading_min"],
                "category_en": note["category_en"],
                "category_zh": note["category_zh"],
                "title_en": note["title_en"],
                "title_zh": note["title_zh"],
                "deck_en": note["deck_en"],
                "deck_zh": note["deck_zh"],
                "hero_image": note["hero_image"],
                "hero_image_url": note["hero_image_url"],
                "canonical_url": note["canonical_url"],
                "featured_models": note["featured_models"],
                "featured_replay": note["featured_replay"] or None,
                "source_file": note["source_file"],
            }
        )

    index_html_path = notes_html_dir / "index.html"
    index_html_path.write_text(
        render_notes_index_html(notes, updated_date=updated_date, n_models=len(models)),
        encoding="utf-8",
    )

    index_json_path = notes_json_dir / "index.json"
    index_json_path.write_text(
        json.dumps(
            {
                "schema_version": "spofbench_notes_index_v1",
                "benchmark_version": str(
                    benchmark_data.get("site", {}).get("version", "v0.7.0")
                ),
                "updated": updated_date,
                "n_notes": len(index_entries),
                "notes": index_entries,
            },
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )

    return {
        "html_pages": written_html,
        "index_html": index_html_path,
        "index_json": index_json_path,
        "notes": index_entries,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Build static research notes under site/notes/ from docs/notes/*.md."
    )
    parser.add_argument(
        "--leaderboard",
        type=Path,
        default=Path("results/leaderboard_v0.7.json"),
        help="Input leaderboard JSON (default: results/leaderboard_v0.7.json).",
    )
    parser.add_argument(
        "--notes-src",
        type=Path,
        default=Path("docs/notes"),
        help="Source Markdown notes directory (default: docs/notes).",
    )
    parser.add_argument(
        "--site-dir",
        type=Path,
        default=Path("site"),
        help="Output static site root (default: site).",
    )
    args = parser.parse_args(argv)

    benchmark_data = json.loads(args.leaderboard.read_text(encoding="utf-8"))
    summary = build_all_notes(
        benchmark_data,
        notes_src_dir=args.notes_src,
        site_dir=args.site_dir,
    )
    print(
        f"Generated {len(summary['html_pages'])} research notes + index and "
        f"{summary['index_json']} under {args.site_dir}"
    )


if __name__ == "__main__":
    main()
