#!/usr/bin/env python3
"""Compile Markdown research notes under docs/notes/ into static EN and ZH HTML pages.

English prose is compiled from docs/notes/en/<filename>.md into site/notes/<slug>.html;
Chinese prose is compiled from docs/notes/<filename>.md into site/zh/notes/<slug>.html.
Both directory indices (site/notes/index.html and site/zh/notes/index.html) and
site/data/notes/index.json are generated deterministically with clean extensionless URLs,
reciprocal hreflang tags, root-relative asset paths, and strict CSP compliance
(`script-src 'self'`, zero inline executable JavaScript).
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
ORG_JSONLD: dict[str, Any] = {
    "@context": "https://schema.org",
    "@type": "Organization",
    "@id": "https://uairi.org/#organization",
    "name": "Universal Artificial Intelligence Research Institute",
    "alternateName": "UAIRI",
    "url": "https://uairi.org/",
    "logo": f"{SITE_DOMAIN}/favicon.svg",
    "image": f"{SITE_DOMAIN}/og-image.png",
    "description": (
        "Universal Artificial Intelligence Research Institute (UAIRI), an open-source AI "
        "research institute creating SPOF-Bench and reliability evaluations for LLM agents "
        "and decision models."
    ),
    "email": "contact@uairi.org",
    "sameAs": [
        f"{SITE_DOMAIN}/",
        "https://github.com/UAIRI",
        "https://github.com/UAIRI/SPOF-Bench",
        "https://huggingface.co/UAIRI",
        "https://huggingface.co/datasets/UAIRI/SPOF-Bench",
        "https://pypi.org/project/spof-bench/",
        "https://arxiv.org/abs/2612.46406",
        "https://doi.org/10.5281/zenodo.25221039",
    ],
}
ARXIV_URL = "https://arxiv.org/abs/2612.46406"
ZENODO_CONCEPT_DOI = "10.5281/zenodo.25221039"
ZENODO_CONCEPT_URL = f"https://doi.org/{ZENODO_CONCEPT_DOI}"

_HEX_COLOR_RE = re.compile(r"^#(?:[0-9a-fA-F]{3}|[0-9a-fA-F]{6})$")
_SAFE_SLUG_RE = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?$")
_INLINE_LINK_RE = re.compile(r"\[([^\]]+)\]\(([^)\s]+)\)")
_INLINE_CODE_RE = re.compile(r"`([^`]+)`")
_INLINE_BOLD_RE = re.compile(r"\*\*([^*]+)\*\*")
_INLINE_ITALIC_RE = re.compile(r"(?<!\*)\*([^*]+)\*(?!\*)")
_ORDERED_LI_RE = re.compile(r"^\d+\.\s+(.*)$")

_UTILITY_ROUTES = {"replays", "play", "methodology", "submit", "cited-by"}
_NOTE_WEBP_WIDTHS: tuple[int, ...] = (192, 672, 1344)


def _note_webp_srcset(hero_image: str) -> str:
    """Build a responsive WebP srcset string for a committed note cover image."""
    stem = Path(hero_image).stem
    return ", ".join(
        f"/assets/notes/{quote(f'{stem}-{width}w.webp')} {width}w"
        for width in _NOTE_WEBP_WIDTHS
    )


def _esc(val: Any) -> str:
    return html.escape("" if val is None else str(val), quote=True)


def _safe_jsonld_dumps(obj: Any) -> str:
    """Serialize JSON-LD safely for inline <script type='application/ld+json'> embedding."""
    raw = json.dumps(obj, indent=2, ensure_ascii=False)
    return raw.replace("&", "\\u0026").replace("<", "\\u003c").replace(">", "\\u003e")


def _validate_safe_slug(value: str, *, label: str) -> str:
    if not value or ".." in value or not _SAFE_SLUG_RE.fullmatch(value):
        raise ValueError(
            f"Unsafe {label} {value!r}: must match {_SAFE_SLUG_RE.pattern!r} without '..'"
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


def _rewrite_note_href(href_raw: str, *, lang: str = "en") -> str:
    """Normalize internal Markdown note links into clean extensionless root-relative URLs."""
    href = href_raw.strip()
    if not href or href.startswith(("http://", "https://", "mailto:", "#")):
        return href

    frag = ""
    if "#" in href:
        href, frag_part = href.split("#", 1)
        frag = f"#{frag_part}"

    query = ""
    if "?" in href:
        href, query_part = href.split("?", 1)
        query = f"?{query_part}"

    path = href
    while path.startswith("../"):
        path = path[3:]
    while path.startswith("./"):
        path = path[2:]
    path = path.lstrip("/")

    if path.endswith("/index.html"):
        path = path[: -len("/index.html")]
    elif path == "index.html":
        path = ""
    elif path.endswith(".html"):
        path = path[: -len(".html")]
    path = path.rstrip("/")

    is_zh = lang == "zh"
    if path in {"", "zh"}:
        out_path = "/zh" if is_zh else "/"
    elif path in {"models", "zh/models"}:
        out_path = "/zh/models" if is_zh else "/models"
    elif path.startswith("models/"):
        slug = path.split("/", 1)[1]
        out_path = f"/zh/models/{slug}" if is_zh else f"/models/{slug}"
    elif path.startswith("zh/models/"):
        slug = path.split("/", 2)[2]
        out_path = f"/zh/models/{slug}" if is_zh else f"/models/{slug}"
    elif path in {"notes", "zh/notes"}:
        out_path = "/zh/notes" if is_zh else "/notes"
    elif path.startswith("notes/"):
        slug = path.split("/", 1)[1]
        out_path = f"/zh/notes/{slug}" if is_zh else f"/notes/{slug}"
    elif path.startswith("zh/notes/"):
        slug = path.split("/", 2)[2]
        out_path = f"/zh/notes/{slug}" if is_zh else f"/notes/{slug}"
    elif path in _UTILITY_ROUTES:
        out_path = f"/{path}"
    elif "/" not in path and not path.startswith(("assets", "data", "llms")):
        # Same-directory note link like context-distraction.html
        out_path = f"/zh/notes/{path}" if is_zh else f"/notes/{path}"
    else:
        out_path = f"/{path}"

    return f"{out_path}{query}{frag}"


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


def _render_inline(text: str, *, lang: str = "en") -> str:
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
        href_raw = _rewrite_note_href(m.group(2).strip(), lang=lang)
        label_html = _render_inline_emph(_esc(label_raw))
        is_ext = href_raw.startswith(("http://", "https://"))
        attrs = ' target="_blank" rel="noopener noreferrer"' if is_ext else ""
        return _stash(f'<a href="{_esc(href_raw)}"{attrs}>{label_html}</a>')

    work = _INLINE_LINK_RE.sub(_link_repl, work)

    # 3. Escape remaining literal text, then apply bold & italic
    work = _esc(work)
    work = _render_inline_emph(work)

    # 4. Restore stashed spans in reverse insertion order so nested inline code inside links expands cleanly
    for token, rendered in reversed(list(placeholders.items())):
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


def render_markdown_to_html(
    body: str, *, lang: str = "en"
) -> tuple[str, list[dict[str, str]]]:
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
            code_lang = stripped[3:].strip()
            code_lines: list[str] = []
            i += 1
            while i < n and not lines[i].strip().startswith("```"):
                code_lines.append(lines[i])
                i += 1
            if i < n:
                i += 1
            cls = (
                f' class="code-block lang-{_esc(code_lang)}"'
                if code_lang
                else ' class="code-block"'
            )
            blocks.append(f"<pre{cls}>{_esc(chr(10).join(code_lines))}</pre>")
            continue

        # Headings (h2 / h3)
        if stripped.startswith("## "):
            title = stripped[3:].strip()
            hid = f"sec-{len(headings) + 1}"
            headings.append({"id": hid, "title": title})
            blocks.append(f'<h2 id="{hid}">{_render_inline(title, lang=lang)}</h2>')
            i += 1
            continue
        if stripped.startswith("### "):
            title = stripped[4:].strip()
            blocks.append(f"<h3>{_render_inline(title, lang=lang)}</h3>")
            i += 1
            continue

        # Blockquote
        if stripped.startswith("> "):
            quote_lines: list[str] = []
            while i < n and lines[i].strip().startswith("> "):
                quote_lines.append(lines[i].strip()[2:].strip())
                i += 1
            q_html = "<br />".join(_render_inline(ql, lang=lang) for ql in quote_lines)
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
                f'<th class="{_cell_cls(idx)}" scope="col">{_render_inline(h, lang=lang)}</th>'
                for idx, h in enumerate(headers)
            )
            tr_list: list[str] = []
            for row in body_rows:
                tds = "".join(
                    f'<td class="{_cell_cls(idx)}">{_render_inline(cell, lang=lang)}</td>'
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
                items.append(
                    f"<li>{_render_inline(lines[i].strip()[2:].strip(), lang=lang)}</li>"
                )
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
                items.append(
                    f"<li>{_render_inline(m.group(1).strip(), lang=lang)}</li>"
                )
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
        blocks.append(f"<p>{_render_inline(' '.join(para_lines), lang=lang)}</p>")

    return "\n        ".join(blocks), headings


def load_notes(notes_src_dir: Path = Path("docs/notes")) -> list[dict[str, Any]]:
    """Load and parse bilingual Markdown research notes from docs/notes/*.md and docs/notes/en/*.md."""
    if not notes_src_dir.is_dir():
        return []
    en_dir = notes_src_dir / "en"
    repo_root = Path(__file__).resolve().parents[1]

    notes_root_resolved = notes_src_dir.resolve()

    def _rel_source_posix(p: Path) -> str:
        resolved = p.resolve()
        try:
            return resolved.relative_to(repo_root).as_posix()
        except ValueError:
            pass
        try:
            return resolved.relative_to(notes_root_resolved).as_posix()
        except ValueError:
            return p.name

    records: list[dict[str, Any]] = []
    for md_path in sorted(notes_src_dir.glob("*.md")):
        raw_zh = md_path.read_text(encoding="utf-8")
        meta, body_zh = parse_frontmatter(raw_zh, source_name=str(md_path))
        slug = _validate_safe_slug(meta["slug"].strip(), label="note slug")
        hero_image = _validate_safe_slug(
            meta["hero_image"].strip(), label="note hero_image"
        )
        featured_models = [
            k.strip() for k in meta.get("featured_models", "").split(",") if k.strip()
        ]
        body_zh_html, headings_zh = render_markdown_to_html(body_zh, lang="zh")

        en_md_path = en_dir / md_path.name
        if en_md_path.is_file():
            raw_en = en_md_path.read_text(encoding="utf-8")
            meta_en, body_en = parse_frontmatter(raw_en, source_name=str(en_md_path))
            if meta_en.get("slug", "").strip() != slug:
                raise ValueError(
                    f"{en_md_path}: slug {meta_en.get('slug')!r} != Chinese slug {slug!r}"
                )
            body_en_html, headings_en = render_markdown_to_html(body_en, lang="en")
            source_file_en: str | None = _rel_source_posix(en_md_path)
        else:
            body_en_html, headings_en = render_markdown_to_html(body_zh, lang="en")
            source_file_en = None

        en_url = f"{SITE_DOMAIN}/notes/{quote(slug)}"
        zh_url = f"{SITE_DOMAIN}/zh/notes/{quote(slug)}"
        records.append(
            {
                "source_file": _rel_source_posix(md_path),
                "source_file_en": source_file_en,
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
                "hero_image": hero_image,
                "hero_alt_en": meta.get("hero_alt_en", meta["title_en"]),
                "hero_alt_zh": meta.get("hero_alt_zh", meta["title_zh"]),
                "hero_caption_en": meta.get("hero_caption_en", ""),
                "hero_caption_zh": meta.get("hero_caption_zh", ""),
                "featured_models": featured_models,
                "featured_replay": meta.get("featured_replay", "").strip(),
                "body_html": body_en_html,
                "body_en_html": body_en_html,
                "body_zh_html": body_zh_html,
                "headings": headings_en,
                "headings_en": headings_en,
                "headings_zh": headings_zh,
                "canonical_url": en_url,
                "zh_url": zh_url,
                "hero_image_url": f"{SITE_DOMAIN}/assets/notes/{quote(hero_image)}",
            }
        )
    records.sort(key=lambda r: (r["order"], r["slug"]))
    return records


def _render_nav_html(*, lang: str = "en") -> str:
    is_zh = lang == "zh"
    home_href = "/zh" if is_zh else "/"
    models_href = "/zh/models" if is_zh else "/models"
    notes_href = "/zh/notes" if is_zh else "/notes"
    skip_txt = "跳至主要内容" if is_zh else "Skip to main content"
    aria_nav = "主导航" if is_zh else "Primary navigation"
    aria_lang = "语言切换" if is_zh else "Language switcher"
    lb_txt = "榜单" if is_zh else "Leaderboard"
    models_txt = "模型档案" if is_zh else "Models"
    replays_txt = "案例回放" if is_zh else "Case studies"
    submit_txt = "运行与提交" if is_zh else "Run &amp; submit"
    more_txt = "其他" if is_zh else "More"
    notes_txt = "研究笔记" if is_zh else "Notes"
    play_txt = "亲自试一局" if is_zh else "Try a round"
    meth_txt = "评测方法" if is_zh else "Methodology"
    en_cls = "lang-btn" if is_zh else "lang-btn active"
    zh_cls = "lang-btn active" if is_zh else "lang-btn"
    en_pressed = "false" if is_zh else "true"
    zh_pressed = "true" if is_zh else "false"
    return f"""  <a class="skip-link" href="#main-content" data-i18n="nav.skip">{skip_txt}</a>
  <nav class="site-nav" aria-label="{aria_nav}" data-i18n-aria-label="nav.ariaPrimary">
    <div class="container nav-inner">
      <div class="brand-cluster">
        <a class="uairi-parent-link" href="https://uairi.org/" target="_blank" rel="noopener noreferrer" title="Universal Artificial Intelligence Research Institute">
          <svg viewBox="0 0 24 24" width="15" height="15" aria-hidden="true"><circle cx="12" cy="12" r="9" fill="none" stroke="currentColor" stroke-width="1.6"/><path d="M3 12h18M12 3c2.5 2.6 3.8 5.6 3.8 9s-1.3 6.4-3.8 9c-2.5-2.6-3.8-5.6-3.8-9S9.5 5.6 12 3z" fill="none" stroke="currentColor" stroke-width="1.6"/></svg>
          <span>UAIRI</span>
        </a>
        <span class="brand-sep">/</span>
        <a class="brand" href="{home_href}">
          <img src="/favicon.svg" alt="" />
          <span>SPOF-Bench</span>
          <span class="brand-ver">v0.7</span>
        </a>
      </div>
      <div class="nav-links">
        <a href="{home_href}" data-i18n="nav.leaderboard">{lb_txt}</a>
        <a href="{models_href}" data-i18n="nav.models">{models_txt}</a>
        <a href="/replays" data-i18n="nav.replays">{replays_txt}</a>
        <a href="/submit" data-i18n="nav.submit">{submit_txt}</a>
        <div class="nav-dropdown">
          <button type="button" class="nav-dropdown-trigger active" aria-expanded="false" aria-haspopup="true">
            <span data-i18n="nav.more">{more_txt}</span>
            <svg class="nav-dropdown-caret" viewBox="0 0 12 12" width="11" height="11" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M3 4.5L6 7.5L9 4.5"/></svg>
          </button>
          <div class="nav-dropdown-menu" hidden>
            <a href="{notes_href}" class="active" aria-current="page" data-i18n="nav.notes">{notes_txt}</a>
            <a href="/play" data-i18n="nav.play">{play_txt}</a>
            <a href="/methodology" data-i18n="nav.methodology">{meth_txt}</a>
          </div>
        </div>
      </div>
      <div class="nav-right">
        <a class="btn btn-sm" href="https://github.com/UAIRI/SPOF-Bench" target="_blank" rel="noopener noreferrer">
          <svg viewBox="0 0 16 16" width="14" height="14" fill="currentColor" aria-hidden="true"><path d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 2-.27.68 0 1.36.09 2 .27 1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.013 8.013 0 0016 8c0-4.42-3.58-8-8-8z"/></svg>
          <span>GitHub</span>
        </a>
        <div class="lang-switch" role="group" aria-label="{aria_lang}" data-i18n-aria-label="nav.ariaLangSwitch">
          <button type="button" class="{en_cls}" data-lang="en" lang="en" aria-pressed="{en_pressed}">EN</button>
          <button type="button" class="{zh_cls}" data-lang="zh" lang="zh-Hans" aria-pressed="{zh_pressed}">中文</button>
        </div>
      </div>
    </div>
  </nav>"""


def _render_footer_html(*, lang: str = "en") -> str:
    is_zh = lang == "zh"
    home_href = "/zh" if is_zh else "/"
    models_href = "/zh/models" if is_zh else "/models"
    notes_href = "/zh/notes" if is_zh else "/notes"
    col_bench = "评测基准" if is_zh else "Benchmark"
    col_res = "研究与方法" if is_zh else "Research"
    col_proj = "项目链接" if is_zh else "Project"
    lb_txt = "榜单" if is_zh else "Leaderboard"
    models_txt = "模型档案" if is_zh else "Models"
    replays_txt = "案例回放" if is_zh else "Case studies"
    submit_txt = "运行与提交" if is_zh else "Run &amp; submit"
    notes_txt = "研究笔记" if is_zh else "Notes"
    play_txt = "亲自试一局" if is_zh else "Try a round"
    meth_txt = "评测方法" if is_zh else "Methodology"
    cited_txt = "外部引用" if is_zh else "Cited By"
    raw_data = "榜单 JSON" if is_zh else "Leaderboard JSON"
    raw_rep = "回放 JSON" if is_zh else "Replays JSON"
    raw_cit = "引用 JSON" if is_zh else "Citations JSON"
    return f"""  <footer class="site-footer">
    <div class="container">
      <div class="footer-grid">
        <div class="footer-brand">
          <div class="brand-cluster">
            <a class="uairi-parent-link" style="padding:0;" href="https://uairi.org/" target="_blank" rel="noopener noreferrer">
              <svg viewBox="0 0 24 24" width="16" height="16" aria-hidden="true"><circle cx="12" cy="12" r="9" fill="none" stroke="currentColor" stroke-width="1.6"/><path d="M3 12h18M12 3c2.5 2.6 3.8 5.6 3.8 9s-1.3 6.4-3.8 9c-2.5-2.6-3.8-5.6-3.8-9S9.5 5.6 12 3z" fill="none" stroke="currentColor" stroke-width="1.6"/></svg>
              <span style="color:var(--text-color-kumo-strong);font-weight:600;">UAIRI</span>
            </a>
            <span class="brand-sep">/</span>
            <span style="font-weight:600;color:var(--text-color-kumo-strong);">SPOF-Bench 0.7</span>
          </div>
          <div class="footer-brand-org" data-i18n="footer.orgLine">Universal Artificial Intelligence Research Institute</div>
          <a class="footer-brand-contact" href="mailto:contact@uairi.org">contact@uairi.org</a>
        </div>
        <div class="footer-col">
          <div class="footer-col-title" data-i18n="footer.col.benchmark">{col_bench}</div>
          <div class="footer-links">
            <a href="{home_href}" data-i18n="nav.leaderboard">{lb_txt}</a>
            <a href="{models_href}" data-i18n="nav.models">{models_txt}</a>
            <a href="/replays" data-i18n="nav.replays">{replays_txt}</a>
            <a href="/submit" data-i18n="nav.submit">{submit_txt}</a>
          </div>
        </div>
        <div class="footer-col">
          <div class="footer-col-title" data-i18n="footer.col.research">{col_res}</div>
          <div class="footer-links">
            <a href="{notes_href}" data-i18n="nav.notes">{notes_txt}</a>
            <a href="/play" data-i18n="nav.play">{play_txt}</a>
            <a href="/methodology" data-i18n="nav.methodology">{meth_txt}</a>
            <a href="/cited-by" data-i18n="nav.citedBy">{cited_txt}</a>
          </div>
        </div>
        <div class="footer-col">
          <div class="footer-col-title" data-i18n="footer.col.project">{col_proj}</div>
          <div class="footer-links">
            <a href="https://github.com/UAIRI/SPOF-Bench" target="_blank" rel="noopener noreferrer">GitHub ↗</a>
            <a href="https://huggingface.co/datasets/UAIRI/SPOF-Bench" target="_blank" rel="noopener noreferrer">Hugging Face ↗</a>
            <a href="https://huggingface.co/datasets/evaleval/EEE_datastore" target="_blank" rel="noopener noreferrer">Every Eval Ever ↗</a>
            <a href="{ARXIV_URL}" target="_blank" rel="noopener noreferrer">arXiv ↗</a>
            <a href="{ZENODO_CONCEPT_URL}" target="_blank" rel="noopener noreferrer">Zenodo DOI ↗</a>
            <a href="https://pypi.org/project/spof-bench/" target="_blank" rel="noopener noreferrer">PyPI ↗</a>
            <a href="https://uairi.org/" target="_blank" rel="noopener noreferrer">UAIRI ↗</a>
          </div>
        </div>
      </div>
      <div class="footer-bottom">
        <span data-i18n="footer.copyright">© 2026 Universal Artificial Intelligence Research Institute, Inc.</span>
        <div class="footer-data-links">
          <a href="/data/benchmark_data.json" data-i18n="footer.rawData">{raw_data}</a>
          <a href="/data/replays_data.json" data-i18n="footer.rawReplays">{raw_rep}</a>
          <a href="/data/citations.json" data-i18n="footer.citationsJson">{raw_cit}</a>
          <a href="/llms.txt">llms.txt</a>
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
    lang: str = "en",
) -> str:
    """Render one static editorial research note page (EN or ZH)."""
    is_zh = lang == "zh"
    en_url = str(note["canonical_url"])
    zh_url = str(note["zh_url"])
    canonical_url = zh_url if is_zh else en_url
    hero_rel = f"/assets/notes/{quote(str(note['hero_image']))}"
    hero_srcset = _note_webp_srcset(str(note["hero_image"]))
    hero_url = str(note["hero_image_url"])

    title_en = f"{note['title_en']} — SPOF-Bench · UAIRI"
    title_zh = f"{note['title_zh']} — SPOF-Bench 研究笔记 · UAIRI"
    page_title = title_zh if is_zh else title_en
    og_title = note["title_zh"] if is_zh else note["title_en"]
    meta_desc = note["deck_zh"] if is_zh else note["deck_en"]
    hero_alt = note["hero_alt_zh"] if is_zh else note["hero_alt_en"]
    html_lang = "zh-Hans" if is_zh else "en"
    og_locale = "zh_CN" if is_zh else "en_US"
    og_locale_alt = "en_US" if is_zh else "zh_CN"

    home_href = "/zh" if is_zh else "/"
    notes_dir_href = "/zh/notes" if is_zh else "/notes"
    models_prefix = "/zh/models" if is_zh else "/models"
    notes_prefix = "/zh/notes" if is_zh else "/notes"

    org_ld_json = _safe_jsonld_dumps(ORG_JSONLD)
    ld_json = _safe_jsonld_dumps(
        {
            "@context": "https://schema.org",
            "@graph": [
                {
                    "@type": "TechArticle",
                    "@id": f"{canonical_url}#article",
                    "headline": note["title_zh"] if is_zh else note["title_en"],
                    "alternativeHeadline": note["title_en"]
                    if is_zh
                    else note["title_zh"],
                    "description": meta_desc,
                    "url": canonical_url,
                    "image": {
                        "@type": "ImageObject",
                        "url": hero_url,
                        "width": 1344,
                        "height": 756,
                    },
                    "datePublished": note["date"],
                    "dateModified": note["date"],
                    "inLanguage": html_lang,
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
                            "item": f"{SITE_DOMAIN}{home_href}",
                        },
                        {
                            "@type": "ListItem",
                            "position": 2,
                            "name": "研究笔记" if is_zh else "Research Notes",
                            "item": f"{SITE_DOMAIN}{notes_dir_href}",
                        },
                        {
                            "@type": "ListItem",
                            "position": 3,
                            "name": og_title,
                            "item": canonical_url,
                        },
                    ],
                },
            ],
        }
    )

    # Optional replay link banner
    replay_banner_html = ""
    if note["featured_replay"]:
        replay_href = f"/replays?case={note['featured_replay']}"
        banner_p = (
            "逐回合查看文中的查档调用与决策轨迹。"
            if is_zh
            else "Inspect the round-by-round tool calls and decisions from this note."
        )
        banner_btn = "查看逐期回放 →" if is_zh else "Inspect live replay →"
        replay_banner_html = (
            '\n          <div class="note-replay-banner">\n'
            f'            <p style="margin:0;color:var(--ink-2);font-size:14px;" data-en="Inspect the round-by-round tool calls and decisions from this note." data-zh="逐回合查看文中的查档调用与决策轨迹。">{banner_p}</p>\n'
            f'            <a class="btn btn-primary btn-sm" href="{_esc(replay_href)}" data-en="Inspect live replay →" data-zh="查看逐期回放 →">{banner_btn}</a>\n'
            "          </div>"
        )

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
            f"""          <a class="note-model-card" href="{models_prefix}/{_esc(quote(mkey))}">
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
            </div>
          </a>"""
        )

    referenced_models_html = ""
    if ref_cards:
        ref_heading = "文中涉及模型" if is_zh else "Referenced models"
        lb_cta = "返回总榜 →" if is_zh else "Full leaderboard →"
        referenced_models_html = f"""
    <section class="section" id="referenced-models" style="padding-top:24px;">
      <div class="container">
        <div class="note-article-shell">
          <div class="section-head" style="margin-bottom:14px;">
            <div class="section-head-text">
              <h2 class="section-title" style="font-size:20px;" data-en="Referenced models" data-zh="文中涉及模型">{ref_heading}</h2>
            </div>
            <a class="btn btn-sm" href="{home_href}#leaderboard" data-en="Full leaderboard →" data-zh="返回总榜 →">{lb_cta}</a>
          </div>
          <div class="note-model-grid">
{chr(10).join(ref_cards)}
          </div>
        </div>
      </div>
    </section>"""

    # Prev / Next note nav
    prev_dir_txt = "← 上一篇研究笔记" if is_zh else "← Previous note"
    next_dir_txt = "下一篇研究笔记 →" if is_zh else "Next note →"
    prev_html = (
        f'<a class="note-pager-card" href="{notes_prefix}/{_esc(quote(str(prev_note["slug"])))}">'
        f'<span class="note-pager-dir" data-en="← Previous note" data-zh="← 上一篇研究笔记">{prev_dir_txt}</span>'
        f'<strong data-en="{_esc(prev_note["title_en"])}" data-zh="{_esc(prev_note["title_zh"])}">{_esc(prev_note["title_zh"] if is_zh else prev_note["title_en"])}</strong>'
        "</a>"
        if prev_note
        else "<div></div>"
    )
    next_html = (
        f'<a class="note-pager-card note-pager-next" href="{notes_prefix}/{_esc(quote(str(next_note["slug"])))}">'
        f'<span class="note-pager-dir" data-en="Next note →" data-zh="下一篇研究笔记 →">{next_dir_txt}</span>'
        f'<strong data-en="{_esc(next_note["title_en"])}" data-zh="{_esc(next_note["title_zh"])}">{_esc(next_note["title_zh"] if is_zh else next_note["title_en"])}</strong>'
        "</a>"
        if next_note
        else "<div></div>"
    )

    caption_html = ""
    if note["hero_caption_en"] or note["hero_caption_zh"]:
        cap_txt = (
            note["hero_caption_zh"] or note["hero_caption_en"]
            if is_zh
            else note["hero_caption_en"] or note["hero_caption_zh"]
        )
        caption_html = (
            f'\n          <figcaption data-en="{_esc(note["hero_caption_en"])}" '
            f'data-zh="{_esc(note["hero_caption_zh"])}">{_esc(cap_txt)}</figcaption>'
        )

    bc_home = "← 返回官网首页" if is_zh else "← SPOF-Bench"
    bc_notes = "研究笔记" if is_zh else "Research Notes"
    cat_txt = note["category_zh"] if is_zh else note["category_en"]
    read_txt = (
        f"阅读约 {note['reading_min']} 分钟"
        if is_zh
        else f"{note['reading_min']} min read"
    )
    h1_txt = note["title_zh"] if is_zh else note["title_en"]
    deck_txt = note["deck_zh"] if is_zh else note["deck_en"]
    body_html = note["body_zh_html"] if is_zh else note["body_en_html"]
    pager_aria = "相邻研究笔记" if is_zh else "Adjacent research notes"

    return f"""<!DOCTYPE html>
<html lang="{html_lang}" data-mode="dark">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0, viewport-fit=cover" />
  <meta name="theme-color" content="#09090b" />
  <title>{_esc(page_title)}</title>
  <meta name="description" content="{_esc(meta_desc)}" />
  <meta name="author" content="Universal Artificial Intelligence Research Institute (UAIRI)" />
  <meta name="robots" content="index, follow, max-snippet:-1, max-image-preview:large, max-video-preview:-1" />
  <link rel="canonical" href="{_esc(canonical_url)}" />
  <link rel="alternate" hreflang="en" href="{_esc(en_url)}" />
  <link rel="alternate" hreflang="zh-Hans" href="{_esc(zh_url)}" />
  <link rel="alternate" hreflang="x-default" href="{_esc(en_url)}" />
  <link rel="alternate" type="text/markdown" href="{SITE_DOMAIN}/llms.txt" title="LLM summary" />
  <link rel="alternate" type="text/markdown" href="{SITE_DOMAIN}/llms-full.txt" title="Full LLM reference" />
  <link rel="alternate" type="application/json" href="{SITE_DOMAIN}/data/notes/index.json" title="SPOF-Bench Research Notes JSON" />
  <meta property="og:type" content="article" />
  <meta property="og:site_name" content="SPOF-Bench · UAIRI" />
  <meta property="og:locale" content="{og_locale}" />
  <meta property="og:locale:alternate" content="{og_locale_alt}" />
  <meta property="og:title" content="{_esc(og_title)}" />
  <meta property="og:description" content="{_esc(meta_desc)}" />
  <meta property="og:url" content="{_esc(canonical_url)}" />
  <meta property="og:image" content="{_esc(hero_url)}" />
  <meta property="og:image:width" content="1344" />
  <meta property="og:image:height" content="756" />
  <meta property="og:image:alt" content="{_esc(hero_alt)}" />
  <meta name="twitter:card" content="summary_large_image" />
  <meta name="twitter:title" content="{_esc(og_title)}" />
  <meta name="twitter:description" content="{_esc(meta_desc)}" />
  <meta name="twitter:image" content="{_esc(hero_url)}" />
  <meta name="twitter:image:alt" content="{_esc(hero_alt)}" />
  <script type="application/ld+json">
{org_ld_json}
  </script>
  <script type="application/ld+json">
{ld_json}
  </script>
  <link rel="icon" type="image/svg+xml" href="/favicon.svg" />
  <link rel="preconnect" href="https://fonts.googleapis.com" />
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
  <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400;500;600&display=swap" rel="stylesheet" />
  <link rel="stylesheet" href="/assets/styles.css" />
</head>
<body data-title-en="{_esc(title_en)}" data-title-zh="{_esc(title_zh)}">
{_render_nav_html(lang=lang)}

  <header class="hero note-hero" style="padding:28px 0 12px;">
    <div class="container">
      <div class="note-article-shell">
        <div class="model-breadcrumb">
          <a href="{home_href}" data-en="← SPOF-Bench" data-zh="← 返回官网首页">{bc_home}</a>
          <span class="brand-sep">/</span>
          <a href="{notes_dir_href}" data-en="Research Notes" data-zh="研究笔记">{bc_notes}</a>
        </div>
        <div class="eyebrow-row" style="margin-top:12px;">
          <span class="pill pill-accent" data-en="{_esc(note["category_en"])}" data-zh="{_esc(note["category_zh"])}">{_esc(cat_txt)}</span>
          <span class="pill mono">{_esc(note["date"])}</span>
          <span class="pill mono" data-en="{note["reading_min"]} min read" data-zh="阅读约 {note["reading_min"]} 分钟">{read_txt}</span>
        </div>
        <h1 class="note-title" data-en="{_esc(note["title_en"])}" data-zh="{_esc(note["title_zh"])}">{_esc(h1_txt)}</h1>
        <p class="hero-lead note-deck" data-en="{_esc(note["deck_en"])}" data-zh="{_esc(note["deck_zh"])}">{_esc(deck_txt)}</p>

        <figure class="note-hero-figure">
          <picture>
            <source type="image/webp" srcset="{_esc(hero_srcset)}" sizes="(max-width: 900px) 100vw, 820px" />
            <img src="{_esc(hero_rel)}" alt="{_esc(hero_alt)}" width="1344" height="756" loading="eager" />
          </picture>{caption_html}
        </figure>
      </div>
    </div>
  </header>

  <main id="main-content" tabindex="-1">
    <article class="section" style="padding-top:12px;padding-bottom:24px;">
      <div class="container">
        <div class="note-article-shell">
          <div class="note-prose">
            {body_html}
          </div>{replay_banner_html}
        </div>
      </div>
    </article>
{referenced_models_html}
    <section class="section" style="padding-top:12px;">
      <div class="container">
        <div class="note-article-shell">
          <nav class="note-pager" aria-label="{pager_aria}">
            {prev_html}
            {next_html}
          </nav>
        </div>
      </div>
    </section>
  </main>

{_render_footer_html(lang=lang)}

  <script src="/assets/common.js"></script>
  <script src="/assets/i18n.js"></script>
  <script src="/assets/model-page.js"></script>
</body>
</html>
"""


def render_notes_index_html(
    notes: list[dict[str, Any]],
    *,
    updated_date: str,
    n_models: int,
    lang: str = "en",
) -> str:
    """Render static notes index page (site/notes/index.html or site/zh/notes/index.html)."""
    is_zh = lang == "zh"
    en_url = f"{SITE_DOMAIN}/notes"
    zh_url = f"{SITE_DOMAIN}/zh/notes"
    canonical_url = zh_url if is_zh else en_url
    title_en = "Research Notes — SPOF-Bench · UAIRI"
    title_zh = "研究笔记 — SPOF-Bench · UAIRI"
    page_title = title_zh if is_zh else title_en
    html_lang = "zh-Hans" if is_zh else "en"
    og_locale = "zh_CN" if is_zh else "en_US"
    og_locale_alt = "en_US" if is_zh else "zh_CN"
    n_notes = len(notes)

    meta_desc = (
        f"UAIRI SPOF-Bench v0.7.0 实证研究笔记（覆盖 {n_models} 款已验证模型）：涵盖全量上下文干扰、快慢思考经济学、诊断—行动鸿沟、代际演进、冷接管与重放校验基准设计。"
        if is_zh
        else f"Empirical research notes from UAIRI SPOF-Bench v0.7.0 ({n_models} verified models): context distraction, fast vs. slow economics, diagnosis-to-action gaps, model upgrades, cold takeover, and replay verification."
    )
    og_desc = (
        f"基于 SPOF-Bench v0.7.0 全部 {n_models} 款离线重放验证模型的 {n_notes} 篇实证深度剖析。"
        if is_zh
        else f"{n_notes} empirical essays dissecting hidden single points of failure across {n_models} verified AI models on SPOF-Bench v0.7.0."
    )
    cover_alt = (
        "SPOF-Bench 研究笔记封面插图"
        if is_zh
        else "SPOF-Bench Research Notes cover illustration"
    )
    home_href = "/zh" if is_zh else "/"
    notes_prefix = "/zh/notes" if is_zh else "/notes"

    item_list_elements = [
        {
            "@type": "ListItem",
            "position": idx,
            "name": note["title_zh"] if is_zh else note["title_en"],
            "url": note["zh_url"] if is_zh else note["canonical_url"],
        }
        for idx, note in enumerate(notes, start=1)
    ]

    org_ld_json = _safe_jsonld_dumps(ORG_JSONLD)
    ld_json = _safe_jsonld_dumps(
        {
            "@context": "https://schema.org",
            "@graph": [
                {
                    "@type": "CollectionPage",
                    "@id": f"{canonical_url}#collection",
                    "name": "SPOF-Bench 研究笔记"
                    if is_zh
                    else "SPOF-Bench Research Notes",
                    "url": canonical_url,
                    "description": meta_desc,
                    "dateModified": updated_date,
                    "inLanguage": html_lang,
                    "isPartOf": {"@id": f"{SITE_DOMAIN}/#website"},
                    "about": {"@id": f"{SITE_DOMAIN}/#dataset"},
                    "mainEntity": {"@id": f"{canonical_url}#list"},
                    "publisher": {
                        "@type": "Organization",
                        "@id": "https://uairi.org/#organization",
                        "name": "Universal Artificial Intelligence Research Institute",
                        "url": "https://uairi.org/",
                    },
                },
                {
                    "@type": "ItemList",
                    "@id": f"{canonical_url}#list",
                    "name": "SPOF-Bench 研究笔记目录"
                    if is_zh
                    else "SPOF-Bench Research Notes Directory",
                    "numberOfItems": n_notes,
                    "itemListElement": item_list_elements,
                },
                {
                    "@type": "BreadcrumbList",
                    "itemListElement": [
                        {
                            "@type": "ListItem",
                            "position": 1,
                            "name": "SPOF-Bench",
                            "item": f"{SITE_DOMAIN}{home_href}",
                        },
                        {
                            "@type": "ListItem",
                            "position": 2,
                            "name": "研究笔记" if is_zh else "Research Notes",
                            "item": canonical_url,
                        },
                    ],
                },
            ],
        }
    )

    cards_html: list[str] = []
    for note in notes:
        slug = str(note["slug"])
        hero_rel = f"/assets/notes/{quote(str(note['hero_image']))}"
        hero_srcset = _note_webp_srcset(str(note["hero_image"]))
        card_alt = note["hero_alt_zh"] if is_zh else note["hero_alt_en"]
        cat_txt = note["category_zh"] if is_zh else note["category_en"]
        min_txt = (
            f"{note['reading_min']} 分钟" if is_zh else f"{note['reading_min']} min"
        )
        card_title = note["title_zh"] if is_zh else note["title_en"]
        card_deck = note["deck_zh"] if is_zh else note["deck_en"]
        cards_html.append(
            f"""          <a class="note-card" href="{notes_prefix}/{_esc(quote(slug))}">
            <div class="note-card-media">
              <picture>
                <source type="image/webp" srcset="{_esc(hero_srcset)}" sizes="(max-width: 680px) 100vw, (max-width: 1024px) 50vw, 380px" />
                <img src="{_esc(hero_rel)}" alt="{_esc(card_alt)}" width="1344" height="756" loading="lazy" />
              </picture>
            </div>
            <div class="note-card-body">
              <div class="note-card-meta">
                <span class="pill pill-accent" data-en="{_esc(note["category_en"])}" data-zh="{_esc(note["category_zh"])}">{_esc(cat_txt)}</span>
                <span class="mono" style="font-size:11.5px;color:var(--text-color-kumo-subtle);">{_esc(note["date"])} · <span data-en="{note["reading_min"]} min" data-zh="{note["reading_min"]} 分钟">{min_txt}</span></span>
              </div>
              <h2 class="note-card-title" data-en="{_esc(note["title_en"])}" data-zh="{_esc(note["title_zh"])}">{_esc(card_title)}</h2>
              <p class="note-card-deck" data-en="{_esc(note["deck_en"])}" data-zh="{_esc(note["deck_zh"])}">{_esc(card_deck)}</p>
            </div>
          </a>"""
        )

    eyebrow_txt = (
        f"{n_notes} 篇研究笔记 · {n_models} 款模型 · {updated_date}"
        if is_zh
        else f"{n_notes} notes · {n_models} models · {updated_date}"
    )
    h1_txt = "研究笔记" if is_zh else "Research Notes"

    return f"""<!DOCTYPE html>
<html lang="{html_lang}" data-mode="dark">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0, viewport-fit=cover" />
  <meta name="theme-color" content="#09090b" />
  <title>{_esc(page_title)}</title>
  <meta name="description" content="{_esc(meta_desc)}" />
  <meta name="author" content="Universal Artificial Intelligence Research Institute (UAIRI)" />
  <meta name="robots" content="index, follow, max-snippet:-1, max-image-preview:large, max-video-preview:-1" />
  <link rel="canonical" href="{_esc(canonical_url)}" />
  <link rel="alternate" hreflang="en" href="{_esc(en_url)}" />
  <link rel="alternate" hreflang="zh-Hans" href="{_esc(zh_url)}" />
  <link rel="alternate" hreflang="x-default" href="{_esc(en_url)}" />
  <link rel="alternate" type="text/markdown" href="{SITE_DOMAIN}/llms.txt" title="LLM summary" />
  <link rel="alternate" type="text/markdown" href="{SITE_DOMAIN}/llms-full.txt" title="Full LLM reference" />
  <link rel="alternate" type="application/json" href="{SITE_DOMAIN}/data/notes/index.json" title="SPOF-Bench Research Notes JSON" />
  <meta property="og:type" content="website" />
  <meta property="og:site_name" content="SPOF-Bench · UAIRI" />
  <meta property="og:locale" content="{og_locale}" />
  <meta property="og:locale:alternate" content="{og_locale_alt}" />
  <meta property="og:title" content="{_esc(page_title)}" />
  <meta property="og:description" content="{_esc(og_desc)}" />
  <meta property="og:url" content="{_esc(canonical_url)}" />
  <meta property="og:image" content="{SITE_DOMAIN}/assets/notes/context-distraction.jpg" />
  <meta property="og:image:width" content="1344" />
  <meta property="og:image:height" content="756" />
  <meta property="og:image:alt" content="{_esc(cover_alt)}" />
  <meta name="twitter:card" content="summary_large_image" />
  <meta name="twitter:title" content="{_esc(page_title)}" />
  <meta name="twitter:description" content="{_esc(og_desc)}" />
  <meta name="twitter:image" content="{SITE_DOMAIN}/assets/notes/context-distraction.jpg" />
  <meta name="twitter:image:alt" content="{_esc(cover_alt)}" />
  <script type="application/ld+json">
{org_ld_json}
  </script>
  <script type="application/ld+json">
{ld_json}
  </script>
  <link rel="icon" type="image/svg+xml" href="/favicon.svg" />
  <link rel="preconnect" href="https://fonts.googleapis.com" />
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
  <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400;500;600&display=swap" rel="stylesheet" />
  <link rel="stylesheet" href="/assets/styles.css" />
</head>
<body data-title-en="{_esc(title_en)}" data-title-zh="{_esc(title_zh)}">
{_render_nav_html(lang=lang)}

  <header class="hero" style="padding:28px 0 14px;">
    <div class="container">
      <div class="eyebrow-row">
        <span class="pill mono">{_esc(eyebrow_txt)}</span>
      </div>
      <h1 data-en="Research Notes" data-zh="研究笔记">{h1_txt}</h1>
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

{_render_footer_html(lang=lang)}

  <script src="/assets/common.js"></script>
  <script src="/assets/i18n.js"></script>
  <script src="/assets/model-page.js"></script>
</body>
</html>
"""


def build_all_notes(
    benchmark_data: dict[str, Any],
    *,
    notes_src_dir: Path = Path("docs/notes"),
    site_dir: Path = Path("site"),
    data_dir: Path | None = None,
    assets_dir: Path | None = None,
) -> dict[str, Any]:
    """Compile docs/notes/en/*.md -> site/notes/*.html and docs/notes/*.md -> site/zh/notes/*.html."""
    resolved_data_dir = data_dir if data_dir is not None else site_dir / "data"
    if assets_dir is not None:
        resolved_assets_dir = assets_dir
    else:
        local_assets_dir = site_dir / "assets" / "notes"
        default_assets_dir = (
            Path(__file__).resolve().parents[1] / "site" / "assets" / "notes"
        )
        resolved_assets_dir = (
            local_assets_dir if local_assets_dir.is_dir() else default_assets_dir
        )
    notes = load_notes(notes_src_dir)
    models = list(benchmark_data.get("v07_models", []))
    models_by_key = {str(m["key"]): m for m in models}
    rank_by_key = {str(m["key"]): idx for idx, m in enumerate(models, start=1)}
    updated_date = str(benchmark_data.get("site", {}).get("updated", "2026-12-17"))

    notes_html_dir = site_dir / "notes"
    zh_notes_html_dir = site_dir / "zh" / "notes"
    notes_json_dir = resolved_data_dir / "notes"
    notes_html_dir.mkdir(parents=True, exist_ok=True)
    zh_notes_html_dir.mkdir(parents=True, exist_ok=True)
    notes_json_dir.mkdir(parents=True, exist_ok=True)

    written_html: list[Path] = []
    written_zh_html: list[Path] = []
    index_entries: list[dict[str, Any]] = []

    for idx, note in enumerate(notes):
        slug = _validate_safe_slug(str(note["slug"]), label="note slug")
        hero_image = _validate_safe_slug(
            str(note["hero_image"]), label="note hero_image"
        )
        hero_path = _resolve_contained_path(
            resolved_assets_dir, hero_image, label="note hero_image"
        )
        if not hero_path.is_file():
            raise FileNotFoundError(
                f"Missing editorial illustration for {slug}: {hero_path}"
            )
        hero_stem = Path(hero_image).stem
        for width in _NOTE_WEBP_WIDTHS:
            webp_path = _resolve_contained_path(
                resolved_assets_dir,
                f"{hero_stem}-{width}w.webp",
                label="note hero_image webp",
            )
            if not webp_path.is_file():
                raise FileNotFoundError(
                    f"Missing responsive WebP variant for {slug}: {webp_path}"
                )
        prev_note = notes[idx - 1] if idx > 0 else None
        next_note = notes[idx + 1] if idx + 1 < len(notes) else None

        en_html = render_note_html(
            note,
            models_by_key=models_by_key,
            rank_by_key=rank_by_key,
            n_models=len(models),
            prev_note=prev_note,
            next_note=next_note,
            lang="en",
        )
        en_out_path = _resolve_contained_path(
            notes_html_dir, f"{slug}.html", label="EN note HTML path"
        )
        en_out_path.write_text(en_html, encoding="utf-8")
        written_html.append(en_out_path)

        zh_html = render_note_html(
            note,
            models_by_key=models_by_key,
            rank_by_key=rank_by_key,
            n_models=len(models),
            prev_note=prev_note,
            next_note=next_note,
            lang="zh",
        )
        zh_out_path = _resolve_contained_path(
            zh_notes_html_dir, f"{slug}.html", label="ZH note HTML path"
        )
        zh_out_path.write_text(zh_html, encoding="utf-8")
        written_zh_html.append(zh_out_path)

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
                "zh_url": note["zh_url"],
                "featured_models": note["featured_models"],
                "featured_replay": note["featured_replay"] or None,
                "source_file": note["source_file"],
                "source_file_en": note["source_file_en"],
            }
        )

    index_html_path = notes_html_dir / "index.html"
    index_html_path.write_text(
        render_notes_index_html(
            notes, updated_date=updated_date, n_models=len(models), lang="en"
        ),
        encoding="utf-8",
    )

    zh_index_html_path = zh_notes_html_dir / "index.html"
    zh_index_html_path.write_text(
        render_notes_index_html(
            notes, updated_date=updated_date, n_models=len(models), lang="zh"
        ),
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
        "zh_html_pages": written_zh_html,
        "index_html": index_html_path,
        "zh_index_html": zh_index_html_path,
        "index_json": index_json_path,
        "notes": index_entries,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Build static EN and ZH research notes under site/notes/ and site/zh/notes/."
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
    parser.add_argument(
        "--assets-dir",
        type=Path,
        default=None,
        help="Optional directory containing note hero images (defaults to <site-dir>/assets/notes with fallback to site/assets/notes).",
    )
    args = parser.parse_args(argv)

    benchmark_data = json.loads(args.leaderboard.read_text(encoding="utf-8"))
    summary = build_all_notes(
        benchmark_data,
        notes_src_dir=args.notes_src,
        site_dir=args.site_dir,
        assets_dir=args.assets_dir,
    )
    print(
        f"Generated {len(summary['html_pages'])} EN + {len(summary['zh_html_pages'])} ZH research notes "
        f"+ indices and {summary['index_json']} under {args.site_dir}"
    )


if __name__ == "__main__":
    main()
