"""Regression tests for docs/notes -> site/notes (EN) & site/zh/notes (ZH) static research notes."""

from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DOCS_NOTES_DIR = REPO_ROOT / "docs" / "notes"
DOCS_NOTES_EN_DIR = DOCS_NOTES_DIR / "en"
SITE_DIR = REPO_ROOT / "site"
SITE_NOTES_DIR = SITE_DIR / "notes"
SITE_ZH_NOTES_DIR = SITE_DIR / "zh" / "notes"
NOTES_INDEX_JSON = SITE_DIR / "data" / "notes" / "index.json"


def _extract_jsonld_blocks(html_text: str) -> list[dict]:
    blocks = re.findall(
        r'<script\s+type="application/ld\+json"\s*>(.*?)</script>',
        html_text,
        flags=re.S | re.I,
    )
    return [json.loads(block) for block in blocks]


def _resolve_site_route(site_dir: Path, ref: str, *, page_dir: Path) -> Path | None:
    clean = ref.split("#", 1)[0].split("?", 1)[0]
    if not clean:
        return None
    if clean.startswith("/"):
        rel = clean.lstrip("/")
        if not rel:
            return site_dir / "index.html"
        candidates = [
            site_dir / rel,
            site_dir / f"{rel}.html",
            site_dir / rel / "index.html",
        ]
    else:
        candidates = [
            (page_dir / clean).resolve(),
            (page_dir / f"{clean}.html").resolve(),
            (page_dir / clean / "index.html").resolve(),
        ]
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def test_notes_sources_have_no_mermaid_and_match_generated_pages() -> None:
    """Every docs/notes/*.md and docs/notes/en/*.md must compile to static EN + ZH HTML with editorial artwork and zero Mermaid."""
    md_files = sorted(DOCS_NOTES_DIR.glob("*.md"))
    en_md_files = sorted(DOCS_NOTES_EN_DIR.glob("*.md"))
    assert len(md_files) >= 6
    assert [p.name for p in en_md_files] == [p.name for p in md_files]
    for md_path in (*md_files, *en_md_files):
        raw = md_path.read_text(encoding="utf-8")
        assert "```mermaid" not in raw.lower(), f"Mermaid block found in {md_path}"

    assert NOTES_INDEX_JSON.is_file()
    index_data = json.loads(NOTES_INDEX_JSON.read_text(encoding="utf-8"))
    notes = index_data["notes"]
    assert len(notes) == len(md_files)
    assert (SITE_NOTES_DIR / "index.html").is_file()
    assert (SITE_ZH_NOTES_DIR / "index.html").is_file()

    # EN notes index uses EN alt text and links to clean /notes/<slug>
    en_idx_html = (SITE_NOTES_DIR / "index.html").read_text(encoding="utf-8")
    assert '<html lang="en"' in en_idx_html
    assert 'rel="canonical" href="https://spof-bench.uairi.org/notes"' in en_idx_html
    assert (
        'rel="alternate" hreflang="zh-Hans" href="https://spof-bench.uairi.org/zh/notes"'
        in en_idx_html
    )
    assert "?lang=zh" not in en_idx_html

    zh_idx_html = (SITE_ZH_NOTES_DIR / "index.html").read_text(encoding="utf-8")
    assert '<html lang="zh-Hans"' in zh_idx_html
    assert 'rel="canonical" href="https://spof-bench.uairi.org/zh/notes"' in zh_idx_html
    assert (
        'rel="alternate" hreflang="en" href="https://spof-bench.uairi.org/notes"'
        in zh_idx_html
    )

    for note in notes:
        slug = note["slug"]
        en_path = SITE_NOTES_DIR / f"{slug}.html"
        zh_path = SITE_ZH_NOTES_DIR / f"{slug}.html"
        assert en_path.is_file(), f"Missing EN note page: {en_path}"
        assert zh_path.is_file(), f"Missing ZH note page: {zh_path}"
        hero_path = SITE_DIR / "assets" / "notes" / note["hero_image"]
        assert hero_path.is_file() and hero_path.stat().st_size > 10_000, (
            f"Missing or empty hero illustration: {hero_path}"
        )

        for page_path, expected_lang, expected_canon in (
            (en_path, "en", f"https://spof-bench.uairi.org/notes/{slug}"),
            (zh_path, "zh-Hans", f"https://spof-bench.uairi.org/zh/notes/{slug}"),
        ):
            html = page_path.read_text(encoding="utf-8")
            assert f'<html lang="{expected_lang}"' in html
            assert f'rel="canonical" href="{expected_canon}"' in html
            assert "?lang=zh" not in html

            # Strict CSP: zero inline executable <script> tags
            inline_scripts = re.findall(
                r"<script(?![^>]*\bsrc=)(?![^>]*application/ld\+json)[^>]*>",
                html,
                flags=re.I,
            )
            assert not inline_scripts, f"Inline script found in {page_path}"
            assert "mermaid" not in html.lower()

            # Zero null bytes or unexpanded inline markdown placeholders
            assert "\x00" not in html, f"Null byte leaked into {page_path}"
            assert "MD0" not in html, f"Unexpanded markdown placeholder in {page_path}"

            # Valid JSON-LD standalone Organization + TechArticle/BreadcrumbList @graph with accurate inLanguage
            blocks = _extract_jsonld_blocks(html)
            assert len(blocks) == 2
            org_block = next(
                (b for b in blocks if b.get("@type") == "Organization"), None
            )
            assert org_block is not None and org_block.get("sameAs")
            graph_block = next((b for b in blocks if "@graph" in b), None)
            assert graph_block is not None
            graph = graph_block.get("@graph", [])
            by_type = {node.get("@type"): node for node in graph}
            assert {"TechArticle", "BreadcrumbList"}.issubset(by_type.keys())
            assert by_type["TechArticle"]["inLanguage"] == expected_lang

            # EN note prose must contain zero CJK characters inside .note-prose
            if expected_lang == "en":
                prose_m = re.search(
                    r'<div class="note-prose">(.*?)</div>\s*(?:<div class="note-replay-banner"|</div>)',
                    html,
                    flags=re.S,
                )
                assert prose_m is not None
                assert not re.search(r"[\u4e00-\u9fff]", prose_m.group(1)), (
                    f"CJK prose leaked into English note {page_path.name}"
                )

            # Verify all local href/src links resolve cleanly under site/
            for attr in ("href", "src"):
                for target in re.findall(rf'{attr}="([^"]+)"', html):
                    if target.startswith(("http://", "https://", "mailto:", "#")):
                        continue
                    resolved = _resolve_site_route(
                        SITE_DIR, target, page_dir=page_path.parent
                    )
                    assert resolved is not None, (
                        f"Broken {attr}={target!r} in {page_path}"
                    )


def test_notes_sitemap_llms_homepage_and_model_crosslinks() -> None:
    """Homepage, nav, model pages, sitemap.xml, and llms.txt must all link cleanly to EN/ZH notes."""
    index_data = json.loads(NOTES_INDEX_JSON.read_text(encoding="utf-8"))
    notes = index_data["notes"]

    # Homepage (EN + ZH) links to notes directory & all 6 notes
    home_html = (SITE_DIR / "index.html").read_text(encoding="utf-8")
    zh_home_html = (SITE_DIR / "zh" / "index.html").read_text(encoding="utf-8")
    assert 'href="/notes"' in home_html
    assert 'href="/zh/notes"' in zh_home_html
    for note in notes:
        assert f'href="/notes/{note["slug"]}"' in home_html
        assert f'href="/zh/notes/{note["slug"]}"' in zh_home_html

    # Core pages include Notes in navbar with clean extensionless URL
    for page in (
        "index.html",
        "replays.html",
        "play.html",
        "methodology.html",
        "submit.html",
        "cited-by.html",
    ):
        page_html = (SITE_DIR / page).read_text(encoding="utf-8")
        assert 'href="/notes"' in page_html, f"Missing /notes nav link in {page}"

    # Featured model pages (EN + ZH) back-link to the research notes analyzing them
    clef2_html = (SITE_DIR / "models" / "clef-2-dm.html").read_text(encoding="utf-8")
    assert 'href="/notes/context-distraction"' in clef2_html
    assert 'href="/notes"' in clef2_html
    zh_clef2_html = (SITE_DIR / "zh" / "models" / "clef-2-dm.html").read_text(
        encoding="utf-8"
    )
    assert 'href="/zh/notes/context-distraction"' in zh_clef2_html
    assert 'href="/zh/notes"' in zh_clef2_html

    # sitemap.xml & llms.txt include clean extensionless EN + ZH note URLs and accurate per-note lastmod
    sitemap_root = ET.fromstring((SITE_DIR / "sitemap.xml").read_text(encoding="utf-8"))
    ns = {"sm": "http://www.sitemaps.org/schemas/sitemap/0.9"}
    lastmod_by_loc: dict[str, str] = {}
    for url_el in sitemap_root.findall("sm:url", ns):
        loc_el = url_el.find("sm:loc", ns)
        lm_el = url_el.find("sm:lastmod", ns)
        if loc_el is not None and loc_el.text and lm_el is not None and lm_el.text:
            lastmod_by_loc[loc_el.text.strip()] = lm_el.text.strip()

    assert "https://spof-bench.uairi.org/notes" in lastmod_by_loc
    assert "https://spof-bench.uairi.org/zh/notes" in lastmod_by_loc
    assert "https://spof-bench.uairi.org/data/notes/index.json" not in lastmod_by_loc

    llms_txt = (SITE_DIR / "llms.txt").read_text(encoding="utf-8")
    assert "https://spof-bench.uairi.org/notes" in llms_txt
    assert "https://spof-bench.uairi.org/zh/notes" in llms_txt
    for note in notes:
        en_url = f"https://spof-bench.uairi.org/notes/{note['slug']}"
        zh_url = f"https://spof-bench.uairi.org/zh/notes/{note['slug']}"
        assert en_url in lastmod_by_loc, f"Missing {en_url} in sitemap.xml"
        assert zh_url in lastmod_by_loc, f"Missing {zh_url} in sitemap.xml"
        assert lastmod_by_loc[en_url] == note["date"]
        assert lastmod_by_loc[zh_url] == note["date"]
        assert en_url in llms_txt, f"Missing {en_url} in llms.txt"
        assert zh_url in llms_txt, f"Missing {zh_url} in llms.txt"


def test_pyproject_excludes_site_and_docs_from_pypi_distributions() -> None:
    """Confirm site/notes and docs/notes never bloat PyPI wheel or sdist distributions."""
    pyproject = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert '"site/' not in pyproject
    assert '"docs/' not in pyproject
    assert 'packages = ["src/spof_bench", "src/forkbench"]' in pyproject
