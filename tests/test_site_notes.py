"""Regression tests for docs/notes -> site/notes static research notes, links, SEO, and packaging isolation."""

from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DOCS_NOTES_DIR = REPO_ROOT / "docs" / "notes"
SITE_DIR = REPO_ROOT / "site"
SITE_NOTES_DIR = SITE_DIR / "notes"
NOTES_INDEX_JSON = SITE_DIR / "data" / "notes" / "index.json"


def _extract_jsonld_blocks(html_text: str) -> list[dict]:
    blocks = re.findall(
        r'<script\s+type="application/ld\+json"\s*>(.*?)</script>',
        html_text,
        flags=re.S | re.I,
    )
    return [json.loads(block) for block in blocks]


def test_notes_sources_have_no_mermaid_and_match_generated_pages() -> None:
    """Every docs/notes/*.md must compile to site/notes/<slug>.html with editorial artwork and zero Mermaid blocks."""
    md_files = sorted(DOCS_NOTES_DIR.glob("*.md"))
    assert len(md_files) >= 6
    for md_path in md_files:
        raw = md_path.read_text(encoding="utf-8")
        assert "```mermaid" not in raw.lower(), f"Mermaid block found in {md_path.name}"

    assert NOTES_INDEX_JSON.is_file()
    index_data = json.loads(NOTES_INDEX_JSON.read_text(encoding="utf-8"))
    notes = index_data["notes"]
    assert len(notes) == len(md_files)
    assert (SITE_NOTES_DIR / "index.html").is_file()

    for note in notes:
        slug = note["slug"]
        page_path = SITE_NOTES_DIR / f"{slug}.html"
        assert page_path.is_file(), f"Missing rendered note page: {page_path}"
        hero_path = SITE_DIR / "assets" / "notes" / note["hero_image"]
        assert hero_path.is_file() and hero_path.stat().st_size > 10_000, (
            f"Missing or empty hero illustration: {hero_path}"
        )

        html = page_path.read_text(encoding="utf-8")
        # Strict CSP: zero inline executable <script> tags
        inline_scripts = re.findall(
            r"<script(?![^>]*\bsrc=)(?![^>]*application/ld\+json)[^>]*>",
            html,
            flags=re.I,
        )
        assert not inline_scripts, f"Inline script found in {page_path.name}"
        assert "mermaid" not in html.lower()

        # Valid JSON-LD TechArticle + BreadcrumbList
        blocks = _extract_jsonld_blocks(html)
        assert len(blocks) == 1
        graph = blocks[0].get("@graph", [])
        types = {node.get("@type") for node in graph}
        assert {"TechArticle", "BreadcrumbList"}.issubset(types)

        # Verify all relative href/src links resolve on disk
        for attr in ("href", "src"):
            for target in re.findall(rf'{attr}="([^"]+)"', html):
                if target.startswith(("http://", "https://", "mailto:", "#")):
                    continue
                clean_target = target.split("#", 1)[0].split("?", 1)[0]
                if not clean_target:
                    continue
                resolved = (page_path.parent / clean_target).resolve()
                assert resolved.is_file(), (
                    f"Broken relative {attr}={target!r} in {page_path.name} -> {resolved}"
                )


def test_notes_sitemap_llms_homepage_and_model_crosslinks() -> None:
    """Homepage, nav, model pages, sitemap.xml, and llms.txt must all link cleanly to site/notes/."""
    index_data = json.loads(NOTES_INDEX_JSON.read_text(encoding="utf-8"))
    notes = index_data["notes"]

    # Homepage links to notes directory & all 6 notes
    home_html = (SITE_DIR / "index.html").read_text(encoding="utf-8")
    assert 'href="notes/index.html"' in home_html
    for note in notes:
        assert f'href="notes/{note["slug"]}.html"' in home_html

    # Core pages include Notes in navbar
    for page in (
        "index.html",
        "replays.html",
        "play.html",
        "methodology.html",
        "submit.html",
        "cited-by.html",
    ):
        page_html = (SITE_DIR / page).read_text(encoding="utf-8")
        assert 'href="notes/index.html"' in page_html, (
            f"Missing notes nav link in {page}"
        )

    # Featured model pages back-link to the research notes analyzing them
    clef2_html = (SITE_DIR / "models" / "clef-2-dm.html").read_text(encoding="utf-8")
    assert 'href="../notes/context-distraction.html"' in clef2_html
    assert 'href="../notes/index.html"' in clef2_html

    # sitemap.xml & llms.txt include notes directory and every note URL
    sitemap_root = ET.fromstring((SITE_DIR / "sitemap.xml").read_text(encoding="utf-8"))
    ns = {"sm": "http://www.sitemaps.org/schemas/sitemap/0.9"}
    locs = {
        el.text.strip() for el in sitemap_root.findall("sm:url/sm:loc", ns) if el.text
    }
    assert "https://spof-bench.uairi.org/notes/" in locs
    assert "https://spof-bench.uairi.org/data/notes/index.json" in locs

    llms_txt = (SITE_DIR / "llms.txt").read_text(encoding="utf-8")
    assert "https://spof-bench.uairi.org/notes/" in llms_txt
    for note in notes:
        url = f"https://spof-bench.uairi.org/notes/{note['slug']}.html"
        assert url in locs, f"Missing {url} in sitemap.xml"
        assert url in llms_txt, f"Missing {url} in llms.txt"


def test_pyproject_excludes_site_and_docs_from_pypi_distributions() -> None:
    """Confirm site/notes and docs/notes never bloat PyPI wheel or sdist distributions."""
    pyproject = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert '"site/' not in pyproject
    assert '"docs/' not in pyproject
    assert 'packages = ["src/spof_bench", "src/forkbench"]' in pyproject
