"""Regression tests for docs/notes -> site/notes (EN) & site/zh/notes (ZH) static research notes."""

from __future__ import annotations

import importlib.util
import json
import re
import tomllib
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
DOCS_NOTES_DIR = REPO_ROOT / "docs" / "notes"
DOCS_NOTES_EN_DIR = DOCS_NOTES_DIR / "en"
SITE_DIR = REPO_ROOT / "site"
SITE_NOTES_DIR = SITE_DIR / "notes"
SITE_ZH_NOTES_DIR = SITE_DIR / "zh" / "notes"
NOTES_INDEX_JSON = SITE_DIR / "data" / "notes" / "index.json"
BUILD_NOTES_SCRIPT = REPO_ROOT / "scripts" / "build_notes.py"


def _load_notes_builder():
    spec = importlib.util.spec_from_file_location(
        "build_notes_test", BUILD_NOTES_SCRIPT
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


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

            # Verify all local href/src/srcset links resolve cleanly under site/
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
            for srcset_val in re.findall(r'srcset="([^"]+)"', html):
                for candidate in srcset_val.split(","):
                    target = candidate.strip().split()[0]
                    resolved = _resolve_site_route(
                        SITE_DIR, target, page_dir=page_path.parent
                    )
                    assert resolved is not None, (
                        f"Broken srcset={target!r} in {page_path}"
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


def test_note_images_have_responsive_webp_picture_and_jpg_og() -> None:
    """All 6 note covers must ship 18 responsive WebP assets (<1024 KB) and <picture> sources while keeping .jpg OG tags."""
    index_data = json.loads(NOTES_INDEX_JSON.read_text(encoding="utf-8"))
    notes = index_data["notes"]
    assert len(notes) == 6
    notes_assets_dir = SITE_DIR / "assets" / "notes"
    widths = (192, 672, 1344)

    webp_count = 0
    for note in notes:
        slug = note["slug"]
        hero_image = note["hero_image"]
        assert hero_image.endswith(".jpg")
        stem = Path(hero_image).stem

        # Original .jpg untouched + 3 valid WebP variants well under 1024 KB guard
        jpg_path = notes_assets_dir / hero_image
        assert jpg_path.is_file() and jpg_path.stat().st_size > 10_000
        for width in widths:
            webp_path = notes_assets_dir / f"{stem}-{width}w.webp"
            assert webp_path.is_file(), f"Missing responsive WebP asset: {webp_path}"
            raw = webp_path.read_bytes()
            assert raw[:4] == b"RIFF" and raw[8:12] == b"WEBP", (
                f"Invalid WebP header in {webp_path}"
            )
            assert 500 < len(raw) < 1024 * 1024, (
                f"Unexpected WebP file size for {webp_path}: {len(raw)} bytes"
            )
            webp_count += 1

        expected_srcset = ", ".join(
            f"/assets/notes/{stem}-{w}w.webp {w}w" for w in widths
        )
        expected_hero_source = (
            f'<source type="image/webp" srcset="{expected_srcset}" '
            'sizes="(max-width: 900px) 100vw, 820px" />'
        )
        expected_card_source = (
            f'<source type="image/webp" srcset="{expected_srcset}" '
            'sizes="(max-width: 680px) 100vw, (max-width: 1024px) 50vw, 380px" />'
        )

        # Note detail pages (EN + ZH): <picture> WebP hero + .jpg fallback & .jpg OG/Twitter/JSON-LD
        for page_path in (
            SITE_NOTES_DIR / f"{slug}.html",
            SITE_ZH_NOTES_DIR / f"{slug}.html",
        ):
            html_doc = page_path.read_text(encoding="utf-8")
            assert "<picture>" in html_doc
            assert expected_hero_source in html_doc, (
                f"Missing responsive WebP hero <source> in {page_path}"
            )
            assert f'<img src="/assets/notes/{hero_image}"' in html_doc
            assert (
                f'property="og:image" content="https://spof-bench.uairi.org/assets/notes/{hero_image}"'
                in html_doc
            )
            assert (
                f'name="twitter:image" content="https://spof-bench.uairi.org/assets/notes/{hero_image}"'
                in html_doc
            )

        # Notes index pages (EN + ZH): <picture> WebP cards + .jpg fallback & .jpg OG
        for idx_path in (
            SITE_NOTES_DIR / "index.html",
            SITE_ZH_NOTES_DIR / "index.html",
        ):
            idx_html = idx_path.read_text(encoding="utf-8")
            assert expected_card_source in idx_html, (
                f"Missing responsive WebP card <source> for {slug} in {idx_path}"
            )
            assert f'<img src="/assets/notes/{hero_image}"' in idx_html
            assert (
                'property="og:image" content="https://spof-bench.uairi.org/assets/notes/context-distraction.jpg"'
                in idx_html
            )
            assert (
                'name="twitter:image" content="https://spof-bench.uairi.org/assets/notes/context-distraction.jpg"'
                in idx_html
            )

    assert webp_count == 18

    # Homepage (EN + ZH): 3 featured note cards use <picture> WebP + preserve data-i18n-alt & .jpg fallback
    home_featured = (
        ("context-distraction", "aria.noteThumb1"),
        ("fast-vs-slow-economics", "aria.noteThumb2"),
        ("diagnosis-action-gap", "aria.noteThumb3"),
    )
    for home_path in (SITE_DIR / "index.html", SITE_DIR / "zh" / "index.html"):
        home_html = home_path.read_text(encoding="utf-8")
        for stem, alt_key in home_featured:
            expected_srcset = ", ".join(
                f"/assets/notes/{stem}-{w}w.webp {w}w" for w in widths
            )
            expected_source = (
                f'<source type="image/webp" srcset="{expected_srcset}" '
                'sizes="(max-width: 680px) 100vw, (max-width: 1024px) 50vw, 380px" />'
            )
            assert expected_source in home_html, (
                f"Missing homepage WebP <source> for {stem} in {home_path}"
            )
            assert f'src="/assets/notes/{stem}.jpg"' in home_html
            assert f'data-i18n-alt="{alt_key}"' in home_html


def test_pyproject_excludes_site_and_docs_from_pypi_distributions() -> None:
    """Confirm site/notes and docs/notes never bloat PyPI wheel or sdist distributions."""
    pyproject = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert '"site/' not in pyproject
    assert '"docs/' not in pyproject
    parsed = tomllib.loads(pyproject)
    packages = parsed["tool"]["hatch"]["build"]["targets"]["wheel"]["packages"]
    assert "src/spof_bench" in packages
    assert all("site" not in pkg and "docs" not in pkg for pkg in packages)


def test_notes_temp_dir_rebuild_parity_and_no_trailing_whitespace(
    tmp_path: Path,
) -> None:
    """Rebuilding notes into a clean temp dir (both with --assets-dir and fallback) matches committed site/ byte-for-byte with zero trailing whitespace."""
    mod = _load_notes_builder()
    bench = json.loads(
        (REPO_ROOT / "results" / "leaderboard_v0.7.json").read_text(encoding="utf-8")
    )

    for idx, assets_arg in enumerate((SITE_DIR / "assets" / "notes", None)):
        tmp_site = tmp_path / f"site_{idx}"
        summary = mod.build_all_notes(
            bench,
            notes_src_dir=DOCS_NOTES_DIR,
            site_dir=tmp_site,
            assets_dir=assets_arg,
        )
        assert len(summary["html_pages"]) >= 6
        assert len(summary["zh_html_pages"]) == len(summary["html_pages"])
        assert (tmp_site / "data" / "notes" / "index.json").read_text(
            encoding="utf-8"
        ) == NOTES_INDEX_JSON.read_text(encoding="utf-8")
        assert (tmp_site / "notes" / "index.html").read_text(encoding="utf-8") == (
            SITE_NOTES_DIR / "index.html"
        ).read_text(encoding="utf-8")
        assert (tmp_site / "zh" / "notes" / "index.html").read_text(
            encoding="utf-8"
        ) == (SITE_ZH_NOTES_DIR / "index.html").read_text(encoding="utf-8")
        for note in summary["notes"]:
            slug = note["slug"]
            for rel in (f"notes/{slug}.html", f"zh/notes/{slug}.html"):
                rebuilt = (tmp_site / rel).read_text(encoding="utf-8")
                committed = (SITE_DIR / rel).read_text(encoding="utf-8")
                assert rebuilt == committed, f"Notes rebuild drifted on {rel}"
                for lineno, line in enumerate(rebuilt.splitlines(), 1):
                    assert line == line.rstrip(" \t"), (
                        f"Trailing whitespace in {rel}:{lineno}"
                    )


def test_notes_rejects_path_traversal_and_escapes_jsonld(tmp_path: Path) -> None:
    """L1 #1 & #2: reject traversal slugs/hero images and escape </script> in note JSON-LD."""
    mod = _load_notes_builder()
    bench = json.loads(
        (REPO_ROOT / "results" / "leaderboard_v0.7.json").read_text(encoding="utf-8")
    )

    # 1. Path traversal in slug / hero_image rejected
    for bad_slug, bad_hero in (
        ("../escape", "context-distraction.jpg"),
        ("valid-slug", "../../etc/passwd"),
        ("bad/slug", "context-distraction.jpg"),
    ):
        notes_dir = tmp_path / f"bad_{abs(hash((bad_slug, bad_hero)))}"
        en_dir = notes_dir / "en"
        en_dir.mkdir(parents=True)
        frontmatter = (
            "---\n"
            f"slug: {bad_slug}\n"
            "order: 1\n"
            "date: 2026-12-19\n"
            "reading_min: 3\n"
            "category_en: Test\n"
            "category_zh: 测试\n"
            "title_en: Test\n"
            "title_zh: 测试\n"
            "deck_en: Deck\n"
            "deck_zh: 导语\n"
            f"hero_image: {bad_hero}\n"
            "hero_alt_en: Alt\n"
            "hero_alt_zh: 说明\n"
            "---\n\nBody.\n"
        )
        (notes_dir / "01-test.md").write_text(frontmatter, encoding="utf-8")
        (en_dir / "01-test.md").write_text(frontmatter, encoding="utf-8")
        with pytest.raises(ValueError):
            mod.load_notes(notes_dir)

    # 2. JSON-LD script breakout prevention in render_note_html & render_notes_index_html
    payload_str = "</script><script>alert(1)</script> & <b>test</b>"
    fake_note = {
        "slug": "xss-note",
        "order": 1,
        "date": "2026-12-19",
        "reading_min": 4,
        "category_en": "Security",
        "category_zh": "安全",
        "title_en": payload_str,
        "title_zh": payload_str,
        "deck_en": payload_str,
        "deck_zh": payload_str,
        "hero_image": "context-distraction.jpg",
        "hero_image_url": "https://spof-bench.uairi.org/assets/notes/context-distraction.jpg",
        "hero_alt_en": "Alt",
        "hero_alt_zh": "说明",
        "hero_caption_en": "",
        "hero_caption_zh": "",
        "canonical_url": "https://spof-bench.uairi.org/notes/xss-note",
        "zh_url": "https://spof-bench.uairi.org/zh/notes/xss-note",
        "featured_models": [],
        "featured_replay": "",
        "body_html": "<p>Safe body.</p>",
        "body_en_html": "<p>Safe body.</p>",
        "body_zh_html": "<p>安全正文。</p>",
        "headings": [],
        "headings_en": [],
        "headings_zh": [],
    }
    models = list(bench["v07_models"])
    models_by_key = {m["key"]: m for m in models}
    rank_by_key = {m["key"]: i for i, m in enumerate(models, start=1)}
    for lang in ("en", "zh"):
        note_html = mod.render_note_html(
            fake_note,
            models_by_key=models_by_key,
            rank_by_key=rank_by_key,
            n_models=len(models),
            prev_note=None,
            next_note=None,
            lang=lang,
        )
        idx_html = mod.render_notes_index_html(
            [fake_note],
            updated_date="2026-12-19",
            n_models=len(models),
            lang=lang,
        )
        for html_doc in (note_html, idx_html):
            assert "<script>alert(1)</script>" not in html_doc
            blocks = _extract_jsonld_blocks(html_doc)
            assert len(blocks) == 2
            raw_ld = re.findall(
                r'<script\s+type="application/ld\+json"\s*>(.*?)</script>',
                html_doc,
                flags=re.S | re.I,
            )
            assert any(r"\u003c/script\u003e" in b for b in raw_ld)
            assert any(r"\u0026" in b for b in raw_ld)


def test_load_notes_never_leaks_absolute_paths_outside_repo(tmp_path: Path) -> None:
    """L8 #3-builders: load_notes must never serialize absolute local paths into source_file fields."""
    mod = _load_notes_builder()
    ext_notes = tmp_path / "external_notes"
    ext_en = ext_notes / "en"
    ext_en.mkdir(parents=True)
    frontmatter = (
        "---\n"
        "slug: path-safety-note\n"
        "order: 1\n"
        "date: 2026-12-19\n"
        "reading_min: 3\n"
        "category_en: Test\n"
        "category_zh: 测试\n"
        "title_en: Path Safety\n"
        "title_zh: 路径安全\n"
        "deck_en: Deck\n"
        "deck_zh: 导语\n"
        "hero_image: context-distraction.jpg\n"
        "hero_alt_en: Alt\n"
        "hero_alt_zh: 说明\n"
        "---\n\nBody.\n"
    )
    (ext_notes / "01-path-safety.md").write_text(frontmatter, encoding="utf-8")
    (ext_en / "01-path-safety.md").write_text(frontmatter, encoding="utf-8")

    records = mod.load_notes(ext_notes)
    assert len(records) == 1
    rec = records[0]
    for field in ("source_file", "source_file_en"):
        val = rec[field]
        assert isinstance(val, str) and val
        assert not Path(val).is_absolute(), f"{field} leaked absolute path: {val}"
        assert tmp_path.as_posix() not in val, f"{field} leaked tmp_path: {val}"
    assert rec["source_file"] == "01-path-safety.md"
    assert rec["source_file_en"] == "en/01-path-safety.md"


def test_notes_and_llms_full_match_verified_leaderboard_numbers() -> None:
    """L8 #2: guard against corrected numerical, rank, and p-value regressions in notes and llms-full.txt."""
    for p in (
        DOCS_NOTES_DIR / "02-fast-vs-slow-economics.md",
        DOCS_NOTES_EN_DIR / "02-fast-vs-slow-economics.md",
    ):
        txt = p.read_text(encoding="utf-8")
        assert "`q_BH = 0.0029`" in txt
        assert "`q_BH = 0.0031`" not in txt
        assert "Drex Max V2" in txt and "`18.9%`" in txt
        assert "`25.8%`" not in txt

    for p in (
        DOCS_NOTES_DIR / "03-diagnosis-action-gap.md",
        DOCS_NOTES_EN_DIR / "03-diagnosis-action-gap.md",
    ):
        txt = p.read_text(encoding="utf-8")
        gem1_line = next(
            ln for ln in txt.splitlines() if "Gemini Decision 1" in ln and "|" in ln
        )
        assert "`#18`" in gem1_line
        assert "`#17`" not in gem1_line

    for p in (
        DOCS_NOTES_DIR / "04-generational-evolution.md",
        DOCS_NOTES_EN_DIR / "04-generational-evolution.md",
    ):
        txt = p.read_text(encoding="utf-8")
        assert "`< 0.0001` / `0.00005`" in txt
        assert "`0.000012` / `0.0013`" in txt
        assert "0.00008" not in txt
        assert "0.000024" not in txt

    n5_zh = (DOCS_NOTES_DIR / "05-cold-takeover-silent-migration.md").read_text(
        encoding="utf-8"
    )
    assert "排第十一" in n5_zh
    assert "排第十，" not in n5_zh

    llms_full = (SITE_DIR / "llms-full.txt").read_text(encoding="utf-8")
    assert "q_BH = 0.0029" in llms_full
    assert "q_BH = 0.0031" not in llms_full
    assert "<0.0001 / 0.00005" in llms_full
    assert "0.000012 / 0.0013" in llms_full
    assert "p_Holm (m=2) = 0.0019" in llms_full
    assert "DeepSeek-V4.1-Flash-1214, `p_raw < 0.0001`" in llms_full
    assert "GPT-6.3-Astra, `p_raw < 0.0001`" in llms_full
    assert "| 9 | Jev-1.14.0 |" in llms_full and "| -$41.1k |" in llms_full
    assert "deprecated shim" not in (SITE_DIR / "llms.txt").read_text(encoding="utf-8")
    assert "spof-bench-report" in (SITE_DIR / "llms.txt").read_text(encoding="utf-8")
    assert "--resume" in (SITE_DIR / "llms.txt").read_text(encoding="utf-8")
