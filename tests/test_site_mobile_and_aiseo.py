"""Regression tests for mobile responsiveness polish and AISEO / GEO discoverability."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SITE_DIR = REPO_ROOT / "site"
HTML_PAGES = (
    "index.html",
    "replays.html",
    "play.html",
    "methodology.html",
    "submit.html",
)
ALL_HTML_PAGES = (*HTML_PAGES, "404.html")


def _extract_jsonld_blocks(html_text: str) -> list[dict]:
    blocks = re.findall(
        r'<script\s+type="application/ld\+json"\s*>(.*?)</script>',
        html_text,
        flags=re.S | re.I,
    )
    return [json.loads(block) for block in blocks]


def test_all_pages_have_valid_jsonld_and_aiseo_head_discovery() -> None:
    """Every page must ship valid JSON-LD, mobile viewport-fit/theme-color, and LLM/JSON discovery links."""
    for name in ALL_HTML_PAGES:
        html = (SITE_DIR / name).read_text(encoding="utf-8")
        assert "viewport-fit=cover" in html, f"{name} missing viewport-fit=cover"
        assert 'name="theme-color"' in html, f"{name} missing theme-color meta"

    page_404 = (SITE_DIR / "404.html").read_text(encoding="utf-8")
    assert 'content="noindex, follow"' in page_404

    for name in HTML_PAGES:
        html = (SITE_DIR / name).read_text(encoding="utf-8")
        assert "max-video-preview:-1" in html, f"{name} missing max-video-preview:-1"
        assert (
            'rel="alternate" type="text/markdown" href="https://spof-bench.uairi.org/llms.txt"'
            in html
        )
        assert (
            'rel="alternate" type="text/markdown" href="https://spof-bench.uairi.org/llms-full.txt"'
            in html
        )
        assert 'rel="alternate" type="application/json"' in html
        assert 'property="og:image:alt"' in html
        assert 'name="twitter:image:alt"' in html

        blocks = _extract_jsonld_blocks(html)
        assert len(blocks) >= 1, f"{name} must contain at least one JSON-LD block"
        nodes: list[dict] = []
        for block in blocks:
            if isinstance(block.get("@graph"), list):
                nodes.extend(n for n in block["@graph"] if isinstance(n, dict))
            elif isinstance(block, dict):
                nodes.append(block)
        types = {node.get("@type") for node in nodes}
        if name == "index.html":
            assert {
                "Organization",
                "WebSite",
                "Dataset",
                "SoftwareSourceCode",
                "ScholarlyArticle",
                "FAQPage",
            }.issubset(types)
            faq = next(node for node in nodes if node.get("@type") == "FAQPage")
            assert len(faq.get("mainEntity", [])) >= 6
            assert 'name="citation_doi" content="10.5281/zenodo.25221039"' in html
            assert 'name="citation_title"' in html
        else:
            assert "BreadcrumbList" in types, f"{name} missing BreadcrumbList JSON-LD"


def test_robots_headers_sitemap_and_llms_txt_aiseo_contracts() -> None:
    """robots.txt, _headers, sitemap.xml, and llms.txt must expose full AI crawler & data discovery."""
    robots = (SITE_DIR / "robots.txt").read_text(encoding="utf-8")
    for bot in (
        "GPTBot",
        "OAI-SearchBot",
        "ChatGPT-User",
        "ClaudeBot",
        "Claude-SearchBot",
        "Claude-User",
        "PerplexityBot",
        "Perplexity-User",
        "Google-Extended",
        "GoogleOther",
        "DeepSeekBot",
        "DuckAssistBot",
    ):
        assert f"User-agent: {bot}" in robots, f"Missing crawler rule for {bot}"
    assert "Sitemap: https://spof-bench.uairi.org/sitemap.xml" in robots

    headers = (SITE_DIR / "_headers").read_text(encoding="utf-8")
    assert 'Link: </llms.txt>; rel="describedby"; type="text/markdown"' in headers
    assert (
        '</data/benchmark_data.json>; rel="alternate"; type="application/json"'
        in headers
    )
    assert "X-Robots-Tag: all" in headers

    sitemap_root = ET.fromstring((SITE_DIR / "sitemap.xml").read_text(encoding="utf-8"))
    ns = {
        "sm": "http://www.sitemaps.org/schemas/sitemap/0.9",
        "xhtml": "http://www.w3.org/1999/xhtml",
    }
    url_nodes = sitemap_root.findall("sm:url", ns)
    locs = {
        el.text.strip() for el in sitemap_root.findall("sm:url/sm:loc", ns) if el.text
    }
    for expected in (
        "https://spof-bench.uairi.org/",
        "https://spof-bench.uairi.org/zh",
        "https://spof-bench.uairi.org/models",
        "https://spof-bench.uairi.org/zh/models",
        "https://spof-bench.uairi.org/notes",
        "https://spof-bench.uairi.org/zh/notes",
        "https://spof-bench.uairi.org/replays",
        "https://spof-bench.uairi.org/play",
        "https://spof-bench.uairi.org/methodology",
        "https://spof-bench.uairi.org/submit",
        "https://spof-bench.uairi.org/cited-by",
    ):
        assert expected in locs, f"Missing {expected} from sitemap.xml"

    # Clean extensionless HTML URLs ONLY (no .html, no .txt/.json, no ?lang=zh)
    for loc in locs:
        assert not loc.endswith(".html"), f"Non-clean .html URL in sitemap: {loc}"
        assert not loc.endswith((".txt", ".json")), (
            f"Non-HTML asset URL should not be in sitemap: {loc}"
        )
        assert "?lang=zh" not in loc, f"Broken ?lang=zh in sitemap loc: {loc}"

    for node in url_nodes:
        loc_el = node.find("sm:loc", ns)
        assert loc_el is not None and loc_el.text
        loc = loc_el.text.strip()
        links = {
            lk.attrib.get("hreflang"): lk.attrib.get("href")
            for lk in node.findall("xhtml:link", ns)
        }
        for href in links.values():
            assert href is not None and "?lang=zh" not in href
        if loc in {
            "https://spof-bench.uairi.org/replays",
            "https://spof-bench.uairi.org/play",
            "https://spof-bench.uairi.org/methodology",
            "https://spof-bench.uairi.org/submit",
            "https://spof-bench.uairi.org/cited-by",
        }:
            assert not links, f"Utility page {loc} should not emit bilingual xhtml:link"
        else:
            assert set(links.keys()) == {"en", "zh-Hans", "x-default"}, (
                f"Bilingual URL {loc} missing reciprocal hreflang links: {links}"
            )
            assert links["en"] in locs and links["zh-Hans"] in locs

    llms_txt = (SITE_DIR / "llms.txt").read_text(encoding="utf-8")
    assert "2D and 3D capability views" not in llms_txt
    assert "interactive 2D capability scatter plot" in llms_txt
    assert "| Run Cost ($) |" in llms_txt
    assert ".html)" not in llms_txt

    llms_full = (SITE_DIR / "llms-full.txt").read_text(encoding="utf-8")
    assert "Entity & Nomenclature Disambiguation" in llms_full
    assert "| Run Cost ($) |" in llms_full
    assert "12-Model Full-Context Ablation" in llms_full
    assert "Game #038" in llms_full and "$582" in llms_full
    assert "Frequently Asked Questions" in llms_full

    # Static Chinese homepage & IndexNow verification key
    zh_home = (SITE_DIR / "zh" / "index.html").read_text(encoding="utf-8")
    assert '<html lang="zh-Hans"' in zh_home
    assert 'rel="canonical" href="https://spof-bench.uairi.org/zh"' in zh_home
    assert 'hreflang="en" href="https://spof-bench.uairi.org/"' in zh_home
    assert 'hreflang="zh-Hans" href="https://spof-bench.uairi.org/zh"' in zh_home
    assert _extract_jsonld_blocks(zh_home), "site/zh/index.html missing valid JSON-LD"

    indexnow_keys = [
        p for p in SITE_DIR.glob("*.txt") if re.fullmatch(r"[0-9a-f]{32}\.txt", p.name)
    ]
    assert len(indexnow_keys) == 1
    assert indexnow_keys[0].read_text(encoding="utf-8").strip() == indexnow_keys[0].stem


def test_mobile_styles_and_active_nav_centering_runtime(tmp_path: Path) -> None:
    """Verify mobile CSS ergonomics and common.js centerActiveNavLink behavior."""
    css = (SITE_DIR / "assets" / "styles.css").read_text(encoding="utf-8")
    assert "env(safe-area-inset-bottom)" in css
    assert ".table-scroll-cue" in css
    assert ".dna-row .dna-box" in css
    assert "#protocol-tabs," in css
    assert "grid-template-columns: repeat(2, minmax(0, 1fr));" in css

    if shutil.which("node") is None:
        pytest.skip("Node.js runtime not available")

    common_src = (SITE_DIR / "assets" / "common.js").read_text(encoding="utf-8")
    driver = tmp_path / "test_nav_center.mjs"
    driver.write_text(
        f"""
import vm from "node:vm";

const activeLink = {{ offsetLeft: 320, offsetWidth: 110 }};
const navLinks = {{
  scrollWidth: 520,
  clientWidth: 358,
  scrollLeft: 0,
  querySelector: (sel) => (sel.includes("active") ? activeLink : null),
}};
const ctx = {{
  console,
  Math,
  Number,
  String,
  Boolean,
  Array,
  Object,
  Set,
  Map,
  window: {{ addEventListener() {{}}, innerHeight: 844 }},
  document: {{
    documentElement: {{ style: {{ setProperty() {{}}, removeProperty() {{}} }} }},
    querySelector: (sel) => (sel === ".nav-links" ? navLinks : null),
    querySelectorAll: () => [],
    addEventListener() {{}},
  }},
}};
ctx.globalThis = ctx;
vm.createContext(ctx);
vm.runInContext({json.dumps(common_src)}, ctx);

ctx.window.SPOF.centerActiveNavLink();
console.log(JSON.stringify({{ scrollLeft: navLinks.scrollLeft }}));
""",
        encoding="utf-8",
    )
    proc = subprocess.run(
        ["node", str(driver)], capture_output=True, text=True, check=True
    )
    res = json.loads(proc.stdout)
    # 320 - (358 - 110) / 2 = 320 - 124 = 196, clamped to max scroll (520 - 358 = 162)
    assert res["scrollLeft"] == 162
