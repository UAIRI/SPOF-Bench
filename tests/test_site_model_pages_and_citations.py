"""Regression tests for generated per-model pages, charts, JSON exports, sitemap, and standalone Cited By page."""

from __future__ import annotations

import importlib.util
import json
import re
import struct
import xml.etree.ElementTree as ET
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

from spof_bench.privacy import scan_json_file

REPO_ROOT = Path(__file__).resolve().parents[1]
SITE_DIR = REPO_ROOT / "site"
MODELS_HTML_DIR = SITE_DIR / "models"
ZH_MODELS_HTML_DIR = SITE_DIR / "zh" / "models"
MODELS_JSON_DIR = SITE_DIR / "data" / "models"
CHARTS_DIR = SITE_DIR / "assets" / "charts"
OG_DIR = SITE_DIR / "assets" / "og"
BENCHMARK_JSON = SITE_DIR / "data" / "benchmark_data.json"
REGISTRY_JSON = REPO_ROOT / "results" / "model_registry.json"
CITATIONS_JSON = SITE_DIR / "data" / "citations.json"
CITED_BY_HTML = SITE_DIR / "cited-by.html"
SITEMAP_XML = SITE_DIR / "sitemap.xml"
LLMS_TXT = SITE_DIR / "llms.txt"
BUILD_MODEL_PAGES_SCRIPT = REPO_ROOT / "scripts" / "build_model_pages.py"


def _read_png_dimensions(path: Path) -> tuple[int, int]:
    """Read (width, height) from a PNG IHDR header using only the standard library."""
    header = path.read_bytes()[:24]
    assert len(header) == 24 and header[:8] == b"\x89PNG\r\n\x1a\n", (
        f"{path.name} is not a valid PNG file"
    )
    assert header[12:16] == b"IHDR", f"{path.name} missing IHDR chunk"
    width, height = struct.unpack(">II", header[16:24])
    return int(width), int(height)


def _resolve_site_route(site_dir: Path, ref: str, *, page_dir: Path) -> Path | None:
    """Resolve root-relative or relative site link under Cloudflare drop-trailing-slash rules."""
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


def _extract_jsonld_blocks(html_text: str) -> list[dict[str, Any]]:
    blocks = re.findall(
        r'<script\s+type="application/ld\+json"\s*>(.*?)</script>',
        html_text,
        flags=re.S | re.I,
    )
    return [json.loads(block) for block in blocks]


class _ModelPageHTMLParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.ids: set[str] = set()
        self.copy_targets: list[str] = []
        self.text_by_id: dict[str, list[str]] = {}
        self.inline_exec_scripts = 0
        self.script_srcs: list[str] = []
        self._id_stack: list[str | None] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = dict(attrs)
        elem_id = attr_map.get("id")
        if elem_id:
            self.ids.add(elem_id)
            self.text_by_id.setdefault(elem_id, [])
        self._id_stack.append(elem_id)

        target = attr_map.get("data-copy-target")
        if target is not None:
            self.copy_targets.append(target)

        if tag == "script":
            src = attr_map.get("src")
            stype = (attr_map.get("type") or "").strip().lower()
            if src:
                self.script_srcs.append(src)
            elif stype != "application/ld+json":
                self.inline_exec_scripts += 1

    def handle_endtag(self, tag: str) -> None:
        if self._id_stack:
            self._id_stack.pop()

    def handle_data(self, data: str) -> None:
        for elem_id in self._id_stack:
            if elem_id:
                self.text_by_id[elem_id].append(data)


def _load_model_builder() -> Any:
    spec = importlib.util.spec_from_file_location(
        "build_model_pages_test", BUILD_MODEL_PAGES_SCRIPT
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_all_models_have_verified_html_json_svg_and_sitemap_entries() -> None:
    """Every model in benchmark_data.json must have a CSP-safe HTML page, verified JSON, clean SVG chart, and valid links."""
    bench = json.loads(BENCHMARK_JSON.read_text(encoding="utf-8"))
    models = bench["v07_models"]
    by_key = {m["key"]: m for m in models}
    assert len(models) >= 21

    reg = json.loads(REGISTRY_JSON.read_text(encoding="utf-8"))["models"]
    subs: dict[str, dict[str, float]] = {}
    for k, meta in reg.items():
        raw = json.loads((REPO_ROOT / meta["submission_file"]).read_text("utf-8"))
        subs[k] = {str(it["item_id"]): float(it["delta_v"]) for it in raw["items"]}

    sitemap_text = SITEMAP_XML.read_text(encoding="utf-8")
    llms_text = LLMS_TXT.read_text(encoding="utf-8")
    assert "https://spof-bench.uairi.org/models<" in sitemap_text
    assert "https://spof-bench.uairi.org/zh/models<" in sitemap_text
    assert "https://spof-bench.uairi.org/cited-by<" in sitemap_text
    assert (MODELS_HTML_DIR / "index.html").is_file()
    assert (ZH_MODELS_HTML_DIR / "index.html").is_file()

    # Models directory pages (EN & ZH) include full OG/Twitter + CollectionPage/ItemList/BreadcrumbList JSON-LD
    for dir_path, expected_lang in (
        (MODELS_HTML_DIR / "index.html", "en"),
        (ZH_MODELS_HTML_DIR / "index.html", "zh-Hans"),
    ):
        dir_html = dir_path.read_text(encoding="utf-8")
        assert f'<html lang="{expected_lang}"' in dir_html
        assert 'property="og:image"' in dir_html
        assert 'name="twitter:card"' in dir_html
        blocks = _extract_jsonld_blocks(dir_html)
        assert len(blocks) == 2
        org_block = next((b for b in blocks if b.get("@type") == "Organization"), None)
        assert org_block is not None and org_block.get("sameAs")
        graph_block = next((b for b in blocks if "@graph" in b), None)
        assert graph_block is not None
        types = {n.get("@type") for n in graph_block.get("@graph", [])}
        assert {"CollectionPage", "ItemList", "BreadcrumbList"}.issubset(types)

    dir_json = json.loads((MODELS_JSON_DIR / "index.json").read_text(encoding="utf-8"))
    assert dir_json["n_models"] == len(models)
    assert [m["key"] for m in dir_json["models"]] == [m["key"] for m in models]

    for rank, model in enumerate(models, start=1):
        mkey = model["key"]
        html_path = MODELS_HTML_DIR / f"{mkey}.html"
        zh_html_path = ZH_MODELS_HTML_DIR / f"{mkey}.html"
        json_path = MODELS_JSON_DIR / f"{mkey}.json"
        svg_path = CHARTS_DIR / f"{mkey}.svg"
        og_path = OG_DIR / f"{mkey}.png"

        assert html_path.is_file(), f"Missing EN model page: {html_path}"
        assert zh_html_path.is_file(), f"Missing ZH model page: {zh_html_path}"
        assert json_path.is_file(), f"Missing model JSON: {json_path}"
        assert svg_path.is_file(), f"Missing model SVG chart: {svg_path}"
        assert og_path.is_file(), f"Missing model OG PNG card: {og_path}"
        dims = _read_png_dimensions(og_path)
        assert dims == (1200, 630), f"{og_path.name} wrong dimensions: {dims}"

        # HTML structural, CSP, copy-target, Schema.org, semantic <details>, and clean route checks (EN & ZH)
        for cur_path, expected_lang, expected_canon in (
            (html_path, "en", f"https://spof-bench.uairi.org/models/{mkey}"),
            (zh_html_path, "zh-Hans", f"https://spof-bench.uairi.org/zh/models/{mkey}"),
        ):
            html_text = cur_path.read_text(encoding="utf-8")
            assert f'<html lang="{expected_lang}"' in html_text
            assert 'id="cited-by"' not in html_text
            assert "&amp;amp;" not in html_text
            assert ">None<" not in html_text
            assert 'cite-card-panel" hidden' not in html_text
            assert '<details class="kumo-layer-card cite-card">' in html_text
            assert f'rel="canonical" href="{expected_canon}"' in html_text
            assert (
                f'property="og:image" content="https://spof-bench.uairi.org/assets/og/{mkey}.png"'
                in html_text
            )
            assert 'property="og:image:width" content="1200"' in html_text
            assert 'property="og:image:height" content="630"' in html_text
            assert "?lang=zh" not in html_text

            parser = _ModelPageHTMLParser()
            parser.feed(html_text)
            assert parser.inline_exec_scripts == 0, (
                f"{cur_path.name} contains inline executable <script> (violates CSP)"
            )
            assert "/assets/common.js" in parser.script_srcs
            assert "/assets/i18n.js" in parser.script_srcs
            assert "/assets/model-page.js" in parser.script_srcs
            assert parser.copy_targets == [
                "cite-press",
                "cite-modelcard",
                "cite-bibtex",
                "cite-cli",
            ]
            for cid in parser.copy_targets:
                assert cid in parser.ids
                assert "".join(parser.text_by_id[cid]).strip(), (
                    f"Empty #{cid} on {mkey}"
                )
            assert "10.5281/zenodo.25221039" in html_text

            # Schema.org JSON-LD validation (standalone Organization + @graph without invalid distribution on TechArticle)
            blocks = _extract_jsonld_blocks(html_text)
            assert len(blocks) == 2
            org_block = next(
                (b for b in blocks if b.get("@type") == "Organization"), None
            )
            assert org_block is not None
            assert org_block.get("@id") == "https://uairi.org/#organization"
            assert org_block.get("sameAs")
            graph_block = next((b for b in blocks if "@graph" in b), None)
            assert graph_block is not None
            graph = graph_block.get("@graph", [])
            by_type = {n.get("@type"): n for n in graph}
            assert {"TechArticle", "Dataset", "BreadcrumbList"}.issubset(by_type.keys())
            article = by_type["TechArticle"]
            assert "distribution" not in article
            assert article["author"]["@id"] == "https://uairi.org/#organization"
            assert article["publisher"]["@id"] == "https://uairi.org/#organization"
            assert "datePublished" in article
            assert article["inLanguage"] == expected_lang
            assert article["image"]["url"] == (
                f"https://spof-bench.uairi.org/assets/og/{mkey}.png"
            )
            assert article["about"].get("identifier")
            assert len(by_type["Dataset"]["distribution"]) == 2

            for m_ref in re.finditer(r'(?:href|src)="([^"]+)"', html_text):
                ref = m_ref.group(1)
                if ref.startswith(("http://", "https://", "mailto:", "#")):
                    continue
                resolved = _resolve_site_route(SITE_DIR, ref, page_dir=cur_path.parent)
                assert resolved is not None, f"{cur_path} broken site reference: {ref}"

        # Model JSON integrity, exact pairwise sign/h2h verification, diagnostics sanity, and privacy scan
        mjson = json.loads(json_path.read_text(encoding="utf-8"))
        assert mjson["rank_overall"] == rank
        assert mjson["model"]["key"] == mkey
        assert mjson["canonical_url"] == f"https://spof-bench.uairi.org/models/{mkey}"
        assert mjson["zh_url"] == f"https://spof-bench.uairi.org/zh/models/{mkey}"
        assert (
            mjson["og_image_url"]
            == f"https://spof-bench.uairi.org/assets/og/{mkey}.png"
        )
        assert (REPO_ROOT / mjson["submission_file"]).is_file(), (
            f"{mkey} submission_file missing: {mjson['submission_file']}"
        )
        assert len(mjson["diagnostics"]) == 4
        ret = mjson["diagnostics"][0]["metrics"]["retention_pct"]
        if ret is not None:
            assert 0.0 <= ret <= 150.0, f"{mkey} bogus retention_pct: {ret}"
        assert len(mjson["key_comparisons"]) >= 3
        for comp in mjson["key_comparisons"]:
            pk = comp["peer_key"]
            expected_diff = round(
                float(model["base_delta_v"]) - float(by_key[pk]["base_delta_v"]), 2
            )
            assert abs(float(comp["dv_diff"]) - expected_diff) <= 0.05
            assert comp["h2h"] is not None
            assert comp["h2h"]["n_paired"] == 64
            wins = sum(
                1 for iid in subs[mkey] if subs[mkey][iid] > subs[pk][iid] + 1e-9
            )
            losses = sum(
                1 for iid in subs[mkey] if subs[mkey][iid] < subs[pk][iid] - 1e-9
            )
            assert comp["h2h"]["wins"] == wins
            assert comp["h2h"]["losses"] == losses
        assert scan_json_file(json_path) == []

        # SVG valid XML + zero bar-vs-value overlap + branded footer
        svg_text = svg_path.read_text(encoding="utf-8")
        root = ET.fromstring(svg_text)
        width = float(root.attrib["width"])
        assert f"spof-bench.uairi.org/models/{mkey}<" in svg_text
        bars: list[tuple[float, float, float]] = []
        vtexts: list[tuple[float, float, float, str]] = []
        for elem in root.iter():
            tag = elem.tag.split("}")[-1]
            if tag == "rect" and elem.attrib.get("height") == "16":
                bx = float(elem.attrib["x"])
                bars.append(
                    (float(elem.attrib["y"]) + 8, bx, bx + float(elem.attrib["width"]))
                )
            elif tag == "text":
                tx = float(elem.attrib.get("x", 0))
                ty = float(elem.attrib.get("y", 0))
                txt = elem.text or ""
                fs = float(elem.attrib.get("font-size", 11))
                anc = elem.attrib.get("text-anchor", "start")
                est_w = len(txt) * fs * 0.6
                if anc == "middle":
                    x0, x1 = tx - est_w / 2, tx + est_w / 2
                elif anc == "end":
                    x0, x1 = tx - est_w, tx
                else:
                    x0, x1 = tx, tx + est_w
                assert 8 <= x0 and x1 <= width - 8, f"{mkey}.svg OOB text {txt!r}"
                if elem.attrib.get("font-size") == "11.5":
                    vtexts.append((ty - 4, x0, x1, txt))
        for vy, tx0, tx1, txt in vtexts:
            for by, bx0, bx1 in bars:
                if abs(by - vy) < 6:
                    assert tx1 <= bx0 + 1 or tx0 >= bx1 - 1, (
                        f"{mkey}.svg value label {txt!r} overlaps bar"
                    )

        # Sitemap & llms.txt discovery (clean extensionless EN + ZH URLs)
        assert f"https://spof-bench.uairi.org/models/{mkey}<" in sitemap_text
        assert f"https://spof-bench.uairi.org/zh/models/{mkey}<" in sitemap_text
        assert f"https://spof-bench.uairi.org/models/{mkey})" in llms_text
        assert f"https://spof-bench.uairi.org/zh/models/{mkey})" in llms_text
        assert f"https://spof-bench.uairi.org/data/models/{mkey}.json" in llms_text


def test_model_page_generation_is_deterministic(tmp_path: Path) -> None:
    """Rebuilding model pages, ZH homepage, OG PNGs, and sitemap into a clean temp dir matches committed outputs byte-for-byte."""
    mod = _load_model_builder()
    bench = json.loads(BENCHMARK_JSON.read_text(encoding="utf-8"))

    has_og_deps = (
        importlib.util.find_spec("matplotlib") is not None
        and importlib.util.find_spec("PIL") is not None
    )
    tmp_site = tmp_path / "site"
    mod.build_all_model_pages(
        bench,
        site_dir=tmp_site,
        submissions_dir=REPO_ROOT / "results" / "submissions",
        registry_path=REGISTRY_JSON,
        replays_data_path=SITE_DIR / "data" / "replays_data.json",
        notes_index_path=SITE_DIR / "data" / "notes" / "index.json",
        en_index_path=SITE_DIR / "index.html",
        i18n_js_path=SITE_DIR / "assets" / "i18n.js",
        update_sitemap=True,
        generate_og_pngs=has_og_deps,
    )

    assert (tmp_site / "sitemap.xml").read_text(
        encoding="utf-8"
    ) == SITEMAP_XML.read_text(encoding="utf-8")
    assert (tmp_site / "zh" / "index.html").read_text(encoding="utf-8") == (
        SITE_DIR / "zh" / "index.html"
    ).read_text(encoding="utf-8")
    assert (tmp_site / "models" / "index.html").read_text(encoding="utf-8") == (
        MODELS_HTML_DIR / "index.html"
    ).read_text(encoding="utf-8")
    assert (tmp_site / "zh" / "models" / "index.html").read_text(encoding="utf-8") == (
        ZH_MODELS_HTML_DIR / "index.html"
    ).read_text(encoding="utf-8")
    assert (tmp_site / "data" / "models" / "index.json").read_text(
        encoding="utf-8"
    ) == (MODELS_JSON_DIR / "index.json").read_text(encoding="utf-8")

    for sample_key in (
        "clef-2-dm",
        "qwen4-35b-a3b",
        "gemini-4-neon",
        "gpt-6-luna-decisions-dm",
    ):
        assert (tmp_site / "models" / f"{sample_key}.html").read_text(
            encoding="utf-8"
        ) == (MODELS_HTML_DIR / f"{sample_key}.html").read_text(encoding="utf-8")
        assert (tmp_site / "zh" / "models" / f"{sample_key}.html").read_text(
            encoding="utf-8"
        ) == (ZH_MODELS_HTML_DIR / f"{sample_key}.html").read_text(encoding="utf-8")
        assert (tmp_site / "data" / "models" / f"{sample_key}.json").read_text(
            encoding="utf-8"
        ) == (MODELS_JSON_DIR / f"{sample_key}.json").read_text(encoding="utf-8")
        assert (tmp_site / "assets" / "charts" / f"{sample_key}.svg").read_text(
            encoding="utf-8"
        ) == (CHARTS_DIR / f"{sample_key}.svg").read_text(encoding="utf-8")
        if has_og_deps:
            assert (tmp_site / "assets" / "og" / f"{sample_key}.png").read_bytes() == (
                OG_DIR / f"{sample_key}.png"
            ).read_bytes()


def test_cited_by_standalone_page_and_parity() -> None:
    """Cited By must live on standalone site/cited-by.html (not homepage or model pages) and stay in sync with JSON/docs/READMEs."""
    assert CITATIONS_JSON.is_file()
    assert CITED_BY_HTML.is_file()
    assert scan_json_file(CITATIONS_JSON) == []

    citations = json.loads(CITATIONS_JSON.read_text(encoding="utf-8"))["citations"]
    assert len(citations) >= 1
    bitwidth = citations[0]
    assert bitwidth["source"] == "Bitwidth"
    assert bitwidth["title"] == "The Qwen4-35B-A3B Fine-Tune Wave"
    assert (
        bitwidth["url"]
        == "https://bitwidth.ai/articles/the-qwen4-35b-a3b-fine-tune-wave"
    )
    assert bitwidth["date"] == "2026-12-15"

    # Standalone cited-by.html is CSP-safe and lists title + URL cleanly
    cited_html = CITED_BY_HTML.read_text(encoding="utf-8")
    parser = _ModelPageHTMLParser()
    parser.feed(cited_html)
    assert parser.inline_exec_scripts == 0
    assert bitwidth["title"] in cited_html
    assert bitwidth["url"] in cited_html

    # Homepage links to /cited-by without embedding an inline #cited-by section
    index_html = (SITE_DIR / "index.html").read_text(encoding="utf-8")
    assert 'id="cited-by"' not in index_html
    assert 'href="/cited-by"' in index_html

    # Docs & all four READMEs
    docs_md = (REPO_ROOT / "docs" / "citations.md").read_text(encoding="utf-8")
    assert bitwidth["url"] in docs_md
    for readme_name in ("README.md", "README.zh-CN.md", "README.ja.md", "README.fr.md"):
        text = (REPO_ROOT / readme_name).read_text(encoding="utf-8")
        assert re.search(r"(?m)^## Cited By", text), (
            f"{readme_name} missing '## Cited By' section"
        )
        assert bitwidth["url"] in text, f"{readme_name} missing Bitwidth citation URL"
