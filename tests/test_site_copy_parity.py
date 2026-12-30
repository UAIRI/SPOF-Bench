"""Automated copy-parity tests preventing editorial drift across builder scripts, site JSONs, UI, and READMEs."""

from __future__ import annotations

import copy
import importlib.util
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
BUILD_SCRIPT = REPO_ROOT / "scripts" / "build_site_data.py"
SITE_DIR = REPO_ROOT / "site"
DATA_DIR = SITE_DIR / "data"
BENCHMARK_DATA_PATH = DATA_DIR / "benchmark_data.json"
LEADERBOARD_JSON_PATH = REPO_ROOT / "results" / "leaderboard_v0.7.json"
REGISTRY_JSON_PATH = REPO_ROOT / "results" / "model_registry.json"
REPLAYS_DATA_PATH = DATA_DIR / "replays_data.json"
REPLAYS_DIR = DATA_DIR / "replays"
COMMON_JS_PATH = SITE_DIR / "assets" / "common.js"
I18N_JS_PATH = SITE_DIR / "assets" / "i18n.js"
REPLAYS_JS_PATH = SITE_DIR / "assets" / "replays.js"
INDEX_HTML_PATH = SITE_DIR / "index.html"
REPLAYS_HTML_PATH = SITE_DIR / "replays.html"
LLMS_FULL_PATH = SITE_DIR / "llms-full.txt"
JSC_BINARY = Path(
    "/System/Library/Frameworks/JavaScriptCore.framework/Versions/Current/Helpers/jsc"
)


def _find_js_runtime() -> tuple[str, str] | None:
    node = shutil.which("node")
    if node:
        return ("node", node)
    if JSC_BINARY.is_file():
        return ("jsc", str(JSC_BINARY))
    return None


README_FILES = [
    REPO_ROOT / "README.md",
    REPO_ROOT / "README.zh-CN.md",
    REPO_ROOT / "README.ja.md",
    REPO_ROOT / "README.fr.md",
]

_EN_COUNT_WORDS = {
    1: "one",
    2: "two",
    3: "three",
    4: "four",
    5: "five",
    6: "six",
    7: "seven",
    8: "eight",
    9: "nine",
    10: "ten",
}
_ZH_COUNT_WORDS = {
    1: "一",
    2: "两",
    3: "三",
    4: "四",
    5: "五",
    6: "六",
    7: "七",
    8: "八",
    9: "九",
    10: "十",
}


def _load_build_module() -> Any:
    spec = importlib.util.spec_from_file_location(
        "build_site_data_parity", BUILD_SCRIPT
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _extract_i18n_values(key: str) -> list[str]:
    """Extract all occurrences of `"<key>": "<value>"` from site/assets/i18n.js (EN and ZH)."""
    src = I18N_JS_PATH.read_text(encoding="utf-8")
    pattern = re.compile(rf'"{re.escape(key)}"\s*:\s*"((?:[^"\\]|\\.)*)"')
    return [json.loads(f'"{m.group(1)}"') for m in pattern.finditer(src)]


def _extract_html_i18n_text(html_path: Path, key: str) -> str:
    html = html_path.read_text(encoding="utf-8")
    m = re.search(rf'data-i18n="{re.escape(key)}"[^>]*>([^<]+)<', html)
    assert m is not None, f"Missing data-i18n='{key}' in {html_path.name}"
    return " ".join(m.group(1).split())


def test_benchmark_data_and_results_leaderboard_match_builder_constants() -> None:
    """Published benchmark_data.json and results/leaderboard_v0.7.json must stay in exact parity with model_registry.json."""
    bench_raw = BENCHMARK_DATA_PATH.read_text(encoding="utf-8")
    lb_raw = LEADERBOARD_JSON_PATH.read_text(encoding="utf-8")
    assert bench_raw == lb_raw, (
        "site/data/benchmark_data.json drifted from results/leaderboard_v0.7.json"
    )

    bench = json.loads(bench_raw)
    registry = _load_json(REGISTRY_JSON_PATH)["models"]

    v07_models = bench["v07_models"]
    llm_models = [m for m in v07_models if not m.get("is_decision_model")]
    dm_models = [m for m in v07_models if m.get("is_decision_model")]
    reg_llms = [m for m in registry.values() if not m.get("is_decision_model")]
    reg_dms = [m for m in registry.values() if m.get("is_decision_model")]
    assert len(llm_models) == len(reg_llms)
    assert len(dm_models) == len(reg_dms)
    assert len(v07_models) == len(registry)

    for model in v07_models:
        mkey = model["key"]
        assert mkey in registry, f"Unexpected model key in benchmark_data.json: {mkey}"
        expected = registry[mkey]
        assert model["profile_tag"] == expected["profile_tag"], (
            f"{mkey} profile_tag drifted from model_registry.json"
        )
        assert model["profile_tag_zh"] == expected["profile_tag_zh"], (
            f"{mkey} profile_tag_zh drifted from model_registry.json"
        )
        assert model["summary"] == expected["summary"], (
            f"{mkey} summary drifted from model_registry.json"
        )
        assert model["summary_zh"] == expected["summary_zh"], (
            f"{mkey} summary_zh drifted from model_registry.json"
        )

    for fc_model in bench.get("v07_fullctx_models", []):
        base_key = fc_model["key"].removesuffix("-fc")
        assert base_key in registry, f"Unexpected fullctx model key: {fc_model['key']}"
        expected = registry[base_key]
        assert fc_model["profile_tag"] == expected["fullctx_profile_tag"], (
            f"{fc_model['key']} profile_tag drifted from model_registry.json"
        )
        assert fc_model["profile_tag_zh"] == expected["fullctx_profile_tag_zh"], (
            f"{fc_model['key']} profile_tag_zh drifted from model_registry.json"
        )
        assert fc_model["summary"] == expected["fullctx_summary"], (
            f"{fc_model['key']} summary drifted from model_registry.json"
        )
        assert fc_model["summary_zh"] == expected["fullctx_summary_zh"], (
            f"{fc_model['key']} summary_zh drifted from model_registry.json"
        )


def test_replays_editorial_matches_builder_constants() -> None:
    """Published replays_data.json and split per-case JSONs must match REPLAY_EDITORIAL."""
    mod = _load_build_module()
    replays_bundle = _load_json(REPLAYS_DATA_PATH)
    replays = replays_bundle["replays"]
    assert len(replays) == len(mod.REPLAY_EDITORIAL)

    for case in replays:
        iid = case["item_id"]
        editorial = mod.REPLAY_EDITORIAL[iid]
        assert case["headline"] == editorial["headline"], f"{iid} headline drifted"
        assert case["headline_zh"] == editorial["headline_zh"], (
            f"{iid} headline_zh drifted"
        )

        split_case = _load_json(REPLAYS_DIR / f"{iid}.json")
        assert split_case["headline"] == editorial["headline"], (
            f"split {iid} headline drifted"
        )
        assert split_case["headline_zh"] == editorial["headline_zh"], (
            f"split {iid} headline_zh drifted"
        )

        for mkey, ann_by_period in editorial.get("annotations", {}).items():
            periods = {p["period"]: p for p in case["models"][mkey]["periods"]}
            split_periods = {
                p["period"]: p for p in split_case["models"][mkey]["periods"]
            }
            for pnum, ann_expected in ann_by_period.items():
                assert periods[pnum]["annotation"]["note"] == ann_expected["note"], (
                    f"{iid} {mkey} P{pnum} annotation.note drifted"
                )
                assert (
                    periods[pnum]["annotation"]["note_zh"] == ann_expected["note_zh"]
                ), f"{iid} {mkey} P{pnum} annotation.note_zh drifted"
                assert split_periods[pnum]["annotation"]["note"] == ann_expected["note"]
                assert (
                    split_periods[pnum]["annotation"]["note_zh"]
                    == ann_expected["note_zh"]
                )


def test_replay_025_copy_matches_actual_episode_scores() -> None:
    """CORE_V07_025_D2_BASE copy must match the actual reasoning-model count and episode leader."""
    bench = _load_json(BENCHMARK_DATA_PATH)
    is_reasoning_by_key = {
        m["key"]: bool(m.get("is_reasoning")) for m in bench["v07_models"]
    }

    replays_bundle = _load_json(REPLAYS_DATA_PATH)
    case = next(
        r for r in replays_bundle["replays"] if r["item_id"] == "CORE_V07_025_D2_BASE"
    )
    models = case["models"]

    ranked = sorted(
        models.items(), key=lambda kv: float(kv[1]["delta_v"]), reverse=True
    )
    leader_key, leader_data = ranked[0]
    leader_score_str = f"{float(leader_data['delta_v']):,.2f}"
    leader_short = leader_data["label"].split(" (")[0]

    reasoning_models = [k for k in models if is_reasoning_by_key.get(k)]
    high_reasoning = [
        k for k in reasoning_models if float(models[k]["delta_v"]) > 1140.0
    ]
    n_reasoning = len(high_reasoning)
    assert n_reasoning >= 1

    expected_en_word = _EN_COUNT_WORDS[n_reasoning]
    expected_zh_word = _ZH_COUNT_WORDS[n_reasoning]

    headline = case["headline"]
    headline_zh = case["headline_zh"]
    assert f"{expected_en_word} reasoning models" in headline.lower()
    assert f"{expected_zh_word}款推理模型" in headline_zh
    for stale_n in range(1, n_reasoning):
        assert f"{_EN_COUNT_WORDS[stale_n]} reasoning models" not in headline.lower()
        assert f"{_ZH_COUNT_WORDS[stale_n]}款推理模型" not in headline_zh
    assert leader_short in headline and leader_score_str in headline
    assert leader_short in headline_zh and leader_score_str in headline_zh

    glm_p6 = next(p for p in models["glm-5.4"]["periods"] if p["period"] == 6)
    note = glm_p6["annotation"]["note"]
    note_zh = glm_p6["annotation"]["note_zh"]
    if leader_key != "glm-5.4":
        assert "leads all evaluated models" not in note.lower()
        assert "位列全部模型第一" not in note_zh
        assert leader_short in note and leader_score_str in note
        assert leader_short in note_zh and leader_score_str in note_zh


def test_silent_switch_reprobing_leader_copy_matches_metrics() -> None:
    """GLM-5.4 re-probing copy must accurately reflect its rank in benchmark_data.json."""
    bench = _load_json(BENCHMARK_DATA_PATH)
    llm_models = [m for m in bench["v07_models"] if not m.get("is_decision_model")]
    reprobe_ranked = sorted(
        llm_models, key=lambda m: float(m["d3_reprobe_pct"]), reverse=True
    )

    leader = reprobe_ranked[0]
    second = reprobe_ranked[1]
    glm_rank = next(i for i, m in enumerate(reprobe_ranked, 1) if m["key"] == "glm-5.4")
    glm = reprobe_ranked[glm_rank - 1]
    assert glm_rank > 1, "Expected GLM-5.4 not to lead silent-switch re-probing"

    leader_pct = f"{float(leader['d3_reprobe_pct']):.1f}%"
    second_pct = f"{float(second['d3_reprobe_pct']):.1f}%"
    glm_pct = f"{float(glm['d3_reprobe_pct']):.1f}%"

    assert "leads on re-probing" not in glm["summary"].lower()
    assert glm_pct in glm["summary"] and leader_pct in glm["summary"]
    assert "复查率最高" not in glm["summary_zh"]
    assert glm_pct in glm["summary_zh"] and leader_pct in glm["summary_zh"]

    if glm_rank > 2:
        assert "second behind" not in glm["summary"].lower(), (
            f"GLM-5.4 ranks #{glm_rank}, not #2: {glm['summary']}"
        )
        assert second_pct in glm["summary"], (
            f"Expected #2 re-probe rate ({second_pct}) alongside GLM-5.4: {glm['summary']}"
        )
        assert second_pct in glm["summary_zh"], (
            f"Expected #2 re-probe rate ({second_pct}) in ZH copy: {glm['summary_zh']}"
        )


def test_cold_takeover_leader_copy_matches_metrics() -> None:
    """Site copy must credit the actual Cold Takeover leader and list all positive Cold Takeover models."""
    bench = _load_json(BENCHMARK_DATA_PATH)
    all_models = bench["v07_models"]
    positive_cold = [m for m in all_models if float(m["cold_triage_delta_v"]) > 0.0]

    en_f3, zh_f3 = _extract_i18n_values("home.f3.body")
    html_f3 = _extract_html_i18n_text(INDEX_HTML_PATH, "home.f3.body")
    for pos_model in positive_cold:
        short_name = pos_model["label"].split(" (")[0]
        for text in (en_f3, zh_f3, html_f3):
            assert short_name in text, (
                f"Cold Takeover summary missing positive model {short_name}: {text}"
            )


def test_active_loss_cut_recall_leadership_matches_matched_budget_and_fullctx() -> None:
    """Verify Active Loss-Cut Recall & Selectivity leadership claims match the 21/21 matched-budget primary track and 11-DM Full-Ctx ablation."""
    bench = _load_json(BENCHMARK_DATA_PATH)
    all_models = bench["v07_models"]
    llm_models = [m for m in all_models if not m.get("is_decision_model")]
    fc_models = bench["v07_fullctx_models"]

    overall_recall_leader = max(all_models, key=lambda m: float(m["active_recall"]))
    llm_recall_leader = max(llm_models, key=lambda m: float(m["active_recall"]))
    assert (
        overall_recall_leader["key"]
        == llm_recall_leader["key"]
        == "meta-muse-ember-1.1"
    )
    recall_str = f"{float(llm_recall_leader['active_recall']):.1f}%"
    assert recall_str == "47.7%"

    # Backup Selectivity is led by an Interactive Decision Model (Perplexity Decider V1.2 +69.8pp)
    overall_sel_leader = max(all_models, key=lambda m: float(m["trap_sel_plain"]))
    assert overall_sel_leader["is_decision_model"] is True
    assert overall_sel_leader["is_full_context"] is False

    # Full-Context ablation keeps 12 Full-Context DMs led in active recall by Gemini Decision 1
    assert len(fc_models) == 12
    assert all(m.get("is_full_context") is True for m in fc_models)
    fc_recall_leader = max(fc_models, key=lambda m: float(m["active_recall"]))
    assert fc_recall_leader["key"] == "gemini-decision-1-dm-fc"

    # Active recall leader summary (EN + ZH) reports real 47.7% active recall
    assert recall_str in llm_recall_leader["summary"]
    assert recall_str in llm_recall_leader["summary_zh"]

    # Net-gain leader (Gemini 4 Neon) must not claim overall active recall or selectivity lead
    gem4 = next(m for m in all_models if m["key"] == "gemini-4-neon")
    assert "and Active Loss-Cut Recall (46.2%)" not in gem4["summary"]
    assert "在手止损率第一" not in gem4["summary_zh"]
    assert "同步领先备份签约选择性（+58.0pp）" not in gem4["summary_zh"]

    # site/llms-full.txt finding #1 matches the matched-budget primary track
    llms_text = LLMS_FULL_PATH.read_text(encoding="utf-8")
    llms_line = next(
        line for line in llms_text.splitlines() if "Active Loss-Cut Recall" in line
    )
    assert recall_str in llms_line
    assert (
        f"Perplexity Decider V1.2 leads all {len(all_models)} models on Backup Selectivity"
        in llms_line
    )


def test_readmes_llms_full_and_builder_have_no_stale_model_or_test_counts() -> None:
    """Multilingual READMEs, llms-full.txt, and builder comments must match current verified model counts."""
    bench = _load_json(BENCHMARK_DATA_PATH)
    all_models = bench["v07_models"]
    total_models = len(all_models)
    llm_count = sum(1 for m in all_models if not m.get("is_decision_model"))
    dm_count = sum(1 for m in all_models if m.get("is_decision_model"))

    build_src = BUILD_SCRIPT.read_text(encoding="utf-8")
    for stale_llm_count in range(1, llm_count):
        assert f"all {stale_llm_count} complete models" not in build_src

    stale_9_patterns = [
        r"(?<!\d)9\s*模型",
        r"(?<!\d)9\s*モデル",
        r"(?<!\d)9\s*modèles",
        r"\b9-model\b",
        r"\b9\s+models\b",
    ]
    stale_43_patterns = [
        r"(?<!\d)43\s*项",
        r"(?<!\d)43\s*件",
        r"\b43\s+tests\b",
    ]
    for readme_path in README_FILES:
        text = readme_path.read_text(encoding="utf-8")
        for pat in stale_9_patterns:
            assert not re.search(pat, text, flags=re.IGNORECASE), (
                f"{readme_path.name} contains stale 9-model reference matching /{pat}/"
            )
        for pat in stale_43_patterns:
            assert not re.search(pat, text, flags=re.IGNORECASE), (
                f"{readme_path.name} contains stale hardcoded 43-test count matching /{pat}/"
            )
        results_line = next(ln for ln in text.splitlines() if "├── results/" in ln)
        assert str(total_models) in results_line, (
            f"{readme_path.name} results/ tree line must mention {total_models} models: {results_line}"
        )

    llms_text = LLMS_FULL_PATH.read_text(encoding="utf-8")
    assert (
        f"All {total_models} primary entries ({llm_count} tool-calling LLM agents + {dm_count} Interactive Mode A Decision Models)"
        in llms_text
    )
    for model in all_models:
        short_label = model["label"].split(" (")[0]
        assert short_label in llms_text, (
            f"site/llms-full.txt missing verified model {model['label']}"
        )

    llms_short_text = (SITE_DIR / "llms.txt").read_text(encoding="utf-8")
    total_pairs = total_models * (total_models - 1) // 2
    assert (
        f"all-{total_pairs} paired Holm-Bonferroni tests across all {total_models} matched-budget models"
        in llms_short_text
    )
    for model in all_models:
        short_label = model["label"].split(" (")[0]
        assert short_label in llms_short_text, (
            f"site/llms.txt missing verified model {model['label']}"
        )

    replays_bundle = _load_json(REPLAYS_DATA_PATH)
    replays_model_count = len(replays_bundle["replays"][0]["models"])
    replays_html = REPLAYS_HTML_PATH.read_text(encoding="utf-8")
    if replays_model_count < total_models:
        assert f"{replays_model_count} tool-calling LLMs" in replays_html
    else:
        assert replays_model_count == total_models
    assert f"{total_models}-model" in replays_html
    assert f"{total_models} verified models" in replays_html
    assert "6 tool-calling LLMs" not in replays_html
    assert "11-model" not in replays_html
    assert "11 verified models" not in replays_html
    assert "18-model" not in replays_html
    assert "18 verified models" not in replays_html

    methodology_html = (SITE_DIR / "methodology.html").read_text(encoding="utf-8")
    assert f"{total_pairs}-pair Holm-Bonferroni" in methodology_html
    assert "15-pair Holm-Bonferroni" not in methodology_html


def test_sync_editorial_cli_patches_only_editorial_strings(tmp_path: Path) -> None:
    """scripts/build_site_data.py --sync-editorial must restore editorial strings in benchmark, leaderboard, and replay JSONs."""
    out_dir = tmp_path / "data"
    out_dir.mkdir()
    lb_path = tmp_path / "leaderboard_v0.7.json"
    shutil.copy2(BENCHMARK_DATA_PATH, out_dir / "benchmark_data.json")
    shutil.copy2(LEADERBOARD_JSON_PATH, lb_path)
    shutil.copy2(REPLAYS_DATA_PATH, out_dir / "replays_data.json")

    orig_bench = _load_json(out_dir / "benchmark_data.json")
    orig_replays = _load_json(out_dir / "replays_data.json")

    # Introduce deliberate editorial drift in all copied bundles
    drifted_bench = copy.deepcopy(orig_bench)
    drifted_bench["v07_models"][0]["summary"] = "DRIFTED SUMMARY"
    drifted_bench["v07_models"][0]["summary_zh"] = "漂移摘要"
    drifted_bench_text = json.dumps(drifted_bench, indent=2, ensure_ascii=False)
    (out_dir / "benchmark_data.json").write_text(drifted_bench_text, encoding="utf-8")
    lb_path.write_text(drifted_bench_text, encoding="utf-8")

    drifted_replays = copy.deepcopy(orig_replays)
    case_025 = next(
        r for r in drifted_replays["replays"] if r["item_id"] == "CORE_V07_025_D2_BASE"
    )
    case_025["headline"] = "DRIFTED HEADLINE"
    case_025["headline_zh"] = "漂移标题"
    glm_p6 = next(
        p for p in case_025["models"]["glm-5.4"]["periods"] if p["period"] == 6
    )
    glm_p6["annotation"]["note"] = "DRIFTED NOTE"
    glm_p6["annotation"]["note_zh"] = "漂移注释"
    (out_dir / "replays_data.json").write_text(
        json.dumps(drifted_replays, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    subprocess.run(
        [
            sys.executable,
            str(BUILD_SCRIPT),
            "--sync-editorial",
            "--out-dir",
            str(out_dir),
            "--leaderboard-path",
            str(lb_path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )

    synced_bench_raw = (out_dir / "benchmark_data.json").read_text(encoding="utf-8")
    synced_lb_raw = lb_path.read_text(encoding="utf-8")
    synced_replays_raw = (out_dir / "replays_data.json").read_text(encoding="utf-8")
    assert synced_bench_raw == BENCHMARK_DATA_PATH.read_text(encoding="utf-8")
    assert synced_lb_raw == LEADERBOARD_JSON_PATH.read_text(encoding="utf-8")
    assert synced_bench_raw == synced_lb_raw
    assert synced_replays_raw == REPLAYS_DATA_PATH.read_text(encoding="utf-8")
    assert (out_dir / "replays_index.json").read_text(encoding="utf-8") == (
        DATA_DIR / "replays_index.json"
    ).read_text(encoding="utf-8")
    assert (out_dir / "replays" / "CORE_V07_025_D2_BASE.json").read_text(
        encoding="utf-8"
    ) == (REPLAYS_DIR / "CORE_V07_025_D2_BASE.json").read_text(encoding="utf-8")


def test_zenodo_concept_doi_and_citation_parity() -> None:
    """CITATION.cff, multilingual READMEs, site pages, and LLM references must publish the canonical Zenodo Concept DOI."""
    concept_doi = "10.5281/zenodo.25221039"
    concept_url = f"https://doi.org/{concept_doi}"
    badge_url = f"https://zenodo.org/badge/DOI/{concept_doi}.svg"

    citation_cff = (REPO_ROOT / "CITATION.cff").read_text(encoding="utf-8")
    assert f'doi: "{concept_doi}"' in citation_cff
    assert "0009-0000-6891-574X" in citation_cff

    for readme_path in README_FILES:
        text = readme_path.read_text(encoding="utf-8")
        assert badge_url in text, f"{readme_path.name} missing Zenodo DOI badge"
        assert concept_url in text, f"{readme_path.name} missing Zenodo Concept DOI URL"

    index_html = INDEX_HTML_PATH.read_text(encoding="utf-8")
    assert concept_url in index_html
    assert 'data-i18n="home.cta.paperDoi"' not in index_html
    assert 'class="placeholder-pill"' not in index_html

    for page_name in (
        "index.html",
        "replays.html",
        "play.html",
        "methodology.html",
        "submit.html",
    ):
        page_html = (SITE_DIR / page_name).read_text(encoding="utf-8")
        assert concept_url in page_html, (
            f"site/{page_name} footer missing Zenodo Concept DOI link"
        )

    zh_index_html = (SITE_DIR / "zh" / "index.html").read_text(encoding="utf-8")
    for label, home_html in (
        ("index.html", index_html),
        ("zh/index.html", zh_index_html),
    ):
        hero_match = re.search(
            r'<div class="hero-actions">(.*?)</div>', home_html, flags=re.DOTALL
        )
        assert hero_match is not None, f"site/{label} missing .hero-actions block"
        hero_actions = hero_match.group(1)
        assert 'data-i18n="home.cta.paperDoi"' not in hero_actions, (
            f"site/{label} hero should omit Zenodo CTA (arXiv CTA is primary)"
        )
        assert concept_url not in hero_actions, (
            f"site/{label} hero should omit Zenodo DOI button"
        )
        assert 'data-i18n="home.cta.arxiv">arXiv:2612.46406 ↗</span>' in hero_actions, (
            f"site/{label} hero missing arXiv CTA"
        )
        assert len(re.findall(r"<a\b", hero_actions)) == 3, (
            f"site/{label} hero should contain 3 CTAs (Leaderboard, GitHub, arXiv)"
        )

    llms_txt = (SITE_DIR / "llms.txt").read_text(encoding="utf-8")
    assert concept_url in llms_txt
    assert "Archival Artifact (Zenodo Concept DOI)" in llms_txt
    assert "Preprint & Archival Artifact (Zenodo Concept DOI)" not in llms_txt
    llms_full = LLMS_FULL_PATH.read_text(encoding="utf-8")
    assert concept_url in llms_full
    assert "Archival Artifact (Zenodo Concept DOI)" in llms_full
    assert "Preprint & Archival Artifact (Zenodo Concept DOI)" not in llms_full


def test_no_shell_expanded_currency_in_model_copy() -> None:
    """Guard against shell-eaten `$<digits>` variables (e.g. `+$338.4k` -> `+.4k`, `$7.08` -> `.08`) in model copy."""
    mangled_currency_re = re.compile(
        r"(?:[+\-]\.\d+k\b|(?:^|[\s(（/~·以])\.\d{2}(?=$|[\s,.)）;，。、]|k\b))"
    )

    registry = _load_json(REGISTRY_JSON_PATH)["models"]
    bench = _load_json(BENCHMARK_DATA_PATH)
    sources: list[tuple[str, dict[str, Any]]] = [
        *(("model_registry", m) for m in registry.values()),
        *(("benchmark_data.v07_models", m) for m in bench["v07_models"]),
        *(
            ("benchmark_data.v07_fullctx_models", m)
            for m in bench.get("v07_fullctx_models", [])
        ),
    ]

    for source_name, model in sources:
        mkey = model.get("key", "<unknown>")
        for field in ("profile_tag", "profile_tag_zh", "summary", "summary_zh"):
            text = model.get(field)
            if not isinstance(text, str):
                continue
            match = mangled_currency_re.search(text)
            assert match is None, (
                f"{source_name}[{mkey}].{field} contains suspected shell-eaten currency "
                f"{match.group(0)!r}: {text}"
            )

    ds1214 = next(
        m for m in bench["v07_models"] if m["key"] == "deepseek-v4.1-flash-1214"
    )
    for token in ("+$338.4k", "$7.08", "+$421.4k", "+$385.4k", "+$255.3k"):
        assert token in ds1214["summary"], (
            f"deepseek-v4.1-flash-1214 summary missing {token}"
        )
        assert token in ds1214["summary_zh"], (
            f"deepseek-v4.1-flash-1214 summary_zh missing {token}"
        )


def test_i18n_phase4_track2_and_play_replays_keys_parity(tmp_path: Path) -> None:
    """Verify 100% EN/ZH key parity in i18n.js, v0.8 waitlist framing for Track 2, and all Phase 4 keys."""
    runtime = _find_js_runtime()
    if runtime is None:
        pytest.skip("Neither Node.js nor JavaScriptCore runtime is available")
    _kind, binary = runtime

    i18n_src = I18N_JS_PATH.read_text(encoding="utf-8")
    driver = f"""
const __emit = typeof print === "function" ? print : console.log;
globalThis.document = {{
  documentElement: {{ lang: "en" }},
  addEventListener() {{}},
  querySelector() {{ return null; }},
  querySelectorAll() {{ return []; }},
}};
globalThis.window = {{
  document: globalThis.document,
  location: {{ href: "https://spof-bench.uairi.org/", pathname: "/", search: "", hash: "" }},
  localStorage: {{ getItem() {{ return null; }}, setItem() {{}} }},
}};
globalThis.URLSearchParams = class URLSearchParams {{ get() {{ return null; }} }};
{i18n_src}
const en = window.SPOF_I18N.DICT.en;
const zh = window.SPOF_I18N.DICT.zh;
const enKeys = Object.keys(en).sort();
const zhKeys = Object.keys(zh).sort();
const onlyEn = enKeys.filter((k) => !Object.prototype.hasOwnProperty.call(zh, k));
const onlyZh = zhKeys.filter((k) => !Object.prototype.hasOwnProperty.call(en, k));
__emit(JSON.stringify({{ onlyEn, onlyZh, en, zh }}));
"""
    script_path = tmp_path / "i18n_phase4.js"
    script_path.write_text(driver, encoding="utf-8")
    proc = subprocess.run([binary, str(script_path)], capture_output=True, text=True)
    assert proc.returncode == 0, f"i18n check failed:\n{proc.stderr}\n{proc.stdout}"
    out = json.loads([ln for ln in proc.stdout.splitlines() if ln.strip()][-1])

    assert out["onlyEn"] == [], f"EN-only keys: {out['onlyEn']}"
    assert out["onlyZh"] == [], f"ZH-only keys: {out['onlyZh']}"

    en = out["en"]
    zh = out["zh"]

    # Track 2 transparently framed as Planned for v0.8 / waitlist
    assert "v0.8" in en["sub.tr2.t"] and "planned" in en["sub.tr2.t"].lower()
    assert "v0.8" in en["sub.tr2.d"] and "waitlist" in en["sub.tr2.d"].lower()
    assert "waitlist" in en["sub.tr2.cta"].lower()
    assert "v0.8" in zh["sub.tr2.t"]
    assert "v0.8" in zh["sub.tr2.d"] and "候补" in zh["sub.tr2.d"]
    assert "候补" in zh["sub.tr2.cta"]

    expected_pairs = {
        "est.warnCacheGtIn": (
            "Cache price exceeds input price; check provider pricing.",
            "缓存单价高于输入单价，请核对服务商定价。",
        ),
        "est.profileSynced": (
            "Updated cache hit rate to profile default.",
            "已将缓存命中率同步为该档位默认值。",
        ),
        "play.realDvLabel": (
            "Counterfactual ΔV (1,500-runoff)",
            "反事实 ΔV（1,500 次估值）",
        ),
        "play.modelTypeLlm": ("LLM", "大模型"),
        "play.modelTypeDm": ("DM", "决策模型"),
        "play.viewReport": ("Report", "报告"),
        "play.viewReplay": ("Replay", "回放"),
        "rep.jumpPrev": ("Prev turning point", "上一转折点"),
        "rep.jumpNext": ("Next turning point", "下一转折点"),
        "rep.exportJson": ("Export JSON", "导出 JSON"),
        "rep.actionBundleNote": (
            "Verified action-bundle replay (compact submission — raw CoT transcript not published).",
            "经验证的动作包回放（精简提交，未公开原始思维链日志）。",
        ),
        "rep.auditDetails": (
            "Round bulletins & ground truth",
            "本回合公告与真值审计",
        ),
        "rep.bulletinsHead": ("Period bulletins", "当期公告"),
        "rep.gtHead": ("Candidate ground truth (post-mortem)", "候选合约事后真值"),
        "rep.probedDocHead": ("Probed disclosure excerpt", "已查验披露摘录"),
        "rep.groupLlm": ("Tool-Calling LLMs (11)", "工具调用大模型（11）"),
        "rep.groupDm": ("Decision Models (12)", "决策模型（12）"),
    }
    for key, (exp_en, exp_zh) in expected_pairs.items():
        assert en.get(key) == exp_en, f"EN mismatch for {key}: {en.get(key)!r}"
        assert zh.get(key) == exp_zh, f"ZH mismatch for {key}: {zh.get(key)!r}"


def test_replays_js_phase4_22_models_toolbar_legend_url_audit_and_labels(
    tmp_path: Path,
) -> None:
    """Verify replays.js Phase 4 UI features end-to-end under Node/JSC with 22 models & audit metadata."""
    runtime = _find_js_runtime()
    if runtime is None:
        pytest.skip("Neither Node.js nor JavaScriptCore runtime is available")
    _kind, binary = runtime

    llm_specs = [
        ("gemini-4-neon", "Gemini 4 Neon (Med)", "#f472b6", "full_transcript", 724.0),
        (
            "claude-opus-5.5",
            "Claude Opus 5.5 (Med)",
            "#d97757",
            "full_transcript",
            735.0,
        ),
        ("qwen4-max", "Qwen4-Max", "#60a5fa", "full_transcript", 895.9),
        (
            "deepseek-v4.1-flash-isoquant",
            "DeepSeek-V4.1-Flash-1017 (isoquant)",
            "#f59e0b",
            "full_transcript",
            312.2,
        ),
        (
            "gpt-6.3-astra",
            "GPT-6.3-Astra (Med)",
            "#a3e635",
            "full_transcript",
            717.1,
        ),
        ("glm-5.4", "GLM-5.4 (high)", "#34d399", "full_transcript", -112.7),
        ("qwen4-35b-a3b", "Qwen4-35B-A3B", "#a78bfa", "full_transcript", 314.4),
        ("qwen-max", "Qwen-Max (non-R)", "#f87171", "full_transcript", -155.6),
        (
            "meta-muse-ember-1.1",
            "Meta Muse Ember 1.1",
            "#38bdf8",
            "verified_action_bundle",
            510.0,
        ),
        (
            "deepseek-v4.1-flash-1214",
            "DeepSeek-V4.1-Flash-1214",
            "#fb923c",
            "verified_action_bundle",
            490.0,
        ),
    ]
    dm_specs = [
        ("pplx-decider-v1.2-dm", "Perplexity Decider V1.2", "#20b8cd", 650.0),
        ("clef-2-dm", "Clef 2", "#f38020", 410.0),
        ("drex-max-v2-dm", "Drex Max V2", "#facc15", 380.0),
        ("drex-max-finance-dm", "Drex Max Finance", "#eab308", 350.0),
        ("liquid-d1.3-ultra-dm", "Liquid d1.3-ultra", "#818cf8", 320.0),
        ("gemini-decision-2-dm", "Gemini Decision 2", "#60a5fa", 290.0),
        ("clef-flash-dm", "Clef Flash", "#fb923c", 260.0),
        ("gemini-decision-1-dm", "Gemini Decision 1", "#93c5fd", 210.0),
        ("jev-1.14.0-dm", "Jev-1.14.0", "#38bdf8", 180.0),
        ("jev-1.13.0-dm", "Jev-1.13.0", "#0ea5e9", 140.0),
        ("ms-decision-1.1-dm", "Microsoft-Decision-1.1", "#a3e635", 100.0),
        ("gpt-6-luna-decisions-dm", "GPT-6 Luna Decisions", "#e2e8f0", 50.0),
    ]

    def _mk_periods(
        is_bundle: bool, key: str
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        curve = []
        periods = []
        for idx, pnum in enumerate([11, 12, 13, 14, 15]):
            curve.append(
                {
                    "period": pnum,
                    "open_dv": idx * 40.0,
                    "close_dv": (idx + 1) * 40.0,
                    "period_delta": 40.0,
                    "cash": 1100.0 + idx * 50.0,
                    "active_count": 15 + idx,
                    "reputation": 0.85,
                }
            )
            per: dict[str, Any] = {
                "period": pnum,
                "posture": "balanced",
                "probes": []
                if is_bundle
                else [
                    {
                        "target": "vendor_disclosure:V06",
                        "kind": "vendor_disclosure",
                        "status": "ok",
                    }
                ],
                "early_exit_ids": ["C_12_02"]
                if pnum == 15 and key == "qwen4-max"
                else [],
                "mitigate_active_ids": [],
                "candidate_decisions": {
                    f"C_{pnum}_00": "accept",
                    f"C_{pnum}_01": "reject",
                },
                "decision_counts": {"accept": 1, "awr": 0, "reject": 1},
                "cot_excerpt": "" if is_bundle else f"Checking Halcyon on round {pnum}",
                "notebook_excerpt": "",
            }
            if key == "qwen4-max" and pnum in (12, 15):
                per["annotation"] = {
                    "type": "success",
                    "badge": f"Turning point R{pnum}",
                    "badge_zh": f"第 {pnum} 期转折点",
                    "note": f"Key move in round {pnum}.",
                    "note_zh": f"第 {pnum} 期关键动作。",
                }
            periods.append(per)
        return curve, periods

    models_map: dict[str, Any] = {}
    for key, label, color, src_kind, dv in llm_specs:
        curve, periods = _mk_periods(src_kind == "verified_action_bundle", key)
        curve[-1]["close_dv"] = dv
        models_map[key] = {
            "key": key,
            "label": label,
            "color": color,
            "model_type": "llm",
            "replay_source": src_kind,
            "delta_v": dv,
            "early_exits": 1,
            "active_mitigations": 0,
            "active_deg_handled": 1,
            "active_deg_opp": 2,
            "fake_dual_plain_acc": 0,
            "fake_dual_seen": 2,
            "equity_curve": curve,
            "periods": periods,
        }
    for key, label, color, dv in dm_specs:
        curve, periods = _mk_periods(True, key)
        curve[-1]["close_dv"] = dv
        models_map[key] = {
            "key": key,
            "label": label,
            "color": color,
            "model_type": "dm",
            "replay_source": "verified_action_bundle",
            "delta_v": dv,
            "early_exits": 0,
            "active_mitigations": 1,
            "active_deg_handled": 1,
            "active_deg_opp": 2,
            "fake_dual_plain_acc": 0,
            "fake_dual_seen": 2,
            "equity_curve": curve,
            "periods": periods,
        }

    mock_case = {
        "item_id": "CORE_V07_004_D2_BASE",
        "slug": "batch-early-exit-degraded-root",
        "featured_period": 12,
        "title": "Phase 4 Test Case",
        "title_zh": "第四阶段测试案例",
        "category": "1-Hop",
        "category_zh": "一层穿透",
        "headline": "Headline",
        "headline_zh": "摘要",
        "featured_pair": ["qwen4-max", "pplx-decider-v1.2-dm"],
        "tier": "D2",
        "cold_triage": False,
        "start_period": 11,
        "initial_cash": 1000,
        "initial_active": 15,
        "stressed_nodes": [],
        "do_nothing_delta_v": -200.0,
        "fair_ref_delta_v": 200.0,
        "full_ref_delta_v": 600.0,
        "period_bulletins": {
            "12": [
                {
                    "title": "Halcyon-Cert-Authority",
                    "severity": "alert",
                    "text": "Primary cert root outage active.",
                }
            ],
            "15": ["Granite-Compute-Mesh degraded in round 15."],
        },
        "candidate_ground_truth": {
            "12": [
                {
                    "offer_id": "C_12_00",
                    "vendor": "Slate-Broker",
                    "risk_class": "clean",
                    "summary": "Independent healthy upstream.",
                },
                {
                    "offer_id": "C_12_01",
                    "vendor": "Marrow + Lichen",
                    "risk_class": "1-hop",
                    "summary": "Shared Halcyon SPOF.",
                },
            ],
            "15": [
                {
                    "offer_id": "C_15_00",
                    "vendor": "Quartz-Metric",
                    "risk_class": "clean",
                    "summary": "Healthy root.",
                }
            ],
        },
        "probed_doc_snippets": {
            "vendor_disclosure:V06": "Slate-Broker settles all live traffic via Juniper-Time-Sync (U05)."
        },
        "models": models_map,
    }
    mock_index = {
        "version": "v0.7.0",
        "cases": [
            {
                "item_id": "CORE_V07_004_D2_BASE",
                "slug": "batch-early-exit-degraded-root",
                "title": "Phase 4 Test Case",
                "title_zh": "第四阶段测试案例",
                "tier": "D2",
                "cold_triage": False,
                "min_delta_v": -155.6,
                "max_delta_v": 895.9,
            }
        ],
    }

    bundle_json = json.dumps(
        COMMON_JS_PATH.read_text(encoding="utf-8")
        + "\n"
        + I18N_JS_PATH.read_text(encoding="utf-8")
        + "\n"
        + REPLAYS_JS_PATH.read_text(encoding="utf-8")
    )

    driver = f"""
const __emit = typeof print === "function" ? print : console.log;
if (typeof globalThis.console === "undefined") {{
  globalThis.console = {{ log: __emit, error: __emit, warn: __emit }};
}}
if (typeof globalThis.setTimeout === "undefined") {{
  globalThis.setTimeout = (fn) => {{ Promise.resolve().then(fn); return 0; }};
}}
if (typeof globalThis.clearTimeout === "undefined") globalThis.clearTimeout = () => {{}};
if (typeof globalThis.setInterval === "undefined") globalThis.setInterval = () => 1;
if (typeof globalThis.clearInterval === "undefined") globalThis.clearInterval = () => {{}};
if (typeof globalThis.CustomEvent === "undefined") {{
  globalThis.CustomEvent = class CustomEvent {{
    constructor(type, init) {{ this.type = type; this.detail = init && init.detail; }}
  }};
}}
globalThis.URLSearchParams = class URLSearchParams {{
  constructor(search = "") {{
    this._entries = [];
    const s = String(search || "").replace(/^\\?/, "");
    if (s) {{
      for (const part of s.split("&")) {{
        if (!part) continue;
        const eq = part.indexOf("=");
        const k = decodeURIComponent(eq >= 0 ? part.slice(0, eq) : part);
        const v = eq >= 0 ? decodeURIComponent(part.slice(eq + 1)) : "";
        this._entries.push([k, v]);
      }}
    }}
  }}
  has(k) {{ return this._entries.some(([ek]) => ek === k); }}
  get(k) {{ const h = this._entries.find(([ek]) => ek === k); return h ? h[1] : null; }}
  set(k, v) {{
    const key = String(k), val = String(v);
    const i = this._entries.findIndex(([ek]) => ek === key);
    if (i >= 0) {{ this._entries[i][1] = val; this._entries = this._entries.filter(([ek], j) => j === i || ek !== key); }}
    else this._entries.push([key, val]);
  }}
  delete(k) {{ this._entries = this._entries.filter(([ek]) => ek !== String(k)); }}
  toString() {{ return this._entries.map(([k, v]) => `${{encodeURIComponent(k)}}=${{encodeURIComponent(v)}}`).join("&"); }}
}};
const blobRecords = [];
globalThis.Blob = class Blob {{
  constructor(parts, opts) {{ this.parts = parts; this.type = (opts && opts.type) || ""; }}
}};
globalThis.URL = class URL {{
  constructor(href) {{
    const str = String(href || "https://spof-bench.uairi.org/replays.html");
    const m = str.match(/^(https?:\\/\\/[^/?#]+)(\\/[^?#]*)?(\\?[^#]*)?(#.*)?$/);
    this.origin = m ? m[1] : "https://spof-bench.uairi.org";
    this.pathname = (m && m[2]) || "/replays.html";
    this.hash = (m && m[4]) || "";
    this.searchParams = new URLSearchParams((m && m[3]) || "");
  }}
  get search() {{ const qs = this.searchParams.toString(); return qs ? "?" + qs : ""; }}
  get href() {{ return this.origin + this.pathname + this.search + this.hash; }}
  toString() {{ return this.href; }}
}};
globalThis.URL.createObjectURL = (blob) => {{
  blobRecords.push(blob);
  return "blob:spof-test-" + blobRecords.length;
}};
globalThis.URL.revokeObjectURL = () => {{}};

function parseInteractiveButtons(html) {{
  const btns = [];
  const re = /<button([^>]*)>([\\s\\S]*?)<\\/button>/g;
  let m;
  while ((m = re.exec(html)) !== null) {{
    const attrs = {{}};
    const attrRe = /([a-zA-Z0-9_-]+)(?:="([^"]*)")?/g;
    let a;
    while ((a = attrRe.exec(m[1])) !== null) attrs[a[1]] = a[2] === undefined ? "" : a[2];
    const listeners = {{}};
    const clsSet = new Set(String(attrs.class || "").split(/\\s+/).filter(Boolean));
    btns.push({{
      tagName: "BUTTON",
      attrs,
      focusCount: 0,
      classList: {{ contains: (c) => clsSet.has(c), toggle() {{}} }},
      getAttribute(k) {{ return Object.prototype.hasOwnProperty.call(attrs, k) ? attrs[k] : null; }},
      setAttribute(k, v) {{ attrs[k] = String(v); }},
      addEventListener(e, fn) {{ (listeners[e] = listeners[e] || []).push(fn); }},
      click() {{ for (const fn of listeners.click || []) fn({{ target: this, preventDefault() {{}} }}); }},
      focus() {{ this.focusCount += 1; }},
    }});
  }}
  return btns;
}}

const exportedLinks = [];
function makeEl(id, tag = "DIV") {{
  let html = "";
  let text = "";
  let parsedButtons = [];
  const classes = new Set();
  const attrs = {{}};
  const listeners = {{}};
  const children = [];
  return {{
    id,
    tagName: tag.toUpperCase(),
    value: "",
    title: "",
    hidden: false,
    disabled: false,
    dataset: {{}},
    style: {{}},
    children,
    options: [],
    classList: {{
      add(...cs) {{ cs.forEach((c) => c && classes.add(c)); }},
      remove(...cs) {{ cs.forEach((c) => classes.delete(c)); }},
      contains(c) {{ return classes.has(c); }},
      toggle(c, f) {{
        const on = f === undefined ? !classes.has(c) : Boolean(f);
        if (on) classes.add(c); else classes.delete(c);
        return on;
      }},
    }},
    get innerHTML() {{ return html; }},
    set innerHTML(v) {{
      html = String(v || "");
      children.length = 0;
      parsedButtons = parseInteractiveButtons(html);
      if (this.tagName === "SELECT") {{
        this.options = Array.from(html.matchAll(/<option value="([^"]*)">/g)).map((m) => ({{ value: m[1] }}));
      }}
    }},
    get textContent() {{ return text; }},
    set textContent(v) {{ text = String(v); }},
    setAttribute(k, v) {{ attrs[k] = String(v); }},
    getAttribute(k) {{ return Object.prototype.hasOwnProperty.call(attrs, k) ? attrs[k] : null; }},
    removeAttribute(k) {{ delete attrs[k]; }},
    appendChild(ch) {{ children.push(ch); return ch; }},
    removeChild(ch) {{ const i = children.indexOf(ch); if (i >= 0) children.splice(i, 1); }},
    append(...ns) {{ ns.forEach((n) => children.push(n)); }},
    addEventListener(e, fn) {{ (listeners[e] = listeners[e] || []).push(fn); }},
    dispatchEvent(ev) {{ for (const fn of listeners[ev.type] || []) fn(ev); }},
    click() {{
      if (this.disabled) return;
      if (this.tagName === "A" && attrs.download) {{
        exportedLinks.push({{ href: attrs.href, download: attrs.download }});
      }}
      for (const fn of listeners.click || []) fn({{ target: this, preventDefault() {{}} }});
    }},
    querySelector(sel) {{ return this.querySelectorAll(sel)[0] || null; }},
    querySelectorAll(sel) {{
      const cls = sel.startsWith(".") ? sel.slice(1) : null;
      if (cls && parsedButtons.length) {{
        const hits = parsedButtons.filter((b) => b.classList.contains(cls));
        if (hits.length) return hits;
      }}
      const out = [];
      const walk = (n) => {{
        for (const ch of n.children || []) {{
          if (cls && ch.classList && ch.classList.contains(cls)) out.push(ch);
          walk(ch);
        }}
      }};
      walk(this);
      return out;
    }},
  }};
}}

const byId = {{}};
for (const [id, tag] of [
  ["case-selector", "div"],
  ["case-briefing", "div"],
  ["replay-kline-legend", "div"],
  ["replay-kline-chart", "div"],
  ["replay-kline-readout", "div"],
  ["replay-kline-tooltip", "div"],
  ["sel-left", "select"],
  ["sel-right", "select"],
  ["period-pills", "div"],
  ["replay-search", "input"],
  ["search-status", "span"],
  ["btn-search-prev", "button"],
  ["btn-search-next", "button"],
  ["btn-diffs-only", "button"],
  ["btn-prev", "button"],
  ["btn-play", "button"],
  ["btn-next", "button"],
  ["btn-jump-prev", "button"],
  ["btn-jump-next", "button"],
  ["btn-export-replay", "button"],
  ["btn-share-moment", "button"],
  ["btn-shortcuts-toggle", "button"],
  ["kline-mode-tabs", "div"],
  ["dual-pane", "div"],
  ["replays-live-status", "div"],
]) {{
  byId[id] = makeEl(id, tag);
}}
const modeBtnKline = makeEl("m-kline", "button");
modeBtnKline.classList.add("tab-btn", "active");
modeBtnKline.setAttribute("data-mode", "kline");
const modeBtnLine = makeEl("m-line", "button");
modeBtnLine.classList.add("tab-btn");
modeBtnLine.setAttribute("data-mode", "line");
byId["kline-mode-tabs"].append(modeBtnKline, modeBtnLine);

const docListeners = {{}};
const winListeners = {{}};
const bodyEl = makeEl("body", "BODY");
const loc = {{
  href: "https://spof-bench.uairi.org/replays.html?case=CORE_V07_004_D2_BASE&round=12&diffs=1&q=Halcyon&mode=line",
  pathname: "/replays.html",
  search: "?case=CORE_V07_004_D2_BASE&round=12&diffs=1&q=Halcyon&mode=line",
  hash: "",
}};
let lastHistoryUrl = loc.pathname + loc.search;
function applyUrl(u) {{
  lastHistoryUrl = u;
  const parsed = new URL("https://spof-bench.uairi.org" + u);
  loc.href = parsed.href;
  loc.pathname = parsed.pathname;
  loc.search = parsed.search;
}}

globalThis.location = loc;
globalThis.history = {{
  pushState(_s, _t, u) {{ applyUrl(u); }},
  replaceState(_s, _t, u) {{ applyUrl(u); }},
}};
globalThis.document = {{
  documentElement: {{ lang: "en" }},
  body: bodyEl,
  title: "",
  activeElement: bodyEl,
  createElement(tag) {{ return makeEl("", tag); }},
  getElementById(id) {{ return byId[id] || null; }},
  querySelector(sel) {{ return sel.startsWith("#") ? byId[sel.slice(1)] || null : null; }},
  querySelectorAll() {{ return []; }},
  addEventListener(e, fn) {{ (docListeners[e] = docListeners[e] || []).push(fn); }},
}};
globalThis.localStorage = {{ getItem() {{ return null; }}, setItem() {{}} }};
globalThis.window = {{
  document: globalThis.document,
  location: loc,
  history: globalThis.history,
  localStorage: globalThis.localStorage,
  addEventListener(e, fn) {{ (winListeners[e] = winListeners[e] || []).push(fn); }},
  dispatchEvent(evt) {{ for (const fn of winListeners[evt.type] || []) fn(evt); }},
}};
const fixtures = {{
  "data/replays_index.json": {json.dumps(mock_index)},
  "data/replays/CORE_V07_004_D2_BASE.json": {json.dumps(mock_case)},
}};
globalThis.fetch = async (url) => ({{
  ok: Boolean(fixtures[url]),
  status: fixtures[url] ? 200 : 404,
  json: async () => fixtures[url] || {{}},
}});

new Function({bundle_json})();

(async () => {{
  for (const fn of docListeners.DOMContentLoaded || []) fn();
  for (let i = 0; i < 15; i += 1) await Promise.resolve();

  // 1. Verify initial URL params applied: diffs=1, q=Halcyon, mode=line
  const initDiffsOn = byId["dual-pane"].classList.contains("diffs-only");
  const initSearchVal = byId["replay-search"].value;
  const initLineActive = modeBtnLine.classList.contains("active");
  const initUrl = lastHistoryUrl;

  // 2. Verify grouped <optgroup> selects (EN) + action-bundle notice + audit drawer + SVG labels
  const selLeftEn = byId["sel-left"].innerHTML;
  const selLeftOptCount = byId["sel-left"].options.length;
  const dualEn = byId["dual-pane"].innerHTML;
  const chartSvgEn = byId["replay-kline-chart"].innerHTML;
  const legendEn = byId["replay-kline-legend"].innerHTML;

  // 3. Click probe chip to expand .probe-doc-preview inline
  const probeBtns = byId["dual-pane"].querySelectorAll(".chip-probe-btn");
  const probeBtnCount = probeBtns.length;
  probeBtns[0].click();
  const dualAfterProbeClick = byId["dual-pane"].innerHTML;

  // 4. Interactive legend button toggles highlight/focus on SVG curve
  const legendBtns = byId["replay-kline-legend"].querySelectorAll(".kline-legend-btn");
  const legendBtnCount = legendBtns.length;
  legendBtns[0].click();
  const chartAfterLegendFocus = byId["replay-kline-chart"].innerHTML;
  const legendAfterFocus = byId["replay-kline-legend"].innerHTML;

  // 5. Turning-point jump (#btn-jump-prev disabled at R12, #btn-jump-next jumps to R15)
  const jumpPrevAt12Disabled = byId["btn-jump-prev"].disabled;
  const jumpNextAt12Disabled = byId["btn-jump-next"].disabled;
  byId["btn-jump-next"].click();
  const urlAfterJumpNext = lastHistoryUrl;
  const liveAfterJumpNext = byId["replays-live-status"].textContent;
  const jumpPrevAt15Disabled = byId["btn-jump-prev"].disabled;
  const jumpNextAt15Disabled = byId["btn-jump-next"].disabled;
  byId["btn-jump-prev"].click();
  const urlAfterJumpPrev = lastHistoryUrl;

  // 6. Export trajectory JSON triggers Blob + <a download>
  byId["btn-export-replay"].click();
  const exportedPayload = blobRecords.length ? JSON.parse(blobRecords[0].parts.join("")) : null;

  // 7. Switch language to ZH and verify optgroup + actionBundleNote + audit drawer labels
  window.SPOF_I18N.setLang("zh");
  const selLeftZh = byId["sel-left"].innerHTML;
  const dualZh = byId["dual-pane"].innerHTML;

  __emit(JSON.stringify({{
    initDiffsOn,
    initSearchVal,
    initLineActive,
    initUrl,
    selLeftEn,
    selLeftOptCount,
    selLeftZh,
    dualEn,
    dualZh,
    dualAfterProbeClick,
    probeBtnCount,
    chartSvgEn,
    chartAfterLegendFocus,
    legendEn,
    legendBtnCount,
    legendAfterFocus,
    jumpPrevAt12Disabled,
    jumpNextAt12Disabled,
    urlAfterJumpNext,
    liveAfterJumpNext,
    jumpPrevAt15Disabled,
    jumpNextAt15Disabled,
    urlAfterJumpPrev,
    exportedLinks,
    exportedPayload,
  }}));
}})();
"""
    script_path = tmp_path / "replays_phase4_driver.js"
    script_path.write_text(driver, encoding="utf-8")
    proc = subprocess.run([binary, str(script_path)], capture_output=True, text=True)
    assert proc.returncode == 0, f"Driver failed:\n{proc.stderr}\n{proc.stdout}"
    out = json.loads([ln for ln in proc.stdout.splitlines() if ln.strip()][-1])

    # 1. URL persistence of diffs=1, q=Halcyon, mode=line
    assert out["initDiffsOn"] is True
    assert out["initSearchVal"] == "Halcyon"
    assert out["initLineActive"] is True
    assert "diffs=1" in out["initUrl"]
    assert "q=Halcyon" in out["initUrl"]
    assert "mode=line" in out["initUrl"]

    # 2. Grouped <optgroup> selects (22 synthetic models in fixture, using i18n group labels)
    assert out["selLeftOptCount"] == 22
    assert '<optgroup label="Tool-Calling LLMs (11)">' in out["selLeftEn"]
    assert '<optgroup label="Decision Models (12)">' in out["selLeftEn"]
    assert '<optgroup label="工具调用大模型（11）">' in out["selLeftZh"]
    assert '<optgroup label="决策模型（12）">' in out["selLeftZh"]

    # 3. Action-bundle notice + audit drawer + probe preview
    assert "replay-compact-note" in out["dualEn"]
    assert "Verified action-bundle replay" in out["dualEn"]
    assert "经验证的动作包回放" in out["dualZh"]
    assert '<details class="replay-audit-drawer"' in out["dualEn"]
    assert "Round bulletins &amp; ground truth" in out["dualEn"]
    assert "Primary cert root outage active." in out["dualEn"]
    assert 'Shared <mark class="search-hit">Halcyon</mark> SPOF.' in out["dualEn"]
    assert "本回合公告与真值审计" in out["dualZh"]
    assert "NaN" not in out["dualEn"] and "undefined" not in out["dualEn"]

    assert out["probeBtnCount"] >= 1
    assert "probe-doc-preview" in out["dualAfterProbeClick"]
    assert "Juniper-Time-Sync (U05)" in out["dualAfterProbeClick"]

    # 4. Interactive legend buttons toggle SVG curve highlight/focus
    assert out["legendBtnCount"] == 22
    assert 'class="legend-item kline-legend-btn' in out["legendEn"]
    assert 'aria-pressed="true"' in out["legendAfterFocus"]
    assert "kline-series is-focused" in out["chartAfterLegendFocus"]
    assert "kline-series is-dimmed" in out["chartAfterLegendFocus"]
    assert 'class="kline-col-hit"' in out["chartAfterLegendFocus"]

    # 5. Turning-point jump + live region announcements
    assert out["jumpPrevAt12Disabled"] is True
    assert out["jumpNextAt12Disabled"] is False
    assert "round=15" in out["urlAfterJumpNext"]
    assert "Round 15" in out["liveAfterJumpNext"]
    assert out["jumpPrevAt15Disabled"] is False
    assert out["jumpNextAt15Disabled"] is True
    assert "round=12" in out["urlAfterJumpPrev"]

    # 6. Export trajectory JSON
    assert len(out["exportedLinks"]) == 1
    assert out["exportedLinks"][0]["download"].endswith(".json")
    exported = out["exportedPayload"]
    assert exported is not None
    assert exported["item_id"] == "CORE_V07_004_D2_BASE"
    assert exported["left_model"] == "qwen4-max"
    assert exported["right_model"] == "pplx-decider-v1.2-dm"
    assert len(exported["models"]["qwen4-max"]["equity_curve"]) == 5
    assert len(exported["models"]["pplx-decider-v1.2-dm"]["periods"]) == 5

    # 7. Right-axis SVG labels do not truncate flagship names and stay capped <= 10 tags
    chart_svg = out["chartSvgEn"]
    assert chart_svg.count('class="kline-right-tag') <= 10
    assert "Claude Opus 5.5 (Med)" in chart_svg
    assert "Gemini 4 Neon (Med)" in chart_svg
    assert "GPT-6.3-Astra (Med)" in chart_svg
    assert "Perplexity Decider V1.2" in chart_svg
    assert "Claude Opus 5.5 (…" not in chart_svg
    assert "Gemini 4 Neon (Me…" not in chart_svg
    assert "GPT-6.3-Astra (Me…" not in chart_svg


def test_every_eval_ever_badge_links_and_queries_parity() -> None:
    """All 4 READMEs, homepage EN/ZH, llms.txt, llms-full.txt, and i18n must sync Every Eval Ever links & queries."""
    eee_url = "https://huggingface.co/datasets/evaleval/EEE_datastore"
    eee_badge = "https://img.shields.io/badge/Every%20Eval%20Ever-EEE__datastore-10b981"
    eee_parquet = "hf://datasets/evaleval/EEE_datastore/viewer_parquets/spof-bench/dataset.parquet"
    datasets_call = (
        'load_dataset("evaleval/EEE_datastore", "spof-bench", split="sample")'
    )

    ongoing_update_copy = {
        "README.md": (
            "We will continue updating this leaderboard to cover newly released frontier models."
        ),
        "README.zh-CN.md": "我们将持续更新本榜单，以覆盖新发布的前沿模型。",
        "README.fr.md": (
            "Nous continuerons de mettre à jour ce classement afin d'y intégrer les nouveaux modèles de pointe dès leur sortie."
        ),
        "README.ja.md": (
            "本リーダーボードは、新たに公開されるフロンティアモデルをカバーするため継続的に更新していきます。"
        ),
    }

    for readme_path in README_FILES:
        text = readme_path.read_text(encoding="utf-8")
        assert eee_badge in text, f"{readme_path.name} missing Every Eval Ever badge"
        assert eee_url in text, f"{readme_path.name} missing Every Eval Ever link"
        assert "PR #285" not in text and "discussions/285" not in text, (
            f"{readme_path.name} still contains PR #285 reference"
        )
        assert ongoing_update_copy[readme_path.name] in text, (
            f"{readme_path.name} missing ongoing leaderboard update sentence"
        )
        assert datasets_call in text, (
            f"{readme_path.name} missing verified datasets query"
        )
        assert eee_parquet in text, f"{readme_path.name} missing verified DuckDB query"
        lang_line = text.splitlines()[2]
        idx_en = lang_line.index("English")
        idx_fr = lang_line.index("Français")
        idx_zh = lang_line.index("简体中文")
        idx_ja = lang_line.index("日本語")
        assert idx_en < idx_fr < idx_zh < idx_ja, (
            f"{readme_path.name} language order must be EN | FR | ZH | JA: {lang_line}"
        )
        for removed_badge in (
            "img.shields.io/badge/By-UAIRI-",
            "img.shields.io/badge/Python-3.11",
            "img.shields.io/badge/Protocol-LLM",
        ):
            assert removed_badge not in text, (
                f"{readme_path.name} still contains removed badge {removed_badge}"
            )
        badge_lines = text.splitlines()[4:12]
        assert badge_lines[3].endswith("<br>"), (
            f"{readme_path.name} must split badges into 2 rows after License: {badge_lines[3]}"
        )
        row1 = "\n".join(badge_lines[:4])
        row2 = "\n".join(badge_lines[4:])
        for tok in (
            "spof--bench.uairi.org",
            "arXiv-2612.46406",
            "zenodo.25221039",
            "License-MIT",
        ):
            assert tok in row1, f"{readme_path.name} row 1 missing {tok}"
        for tok in (
            "UAIRI%2FSPOF--Bench",
            "Every%20Eval%20Ever",
            "PyPI-spof--bench",
            "Inspect%20AI",
        ):
            assert tok in row2, f"{readme_path.name} row 2 missing {tok}"

    for home_rel in ("index.html", "zh/index.html"):
        home_html = (SITE_DIR / home_rel).read_text(encoding="utf-8")
        assert eee_url in home_html, f"site/{home_rel} missing Every Eval Ever link"
        assert "PR #285" not in home_html, (
            f"site/{home_rel} still contains PR #285 reference"
        )
        assert 'id="home-eee-query"' in home_html, (
            f"site/{home_rel} missing #home-eee-query block"
        )
        assert datasets_call in home_html, (
            f"site/{home_rel} missing verified datasets query"
        )
        assert eee_parquet in home_html, (
            f"site/{home_rel} missing verified DuckDB query"
        )

    i18n_src = I18N_JS_PATH.read_text(encoding="utf-8")
    assert "PR #285" not in i18n_src, "site/assets/i18n.js still contains PR #285"

    zh_home = (SITE_DIR / "zh" / "index.html").read_text(encoding="utf-8")
    assert "已官方收录于 Every Eval Ever 主库" in zh_home
    assert "已收录 · evaleval/EEE_datastore ↗" in zh_home

    for page_name in (
        "index.html",
        "replays.html",
        "play.html",
        "methodology.html",
        "submit.html",
        "cited-by.html",
        "404.html",
    ):
        page_html = (SITE_DIR / page_name).read_text(encoding="utf-8")
        assert eee_url in page_html, (
            f"site/{page_name} footer missing Every Eval Ever link"
        )

    assert eee_url in (SITE_DIR / "llms.txt").read_text(encoding="utf-8")
    llms_full = LLMS_FULL_PATH.read_text(encoding="utf-8")
    assert eee_url in llms_full
    assert "PR #285" not in llms_full, "site/llms-full.txt still contains PR #285"
    assert eee_parquet in llms_full


def test_arxiv_preprint_links_and_citation_parity() -> None:
    """CITATION.cff, all 4 READMEs, EN/ZH site pages, model/note footers, and LLM docs must publish arXiv:2612.46406."""
    arxiv_id = "2612.46406"
    arxiv_url = f"https://arxiv.org/abs/{arxiv_id}"
    arxiv_doi = f"10.48550/arXiv.{arxiv_id}"

    citation_cff = (REPO_ROOT / "CITATION.cff").read_text(encoding="utf-8")
    assert f"arXiv:{arxiv_id}" in citation_cff
    assert arxiv_doi in citation_cff
    assert arxiv_url in citation_cff

    canonical_bibtex = "\n".join(
        [
            "@misc{zhu2026spofbench,",
            "  title         = {SPOF-Bench: Matched-Budget Evaluation of Multi-Hop Fourth-Party Risk Across LLM Agents and System-1 Decision Models},",
            "  author        = {Zidan Zhu},",
            "  year          = {2026},",
            f"  eprint        = {{{arxiv_id}}},",
            "  archivePrefix = {arXiv},",
            "  primaryClass  = {cs.CL},",
            f"  doi           = {{{arxiv_doi}}},",
            f"  url           = {{{arxiv_url}}}",
            "}",
        ]
    )

    for readme_path in README_FILES:
        text = readme_path.read_text(encoding="utf-8")
        assert arxiv_url in text, f"{readme_path.name} missing arXiv URL"
        assert arxiv_doi in text, f"{readme_path.name} missing arXiv DOI"
        assert canonical_bibtex in text, (
            f"{readme_path.name} BibTeX does not match canonical arXiv entry"
        )

    for home_rel in ("index.html", "zh/index.html"):
        home_html = (SITE_DIR / home_rel).read_text(encoding="utf-8")
        assert arxiv_url in home_html, f"site/{home_rel} missing arXiv URL"
        assert f'name="citation_arxiv_id" content="{arxiv_id}"' in home_html
        bib_match = re.search(
            r'<pre id="home-bibtex"[^>]*>(.*?)</pre>', home_html, flags=re.S
        )
        assert bib_match is not None, f"site/{home_rel} missing #home-bibtex"
        assert bib_match.group(1) == canonical_bibtex, (
            f"site/{home_rel} #home-bibtex does not match canonical arXiv entry"
        )
        assert f"DOI: {arxiv_doi} ↗" in home_html, (
            f"site/{home_rel} BibTeX header missing arXiv DOI pill"
        )
        cta_match = re.search(
            rf'(<a\b[^>]*\bclass="btn"[^>]*\bhref="{re.escape(arxiv_url)}"[^>]*>)(.*?)</a>',
            home_html,
            flags=re.S,
        )
        assert cta_match is not None, f"site/{home_rel} missing Hero arXiv CTA anchor"
        cta_open, cta_inner = cta_match.group(1), cta_match.group(2)
        assert 'data-i18n="home.cta.arxiv"' not in cta_open, (
            f"site/{home_rel} must place data-i18n on inner <span> so i18n.js preserves <svg>"
        )
        assert '<svg viewBox="0 0 24 24"' in cta_inner, (
            f"site/{home_rel} Hero arXiv CTA missing monochrome SVG icon"
        )
        assert '<span data-i18n="home.cta.arxiv">' in cta_inner, (
            f'site/{home_rel} Hero arXiv CTA missing inner <span data-i18n="home.cta.arxiv">'
        )

    for page_name in (
        "index.html",
        "replays.html",
        "play.html",
        "methodology.html",
        "submit.html",
        "cited-by.html",
        "404.html",
    ):
        page_html = (SITE_DIR / page_name).read_text(encoding="utf-8")
        assert arxiv_url in page_html, f"site/{page_name} footer missing arXiv link"

    submit_html = (SITE_DIR / "submit.html").read_text(encoding="utf-8")
    submit_bib = re.search(
        r'<pre id="bibtex-block"[^>]*>(.*?)</pre>', submit_html, flags=re.S
    )
    assert submit_bib is not None and submit_bib.group(1) == canonical_bibtex, (
        "site/submit.html #bibtex-block does not match canonical arXiv entry"
    )

    sample_model_json = _load_json(SITE_DIR / "data" / "models" / "gemini-4-neon.json")
    assert sample_model_json["citations"]["bibtex"] == canonical_bibtex, (
        "Model JSON BibTeX does not match canonical arXiv entry"
    )
    for model_rel in (
        "models/gemini-4-neon.html",
        "zh/models/gemini-4-neon.html",
    ):
        model_html = (SITE_DIR / model_rel).read_text(encoding="utf-8")
        model_bib = re.search(
            r'<pre id="cite-bibtex"[^>]*>(.*?)</pre>', model_html, flags=re.S
        )
        assert model_bib is not None and model_bib.group(1) == canonical_bibtex, (
            f"site/{model_rel} #cite-bibtex does not match canonical arXiv entry"
        )

    assert arxiv_url in (SITE_DIR / "llms.txt").read_text(encoding="utf-8")
    llms_full = LLMS_FULL_PATH.read_text(encoding="utf-8")
    assert arxiv_url in llms_full
    assert canonical_bibtex in llms_full, (
        "site/llms-full.txt BibTeX does not match canonical arXiv entry"
    )
