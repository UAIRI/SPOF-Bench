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

REPO_ROOT = Path(__file__).resolve().parents[1]
BUILD_SCRIPT = REPO_ROOT / "scripts" / "build_site_data.py"
SITE_DIR = REPO_ROOT / "site"
DATA_DIR = SITE_DIR / "data"
BENCHMARK_DATA_PATH = DATA_DIR / "benchmark_data.json"
LEADERBOARD_JSON_PATH = REPO_ROOT / "results" / "leaderboard_v0.7.json"
REGISTRY_JSON_PATH = REPO_ROOT / "results" / "model_registry.json"
REPLAYS_DATA_PATH = DATA_DIR / "replays_data.json"
REPLAYS_DIR = DATA_DIR / "replays"
I18N_JS_PATH = SITE_DIR / "assets" / "i18n.js"
INDEX_HTML_PATH = SITE_DIR / "index.html"
REPLAYS_HTML_PATH = SITE_DIR / "replays.html"
LLMS_FULL_PATH = SITE_DIR / "llms-full.txt"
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
    n_reasoning = len(reasoning_models)
    assert n_reasoning >= 1
    assert all(float(models[k]["delta_v"]) > 1140.0 for k in reasoning_models)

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

    en_rt4, zh_rt4 = _extract_i18n_values("home.rt4.body")
    assert f"{expected_en_word} reasoning models" in en_rt4.lower()
    assert f"{expected_zh_word}款推理模型" in zh_rt4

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

    i18n_a3 = _extract_i18n_values("rep.a3.body")
    assert len(i18n_a3) == 2, (
        f"Expected EN and ZH rep.a3.body entries, found {len(i18n_a3)}"
    )
    en_a3, zh_a3 = i18n_a3
    assert (
        "highest rate" not in en_a3.lower()
        and "leads on re-checking" not in en_a3.lower()
    )
    assert glm_pct in en_a3 and leader_pct in en_a3
    assert "复查率最高" not in zh_a3
    assert glm_pct in zh_a3 and leader_pct in zh_a3

    html_a3 = _extract_html_i18n_text(REPLAYS_HTML_PATH, "rep.a3.body")
    assert "leads on re-checking" not in html_a3.lower()
    assert "highest rate" not in html_a3.lower()
    assert glm_pct in html_a3 and leader_pct in html_a3

    if glm_rank > 2:
        for text in (glm["summary"], en_a3, html_a3):
            assert "second behind" not in text.lower(), (
                f"GLM-5.4 ranks #{glm_rank}, not #2: {text}"
            )
            assert second_pct in text, (
                f"Expected #2 re-probe rate ({second_pct}) alongside GLM-5.4: {text}"
            )
        for text in (glm["summary_zh"], zh_a3):
            assert second_pct in text, (
                f"Expected #2 re-probe rate ({second_pct}) in ZH copy: {text}"
            )


def test_cold_takeover_leader_copy_matches_metrics() -> None:
    """Site copy must credit the actual Cold Takeover leader and list all positive Cold Takeover models."""
    bench = _load_json(BENCHMARK_DATA_PATH)
    all_models = bench["v07_models"]
    overall_leader = max(all_models, key=lambda m: float(m["base_delta_v"]))
    cold_leader = max(all_models, key=lambda m: float(m["cold_triage_delta_v"]))
    positive_cold = [m for m in all_models if float(m["cold_triage_delta_v"]) > 0.0]

    cold_leader_short = cold_leader["label"].split(" (")[0]
    cold_leader_val = f"+${float(cold_leader['cold_triage_delta_v']):.1f}k"

    en_a0, zh_a0 = _extract_i18n_values("rep.a0.body")
    html_a0 = _extract_html_i18n_text(REPLAYS_HTML_PATH, "rep.a0.body")
    if cold_leader["key"] != overall_leader["key"]:
        for text in (en_a0, zh_a0, html_a0):
            assert cold_leader_short in text and cold_leader_val in text, (
                f"rep.a0.body must credit Cold Takeover leader {cold_leader_short} ({cold_leader_val}): {text}"
            )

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

    # Full-Context ablation keeps 11 Full-Context DMs led in active recall by Gemini Decision 1
    assert len(fc_models) == 11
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
    replays_llm_count = len(replays_bundle["replays"][0]["models"])
    replays_html = REPLAYS_HTML_PATH.read_text(encoding="utf-8")
    assert f"{replays_llm_count} tool-calling LLMs" in replays_html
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
        assert f"doi          = {{{concept_doi}}}" in text, (
            f"{readme_path.name} BibTeX missing Zenodo Concept DOI"
        )

    index_html = INDEX_HTML_PATH.read_text(encoding="utf-8")
    submit_html = (SITE_DIR / "submit.html").read_text(encoding="utf-8")
    assert concept_url in index_html
    assert 'data-i18n="home.cta.paperDoi"' in index_html
    assert 'class="placeholder-pill"' not in index_html
    assert f"doi          = {{{concept_doi}}}" in index_html
    assert f"doi          = {{{concept_doi}}}" in submit_html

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

    en_zh_cta = _extract_i18n_values("home.cta.paperDoi")
    assert len(en_zh_cta) == 2, f"Expected EN + ZH home.cta.paperDoi, got {en_zh_cta}"

    assert concept_url in (SITE_DIR / "llms.txt").read_text(encoding="utf-8")
    llms_full = LLMS_FULL_PATH.read_text(encoding="utf-8")
    assert concept_url in llms_full
    assert f"doi          = {{{concept_doi}}}" in llms_full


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
