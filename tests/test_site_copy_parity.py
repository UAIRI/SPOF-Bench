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
REPLAYS_DATA_PATH = DATA_DIR / "replays_data.json"
REPLAYS_DIR = DATA_DIR / "replays"
I18N_JS_PATH = SITE_DIR / "assets" / "i18n.js"
REPLAYS_HTML_PATH = SITE_DIR / "replays.html"
LLMS_FULL_PATH = SITE_DIR / "llms-full.txt"
README_FILES = [
    REPO_ROOT / "README.md",
    REPO_ROOT / "README.zh-CN.md",
    REPO_ROOT / "README.ja.md",
    REPO_ROOT / "README.fr.md",
]


def _load_build_module() -> Any:
    spec = importlib.util.spec_from_file_location("build_site_data_parity", BUILD_SCRIPT)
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


def test_benchmark_data_summaries_match_builder_constants() -> None:
    """Published benchmark_data.json summaries must stay in exact parity with build_site_data.py."""
    mod = _load_build_module()
    bench = _load_json(BENCHMARK_DATA_PATH)
    dm_by_key = {dm["key"]: dm for dm in mod.DECISION_MODEL_RUNS}

    v07_models = bench["v07_models"]
    assert len(v07_models) == len(mod.PROFILES) + len(mod.DECISION_MODEL_RUNS) == 12

    for model in v07_models:
        mkey = model["key"]
        if mkey in mod.PROFILES:
            expected = mod.PROFILES[mkey]
        elif mkey in dm_by_key:
            expected = dm_by_key[mkey]
        else:
            raise AssertionError(f"Unexpected model key in benchmark_data.json: {mkey}")
        assert model["summary"] == expected["summary"], f"{mkey} summary drifted from build_site_data.py"
        assert model["summary_zh"] == expected["summary_zh"], f"{mkey} summary_zh drifted from build_site_data.py"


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
        assert case["headline_zh"] == editorial["headline_zh"], f"{iid} headline_zh drifted"

        split_case = _load_json(REPLAYS_DIR / f"{iid}.json")
        assert split_case["headline"] == editorial["headline"], f"split {iid} headline drifted"
        assert split_case["headline_zh"] == editorial["headline_zh"], f"split {iid} headline_zh drifted"

        for mkey, ann_by_period in editorial.get("annotations", {}).items():
            periods = {p["period"]: p for p in case["models"][mkey]["periods"]}
            split_periods = {p["period"]: p for p in split_case["models"][mkey]["periods"]}
            for pnum, ann_expected in ann_by_period.items():
                assert periods[pnum]["annotation"]["note"] == ann_expected["note"], (
                    f"{iid} {mkey} P{pnum} annotation.note drifted"
                )
                assert periods[pnum]["annotation"]["note_zh"] == ann_expected["note_zh"], (
                    f"{iid} {mkey} P{pnum} annotation.note_zh drifted"
                )
                assert split_periods[pnum]["annotation"]["note"] == ann_expected["note"]
                assert split_periods[pnum]["annotation"]["note_zh"] == ann_expected["note_zh"]


def test_replay_025_copy_matches_actual_episode_scores() -> None:
    """CORE_V07_025_D2_BASE copy must reflect all 6 reasoning models and Gemini 4 Neon leading."""
    replays_bundle = _load_json(REPLAYS_DATA_PATH)
    case = next(r for r in replays_bundle["replays"] if r["item_id"] == "CORE_V07_025_D2_BASE")
    models = case["models"]

    ranked = sorted(models.items(), key=lambda kv: float(kv[1]["delta_v"]), reverse=True)
    leader_key, leader_data = ranked[0]
    assert leader_key == "gemini-4-neon"
    assert abs(float(leader_data["delta_v"]) - 1398.44) < 0.01

    reasoning_models = [k for k in models if k != "qwen-max"]
    assert len(reasoning_models) == 6
    assert all(float(models[k]["delta_v"]) > 1150.0 for k in reasoning_models)

    headline = case["headline"]
    headline_zh = case["headline_zh"]
    assert "four reasoning models" not in headline.lower()
    assert "five reasoning models" not in headline.lower()
    assert "四款推理模型" not in headline_zh
    assert "五款推理模型" not in headline_zh
    assert "six reasoning models" in headline.lower()
    assert "六款推理模型" in headline_zh
    assert "Gemini 4 Neon" in headline and "1,398.44" in headline
    assert "Gemini 4 Neon" in headline_zh and "1,398.44" in headline_zh

    glm_p6 = next(p for p in models["glm-5.4"]["periods"] if p["period"] == 6)
    note = glm_p6["annotation"]["note"]
    note_zh = glm_p6["annotation"]["note_zh"]
    assert "leads all evaluated models" not in note.lower()
    assert "位列全部模型第一" not in note_zh
    assert "Gemini 4 Neon" in note and "1,398.44" in note
    assert "Gemini 4 Neon" in note_zh and "1,398.44" in note_zh


def test_silent_switch_reprobing_leader_copy_matches_metrics() -> None:
    """GLM-5.4 must not be described as leading silent-switch re-probing when Gemini 4 Neon (81.6%) and Claude Opus 5.5 (77.5%) lead it."""
    bench = _load_json(BENCHMARK_DATA_PATH)
    llm_models = [m for m in bench["v07_models"] if not m.get("is_decision_model")]
    reprobe_ranked = sorted(llm_models, key=lambda m: float(m["d3_reprobe_pct"]), reverse=True)
    assert reprobe_ranked[0]["key"] == "gemini-4-neon"
    assert float(reprobe_ranked[0]["d3_reprobe_pct"]) == 81.6
    assert reprobe_ranked[1]["key"] == "claude-opus-5.5"
    assert float(reprobe_ranked[1]["d3_reprobe_pct"]) == 77.5
    assert reprobe_ranked[2]["key"] == "glm-5.4"
    assert float(reprobe_ranked[2]["d3_reprobe_pct"]) == 75.5

    glm = next(m for m in llm_models if m["key"] == "glm-5.4")
    assert "leads on re-probing" not in glm["summary"].lower()
    assert "second behind" not in glm["summary"].lower()
    assert "75.5%" in glm["summary"] and "81.6%" in glm["summary"] and "77.5%" in glm["summary"]
    assert "复查率最高" not in glm["summary_zh"]
    assert "仅次于" not in glm["summary_zh"]
    assert "75.5%" in glm["summary_zh"] and "81.6%" in glm["summary_zh"] and "77.5%" in glm["summary_zh"]

    i18n_a3 = _extract_i18n_values("rep.a3.body")
    assert len(i18n_a3) == 2, f"Expected EN and ZH rep.a3.body entries, found {len(i18n_a3)}"
    en_a3, zh_a3 = i18n_a3
    assert "highest rate" not in en_a3.lower() and "leads on re-checking" not in en_a3.lower()
    assert "second behind" not in en_a3.lower()
    assert "75.5%" in en_a3 and "81.6%" in en_a3 and "77.5%" in en_a3
    assert "复查率最高" not in zh_a3 and "仅次于" not in zh_a3
    assert "75.5%" in zh_a3 and "81.6%" in zh_a3 and "77.5%" in zh_a3

    replays_html = REPLAYS_HTML_PATH.read_text(encoding="utf-8")
    m = re.search(r'data-i18n="rep\.a3\.body">([^<]+)<', replays_html)
    assert m is not None, "Missing data-i18n='rep.a3.body' in site/replays.html"
    html_a3 = m.group(1)
    assert "leads on re-checking" not in html_a3.lower()
    assert "highest rate" not in html_a3.lower()
    assert "second behind" not in html_a3.lower()
    assert "75.5%" in html_a3 and "81.6%" in html_a3 and "77.5%" in html_a3


def test_active_loss_cut_recall_leadership_is_scoped_to_tool_calling_llms() -> None:
    """Gemini 4 Neon's 46.2% Active Loss-Cut Recall leads tool-calling LLMs only (Decision Models reach 82.2%)."""
    bench = _load_json(BENCHMARK_DATA_PATH)
    all_models = bench["v07_models"]
    llm_models = [m for m in all_models if not m.get("is_decision_model")]

    overall_leader = max(all_models, key=lambda m: float(m["active_recall"]))
    llm_leader = max(llm_models, key=lambda m: float(m["active_recall"]))
    assert overall_leader["is_decision_model"] is True
    assert float(overall_leader["active_recall"]) > float(llm_leader["active_recall"])
    assert llm_leader["key"] == "gemini-4-neon"
    assert float(llm_leader["active_recall"]) == 46.2

    # benchmark_data.json summary (EN + ZH)
    assert "tool-calling" in llm_leader["summary"].lower()
    assert "工具调用大模型" in llm_leader["summary_zh"]
    assert "包揽净收益（+$525.3k）、备份签约选择性（+58.0pp）、在手止损率（46.2%）与冷接管（+$111.3k）四项第一" not in llm_leader["summary_zh"]

    # site/llms-full.txt finding #1
    llms_text = LLMS_FULL_PATH.read_text(encoding="utf-8")
    llms_line = next(line for line in llms_text.splitlines() if "Active Loss-Cut Recall" in line)
    assert "tool-calling" in llms_line.lower(), f"Unqualified Active Loss-Cut Recall in llms-full.txt: {llms_line}"

    # Multilingual READMEs must not make an unqualified all-model leadership claim for 46.2% active recall
    forbidden_unqualified_462_patterns = [
        r"leading[^.\n]*active loss-cut recall[^.\n]*46\.2%",
        r"拿下[^。\n]*在手主动止损率（`?46\.2%`?）[^。\n]*第一",
        r"能動損切り再現率（`?46\.2%`?）[^。\n]*首位",
        r"menant[^.\n]*coupe-pertes actif\s*\(`?46\.2%`?",
    ]
    for readme_path in README_FILES:
        text = readme_path.read_text(encoding="utf-8")
        for pat in forbidden_unqualified_462_patterns:
            assert not re.search(pat, text, flags=re.IGNORECASE), (
                f"{readme_path.name}: unqualified all-model Active Loss-Cut Recall (46.2%) leadership claim matched /{pat}/"
            )


def test_readmes_and_builder_have_no_stale_model_or_test_counts() -> None:
    """Multilingual READMEs must reflect 12 verified models and avoid hardcoded 43-test counts."""
    build_src = BUILD_SCRIPT.read_text(encoding="utf-8")
    assert "all 4 complete models" not in build_src
    assert "all 6 complete models" not in build_src
    assert "all 7 complete models" in build_src

    stale_9_patterns = [
        r"9\s*模型",
        r"9\s*モデル",
        r"9\s*modèles",
        r"\b9-model\b",
        r"\b9\s+models\b",
    ]
    stale_43_patterns = [
        r"43\s*项",
        r"43\s*件",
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
        assert "12" in results_line, f"{readme_path.name} results/ tree line must mention 12 models: {results_line}"


def test_sync_editorial_cli_patches_only_editorial_strings(tmp_path: Path) -> None:
    """scripts/build_site_data.py --sync-editorial must restore editorial strings without mutating scores or transcripts."""
    out_dir = tmp_path / "data"
    out_dir.mkdir()
    shutil.copy2(BENCHMARK_DATA_PATH, out_dir / "benchmark_data.json")
    shutil.copy2(REPLAYS_DATA_PATH, out_dir / "replays_data.json")

    orig_bench = _load_json(out_dir / "benchmark_data.json")
    orig_replays = _load_json(out_dir / "replays_data.json")

    # Introduce deliberate editorial drift in the copied bundles
    drifted_bench = copy.deepcopy(orig_bench)
    drifted_bench["v07_models"][0]["summary"] = "DRIFTED SUMMARY"
    drifted_bench["v07_models"][0]["summary_zh"] = "漂移摘要"
    (out_dir / "benchmark_data.json").write_text(
        json.dumps(drifted_bench, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    drifted_replays = copy.deepcopy(orig_replays)
    case_025 = next(r for r in drifted_replays["replays"] if r["item_id"] == "CORE_V07_025_D2_BASE")
    case_025["headline"] = "DRIFTED HEADLINE"
    case_025["headline_zh"] = "漂移标题"
    glm_p6 = next(p for p in case_025["models"]["glm-5.4"]["periods"] if p["period"] == 6)
    glm_p6["annotation"]["note"] = "DRIFTED NOTE"
    glm_p6["annotation"]["note_zh"] = "漂移注释"
    (out_dir / "replays_data.json").write_text(
        json.dumps(drifted_replays, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    subprocess.run(
        [sys.executable, str(BUILD_SCRIPT), "--sync-editorial", "--out-dir", str(out_dir)],
        check=True,
        capture_output=True,
        text=True,
    )

    synced_bench_raw = (out_dir / "benchmark_data.json").read_text(encoding="utf-8")
    synced_replays_raw = (out_dir / "replays_data.json").read_text(encoding="utf-8")
    assert synced_bench_raw == BENCHMARK_DATA_PATH.read_text(encoding="utf-8")
    assert synced_replays_raw == REPLAYS_DATA_PATH.read_text(encoding="utf-8")
    assert (out_dir / "replays_index.json").read_text(encoding="utf-8") == (
        DATA_DIR / "replays_index.json"
    ).read_text(encoding="utf-8")
    assert (out_dir / "replays" / "CORE_V07_025_D2_BASE.json").read_text(encoding="utf-8") == (
        REPLAYS_DIR / "CORE_V07_025_D2_BASE.json"
    ).read_text(encoding="utf-8")
