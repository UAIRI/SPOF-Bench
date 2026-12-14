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
    """Published benchmark_data.json and results/leaderboard_v0.7.json must stay in exact parity with build_site_data.py."""
    mod = _load_build_module()
    bench_raw = BENCHMARK_DATA_PATH.read_text(encoding="utf-8")
    lb_raw = LEADERBOARD_JSON_PATH.read_text(encoding="utf-8")
    assert bench_raw == lb_raw, (
        "site/data/benchmark_data.json drifted from results/leaderboard_v0.7.json"
    )

    bench = json.loads(bench_raw)
    dm_by_key = {dm["key"]: dm for dm in mod.DECISION_MODEL_RUNS}

    v07_models = bench["v07_models"]
    llm_models = [m for m in v07_models if not m.get("is_decision_model")]
    dm_models = [m for m in v07_models if m.get("is_decision_model")]
    assert len(llm_models) == len(mod.PROFILES) == len(mod.COMPLETE_MODELS)
    assert len(dm_models) == len(mod.DECISION_MODEL_RUNS)
    assert len(v07_models) == len(mod.PROFILES) + len(mod.DECISION_MODEL_RUNS)

    for model in v07_models:
        mkey = model["key"]
        if mkey in mod.PROFILES:
            expected = mod.PROFILES[mkey]
        elif mkey in dm_by_key:
            expected = dm_by_key[mkey]
        else:
            raise AssertionError(f"Unexpected model key in benchmark_data.json: {mkey}")
        assert model["summary"] == expected["summary"], (
            f"{mkey} summary drifted from build_site_data.py"
        )
        assert model["summary_zh"] == expected["summary_zh"], (
            f"{mkey} summary_zh drifted from build_site_data.py"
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


def test_active_loss_cut_recall_leadership_is_scoped_to_tool_calling_llms() -> None:
    """When Decision Models beat LLMs on Active Loss-Cut Recall, LLM leadership claims must be scoped to LLMs."""
    bench = _load_json(BENCHMARK_DATA_PATH)
    all_models = bench["v07_models"]
    llm_models = [m for m in all_models if not m.get("is_decision_model")]
    llm_count = len(llm_models)

    overall_leader = max(all_models, key=lambda m: float(m["active_recall"]))
    llm_leader = max(llm_models, key=lambda m: float(m["active_recall"]))
    assert overall_leader["is_decision_model"] is True
    assert float(overall_leader["active_recall"]) > float(llm_leader["active_recall"])
    recall_str = f"{float(llm_leader['active_recall']):.1f}%"

    # benchmark_data.json summary (EN + ZH)
    assert "tool-calling" in llm_leader["summary"].lower()
    assert f"{llm_count} tool-calling" in llm_leader["summary"].lower()
    assert recall_str in llm_leader["summary"]
    assert "工具调用大模型" in llm_leader["summary_zh"]
    assert f"{llm_count} 款工具调用大模型" in llm_leader["summary_zh"]
    assert recall_str in llm_leader["summary_zh"]
    assert (
        "同步领先备份签约选择性（+58.0pp）、在手止损率（46.2%）"
        not in llm_leader["summary_zh"]
    )

    # site/llms-full.txt finding #1
    llms_text = LLMS_FULL_PATH.read_text(encoding="utf-8")
    llms_line = next(
        line for line in llms_text.splitlines() if "Active Loss-Cut Recall" in line
    )
    assert f"{llm_count} tool-calling" in llms_line.lower(), (
        f"Active Loss-Cut Recall in llms-full.txt must be scoped to {llm_count} tool-calling LLMs: {llms_line}"
    )

    # Multilingual READMEs: if any finding claims the LLM leader leads on Active Loss-Cut Recall, it must be scoped
    expected_scope_tokens = {
        "README.md": "tool-calling",
        "README.zh-CN.md": "工具调用大模型",
        "README.ja.md": "ツール呼び出し型 LLM",
        "README.fr.md": "LLM à appels d'outils",
    }
    leadership_markers = ("leading", "leads", "首位", "第一", "menant", "domine")
    for readme_path in README_FILES:
        text = readme_path.read_text(encoding="utf-8")
        for line in text.splitlines():
            if recall_str in line and any(
                tok in line.lower() for tok in leadership_markers
            ):
                # Only require LLM scoping when the line claims leadership on active recall itself
                if (
                    any(
                        kw in line.lower()
                        for kw in (
                            "active loss-cut",
                            "active recall",
                            "在手主动止损",
                            "在手止损",
                            "能動損切り",
                            "coupe-pertes actif",
                        )
                    )
                    and "vs." not in line.lower()
                    and "对" not in line
                    and "対" not in line
                    and "contre" not in line.lower()
                ):
                    token = expected_scope_tokens[readme_path.name]
                    assert token.lower() in line.lower(), (
                        f"{readme_path.name}: Active Loss-Cut Recall ({recall_str}) leadership must be scoped with {token!r}: {line}"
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
        assert str(total_models) in results_line, (
            f"{readme_path.name} results/ tree line must mention {total_models} models: {results_line}"
        )

    llms_text = LLMS_FULL_PATH.read_text(encoding="utf-8")
    assert (
        f"All {total_models} evaluated entries ({llm_count} tool-calling LLM agents + {dm_count} Decision Model"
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
        f"all-{total_pairs} paired Holm-Bonferroni tests across {total_models} models"
        in llms_short_text
    )
    for model in all_models:
        short_label = model["label"].split(" (")[0]
        assert short_label in llms_short_text, (
            f"site/llms.txt missing verified model {model['label']}"
        )

    replays_html = REPLAYS_HTML_PATH.read_text(encoding="utf-8")
    assert f"{llm_count} tool-calling LLMs" in replays_html
    assert f"{total_models} verified models" in replays_html
    assert "6 tool-calling LLMs" not in replays_html
    assert "11-model" not in replays_html
    assert "11 verified models" not in replays_html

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


def test_submission_driven_rebuild_matches_committed_bundles(tmp_path: Path) -> None:
    """Running scripts/build_site_data.py without private artifacts reproduces committed JSONs and llms.txt byte-for-byte."""
    out_dir = tmp_path / "data"
    lb_path = tmp_path / "leaderboard_v0.7.json"
    llms_path = tmp_path / "llms.txt"

    subprocess.run(
        [
            sys.executable,
            str(BUILD_SCRIPT),
            "--out-dir",
            str(out_dir),
            "--leaderboard-path",
            str(lb_path),
            "--llms-txt",
            str(llms_path),
        ],
        check=True,
        capture_output=True,
        text=True,
        cwd=str(REPO_ROOT),
    )

    assert (out_dir / "benchmark_data.json").read_text(
        encoding="utf-8"
    ) == BENCHMARK_DATA_PATH.read_text(encoding="utf-8")
    assert lb_path.read_text(encoding="utf-8") == LEADERBOARD_JSON_PATH.read_text(
        encoding="utf-8"
    )
    assert llms_path.read_text(encoding="utf-8") == (SITE_DIR / "llms.txt").read_text(
        encoding="utf-8"
    )


def test_pairwise_counts_four_packs_and_protocol_doc_consistency() -> None:
    """Verify exact pairwise_choice_a counts, all 4 frozen packs, and count parity across docs/protocol.md and HTML pages."""
    bench = _load_json(BENCHMARK_DATA_PATH)
    models = bench["v07_models"]
    total_models = len(models)
    llm_count = sum(1 for m in models if not m.get("is_decision_model"))
    dm_count = sum(1 for m in models if m.get("is_decision_model"))

    expected_all = total_models * (total_models - 1) // 2
    expected_llm = llm_count * (llm_count - 1) // 2
    expected_dm = dm_count * (dm_count - 1) // 2
    expected_cross = llm_count * dm_count

    pairs = bench["pairwise_choice_a"]
    assert len(pairs) == expected_all
    assert sum(1 for r in pairs if r.get("pair_kind") == "llm") == expected_llm
    assert sum(1 for r in pairs if r.get("pair_kind") == "dm") == expected_dm
    assert sum(1 for r in pairs if r.get("pair_kind") == "cross") == expected_cross

    # All 4 frozen packs must be present in benchmark_data.json
    packs = bench["packs"]
    assert set(packs.keys()) == {
        "core_v07",
        "core_stress_v072",
        "mini_v07",
        "clean4t0_v07",
    }

    # docs/protocol.md must match exact model, LLM, DM, and pair counts
    protocol_md = (REPO_ROOT / "docs" / "protocol.md").read_text(encoding="utf-8")
    assert (
        f"All {total_models} verified models ({llm_count} tool-calling LLMs + {dm_count} System-1 decision models; {expected_all} total pairs)"
        in protocol_md
    )

    # site/submit.html and i18n.js must reference all 4 frozen packs (not stale 3)
    submit_html = (SITE_DIR / "submit.html").read_text(encoding="utf-8")
    assert "all four frozen v0.7.x packs" in submit_html
    assert "all three frozen" not in submit_html
    en_s1, zh_s1 = _extract_i18n_values("sub.s1.d")
    assert "all four frozen v0.7.x packs" in en_s1
    assert "全部 4 个冻结 v0.7.x 题包" in zh_s1


def test_dynamic_protocol_and_pairwise_tab_counts_in_en_and_zh() -> None:
    """Node runtime check: leaderboard.js and methodology.js compute tab counts dynamically from benchmark_data.json in EN and ZH."""
    if shutil.which("node") is None:
        return

    bench = _load_json(BENCHMARK_DATA_PATH)
    # Build a synthetic 14-model (9 LLM + 5 DM) / 91-pair payload
    synthetic_models = list(bench["v07_models"])
    extra_model = copy.deepcopy(synthetic_models[0])
    extra_model["key"] = "synthetic-14th-llm"
    extra_model["label"] = "Synthetic 14th LLM"
    extra_model["is_decision_model"] = False
    synthetic_models.append(extra_model)

    synthetic_pairs = list(bench["pairwise_choice_a"])
    for m in bench["v07_models"]:
        pkind = "cross" if m.get("is_decision_model") else "llm"
        synthetic_pairs.append(
            {
                "pair_key": f"synthetic-14th-llm__vs__{m['key']}",
                "pair_kind": pkind,
                "model_a": "Synthetic 14th LLM",
                "model_b": m["label"],
                "dv_diff": 0.0,
                "dv_se": 1.0,
                "dv_t": 0.0,
                "dv_p": 1.0,
                "dv_p_holm_m2": 1.0,
                "trapsel_diff_pp": 0.0,
                "trapsel_p": 1.0,
                "trapsel_p_holm_m2": 1.0,
                "dv_p_holm_all_pairs": 1.0,
                "trapsel_p_holm_all_pairs": 1.0,
                "dv_p_holm_all": 1.0,
                "dv_p_holm_family": 1.0,
                "trapsel_p_holm_family": 1.0,
            }
        )
    test_payload = copy.deepcopy(bench)
    test_payload["v07_models"] = synthetic_models
    test_payload["pairwise_choice_a"] = synthetic_pairs

    driver = r"""
const fs = require("fs");
const vm = require("vm");

const i18nSrc = fs.readFileSync(process.argv[1], "utf8");
const commonSrc = fs.readFileSync(process.argv[2], "utf8");
const lbSrc = fs.readFileSync(process.argv[3], "utf8");
const methSrc = fs.readFileSync(process.argv[4], "utf8");
const data = JSON.parse(process.argv[5]);

function makeBtn(attrs) {
  const classes = new Set();
  const listeners = {};
  return {
    attrs: { ...attrs },
    textContent: "",
    classList: {
      add(c) { classes.add(c); },
      remove(c) { classes.delete(c); },
      toggle(c, f) { if (f) classes.add(c); else classes.delete(c); },
      contains(c) { return classes.has(c); },
    },
    getAttribute(k) { return Object.prototype.hasOwnProperty.call(this.attrs, k) ? this.attrs[k] : null; },
    setAttribute(k, v) { this.attrs[k] = String(v); },
    addEventListener(e, fn) { (listeners[e] = listeners[e] || []).push(fn); },
  };
}

function makeEl(id, children = []) {
  const classes = new Set();
  return {
    id,
    innerHTML: "",
    textContent: "",
    checked: true,
    dataset: {},
    style: {},
    classList: {
      add(c) { classes.add(c); },
      remove(c) { classes.delete(c); },
      toggle(c, f) { if (f) classes.add(c); else classes.delete(c); },
      contains(c) { return classes.has(c); },
    },
    getAttribute() { return null; },
    setAttribute() {},
    addEventListener() {},
    querySelector() { return null; },
    querySelectorAll() { return children; },
    closest() { return null; },
    matches() { return false; },
    getBoundingClientRect() { return { left: 0, top: 0, width: 900, height: 400 }; },
  };
}

const protoBtns = [
  makeBtn({ "data-protocol": "all" }),
  makeBtn({ "data-protocol": "llm" }),
  makeBtn({ "data-protocol": "dm" }),
];
const pairBtns = [
  makeBtn({ "data-pair-filter": "llm" }),
  makeBtn({ "data-pair-filter": "dm" }),
  makeBtn({ "data-pair-filter": "cross" }),
  makeBtn({ "data-pair-filter": "all" }),
];
const techSummary = makeEl("tech-summary");
const stTitle = makeEl("st-title");
const stDesc = makeEl("st-desc");

const elements = {
  "protocol-tabs": makeEl("protocol-tabs", protoBtns),
  "pair-filter-tabs": makeEl("pair-filter-tabs", pairBtns),
  "pareto-chart-container": makeEl("pareto-chart-container"),
  "pareto-tooltip": makeEl("pareto-tooltip"),
  "lb-thead": makeEl("lb-thead"),
  "lb-tbody": makeEl("lb-tbody"),
  "lb-ref-strip": makeEl("lb-ref-strip"),
  "kpi-top-net": makeEl("kpi-top-net"),
  "kpi-pass-all": makeEl("kpi-pass-all"),
  "kpi-always-bk": makeEl("kpi-always-bk"),
  "show-advanced": makeEl("show-advanced"),
  "gates-tbody": makeEl("gates-tbody"),
  "pairwise-tbody": makeEl("pairwise-tbody"),
};

const domListeners = {};
const winListeners = {};

const documentMock = {
  documentElement: { lang: "en" },
  body: { getAttribute() { return null; } },
  title: "",
  activeElement: null,
  getElementById(id) { return elements[id] || null; },
  querySelector(sel) {
    if (sel === "#tech-details > summary") return techSummary;
    if (sel === '[data-i18n="meth.st.title"]') return stTitle;
    if (sel === '[data-i18n="meth.st.desc"]') return stDesc;
    if (sel === "#protocol-tabs") return elements["protocol-tabs"];
    if (sel === "#pair-filter-tabs") return elements["pair-filter-tabs"];
    return null;
  },
  querySelectorAll(sel) {
    if (sel === "#protocol-tabs button[data-protocol]") return protoBtns;
    if (sel === "#pair-filter-tabs button[data-pair-filter]") return pairBtns;
    return [];
  },
  addEventListener(e, fn) { (domListeners[e] = domListeners[e] || []).push(fn); },
};

const windowMock = {
  location: { href: "https://spof-bench.uairi.org/", search: "", hash: "" },
  addEventListener(e, fn) { (winListeners[e] = winListeners[e] || []).push(fn); },
  dispatchEvent(evt) { for (const fn of winListeners[evt.type] || []) fn(evt); },
};

const sandbox = {
  window: windowMock,
  document: documentMock,
  location: windowMock.location,
  URL,
  URLSearchParams,
  CustomEvent: function(type, init) { this.type = type; this.detail = init && init.detail; },
  console,
  setTimeout: () => 1,
  clearTimeout: () => {},
  fetch: async () => ({ ok: true, status: 200, json: async () => data }),
};
sandbox.globalThis = sandbox;

vm.runInNewContext(i18nSrc, sandbox);
vm.runInNewContext(commonSrc, sandbox);
vm.runInNewContext(lbSrc, sandbox);
vm.runInNewContext(methSrc, sandbox);

(async () => {
  for (const fn of domListeners.DOMContentLoaded || []) fn();
  await new Promise((r) => setTimeout(r, 30));

  const enSnapshot = {
    proto: protoBtns.map((b) => b.textContent),
    pair: pairBtns.map((b) => b.textContent),
    techSummary: techSummary.textContent,
    stTitle: stTitle.textContent,
  };

  windowMock.SPOF_I18N.setLang("zh");
  const zhSnapshot = {
    proto: protoBtns.map((b) => b.textContent),
    pair: pairBtns.map((b) => b.textContent),
    techSummary: techSummary.textContent,
    stTitle: stTitle.textContent,
  };

  process.stdout.write(JSON.stringify({ en: enSnapshot, zh: zhSnapshot }));
})();
"""

    proc = subprocess.run(
        [
            "node",
            "-e",
            driver,
            str(I18N_JS_PATH),
            str(SITE_DIR / "assets" / "common.js"),
            str(SITE_DIR / "assets" / "leaderboard.js"),
            str(SITE_DIR / "assets" / "methodology.js"),
            json.dumps(test_payload),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    out = json.loads(proc.stdout)
    assert out["en"]["proto"] == [
        "All Protocols (14)",
        "Tool-Calling LLMs · Budgeted (9)",
        "Decision Models · Full-Ctx (5)",
    ]
    assert out["zh"]["proto"] == [
        "全部协议 (14)",
        "工具调用大模型 · 限额查档 (9)",
        "决策型模型 · 全量披露 (5)",
    ]
    assert out["en"]["pair"] == [
        "Tool-Calling LLMs (36)",
        "Decision Models (10)",
        "Cross-Protocol (45)",
        "All Pairs (91)",
    ]
    assert out["zh"]["pair"] == [
        "工具调用大模型 (36)",
        "决策型模型 (10)",
        "跨协议对比 (45)",
        "全部 91 对",
    ]
    assert "all-91" in out["en"]["techSummary"]
    assert "all 14 models" in out["en"]["stTitle"]
    assert "全 14 模型 91 对" in out["zh"]["techSummary"]
    assert "全 14 模型" in out["zh"]["stTitle"]
