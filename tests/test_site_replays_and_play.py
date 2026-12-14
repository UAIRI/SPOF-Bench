"""Regression tests for the unified 11-model replay pipeline, replay viewer, play challenge, and site copy."""

from __future__ import annotations

import importlib.util
import json
import shutil
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SITE_DIR = REPO_ROOT / "site"
BUILD_SCRIPT = REPO_ROOT / "scripts" / "build_site_data.py"
BENCHMARK_DATA_JSON = SITE_DIR / "data" / "benchmark_data.json"
REPLAYS_DATA_JSON = SITE_DIR / "data" / "replays_data.json"
PLAY_CHALLENGE_JSON = SITE_DIR / "data" / "play_challenge.json"
COMMON_JS = SITE_DIR / "assets" / "common.js"
I18N_JS = SITE_DIR / "assets" / "i18n.js"
REPLAYS_JS = SITE_DIR / "assets" / "replays.js"
REPLAYS_HTML = SITE_DIR / "replays.html"
INDEX_HTML = SITE_DIR / "index.html"
METHODOLOGY_HTML = SITE_DIR / "methodology.html"


def _load_build_module():
    spec = importlib.util.spec_from_file_location("build_site_data", BUILD_SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _run_node(script: str, *args: str) -> dict:
    proc = subprocess.run(
        ["node", "-e", script, *args],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise AssertionError(f"Node driver failed (rc={proc.returncode}):\n{proc.stderr}\n{proc.stdout}")
    return json.loads(proc.stdout)


def test_build_script_dm_telemetry_parsing_and_missing_file_handling(tmp_path: Path) -> None:
    """Verify _parse_dm_telemetry, _extract_replay_periods on DM transcripts, and graceful missing file skips."""
    mod = _load_build_module()

    raw_json = json.dumps(
        {
            "stage": "period_decision",
            "posture": {"choice": "defensive", "confidence": 0.91, "source": "model"},
            "candidates": {
                "CAND_1": {"choice": "accept_with_backup", "confidence": 0.88, "p_fake": 0.72, "p_deg": 0.14},
                "CAND_2": {"choice": "reject", "confidence": 0.95, "p_fake": 0.91, "p_deg": 0.65},
            },
            "active_contracts": {
                "C_12_04": {"choice": "exit", "confidence": 0.94, "p_deg": 0.89},
            },
        }
    )
    parsed = mod._parse_dm_telemetry(raw_json)
    assert parsed is not None
    assert parsed["posture"]["choice"] == "defensive"
    assert parsed["posture"]["confidence"] == 0.91
    assert len(parsed["candidates"]) == 2
    assert len(parsed["active_contracts"]) == 1

    # Non-JSON / empty input returns None without raising
    assert mod._parse_dm_telemetry("") is None
    assert mod._parse_dm_telemetry("plain text reasoning") is None
    assert mod._parse_dm_telemetry("{malformed") is None

    # _extract_replay_periods on a synthetic Decision Model transcript
    dm_rec = {
        "transcripts": [
            {
                "period": 0,
                "messages": [
                    {"role": "user", "content": "Period 0 state"},
                    {
                        "role": "assistant",
                        "reasoning_content": raw_json,
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "function": {
                                    "name": "submit_actions",
                                    "arguments": json.dumps(
                                        {
                                            "accept": [{"offer_id": "CAND_1", "add_backup": True}],
                                            "exit_contracts": ["C_12_04"],
                                        }
                                    ),
                                },
                            }
                        ],
                    },
                    {"role": "tool", "name": "submit_actions", "content": json.dumps({"ok": True})},
                ],
            }
        ]
    }
    periods = mod._extract_replay_periods(dm_rec, start_period=0, is_decision_model=True)
    assert len(periods) == 1
    p0 = periods[0]
    assert p0["dm_telemetry"] is not None
    assert p0["dm_telemetry"]["posture"]["choice"] == "defensive"
    # Raw JSON must not be dumped verbatim into cot_excerpt
    assert not p0["cot_excerpt"].strip().startswith("{")

    # _load_model_runs gracefully skips missing local eval files
    raw_models, run_meta = mod._load_model_runs(base_dir=tmp_path, allow_submission_fallback=True)
    assert raw_models == {}
    assert run_meta == {}


def test_build_script_profiles_and_short_labels() -> None:
    """All 11 models must have <=18 char short_labels and accurate GLM-5.4 summary."""
    mod = _load_build_module()

    for key, prof in mod.PROFILES.items():
        assert "short_label" in prof, f"PROFILES[{key}] missing short_label"
        assert 1 <= len(prof["short_label"]) <= 18, f"short_label too long for {key}: {prof['short_label']}"

    for dm in mod.DECISION_MODEL_RUNS:
        assert "short_label" in dm, f"DECISION_MODEL_RUNS[{dm['key']}] missing short_label"
        assert 1 <= len(dm["short_label"]) <= 18, f"short_label too long for {dm['key']}: {dm['short_label']}"

    glm_en = mod.PROFILES["glm-5.4"]["summary"]
    glm_zh = mod.PROFILES["glm-5.4"]["summary_zh"]
    assert "highest silent-switch" not in glm_en.lower()
    assert "75.5%" in glm_en
    assert "81.6%" in glm_en
    assert "最高" not in glm_zh
    assert "75.5%" in glm_zh
    assert "81.6%" in glm_zh


def test_generated_site_data_has_all_11_models_and_annotations() -> None:
    """Verify benchmark_data.json, replays_data.json, and play_challenge.json all export 11 verified models."""
    bench = json.loads(BENCHMARK_DATA_JSON.read_text(encoding="utf-8"))
    replays = json.loads(REPLAYS_DATA_JSON.read_text(encoding="utf-8"))
    play = json.loads(PLAY_CHALLENGE_JSON.read_text(encoding="utf-8"))

    # 1. benchmark_data.json
    models = bench["v07_models"]
    assert len(models) == 11
    bench_editions = [m.get("edition") for m in models]
    assert bench_editions.count("llm") == 6
    assert bench_editions.count("decision_model") == 5
    for m in models:
        assert isinstance(m.get("short_label"), str) and 1 <= len(m["short_label"]) <= 18
        assert isinstance(m.get("is_full_context"), bool)
        if m["edition"] == "decision_model":
            assert m["is_full_context"] is True
        else:
            assert m["is_full_context"] is False

    glm_bench = next(m for m in models if m["key"] == "glm-5.4")
    assert "highest silent-switch" not in glm_bench["summary"].lower()
    assert "75.5%" in glm_bench["summary"]
    assert "81.6%" in glm_bench["summary"]

    # 2. replays_data.json
    cases = replays["replays"]
    assert len(cases) == 4
    expected_dm_keys = {m["key"] for m in models if m["edition"] == "decision_model"}
    expected_llm_keys = {m["key"] for m in models if m["edition"] == "llm"}
    expected_all_keys = expected_dm_keys | expected_llm_keys

    for case in cases:
        model_keys = set(case["models"].keys())
        assert model_keys == expected_all_keys, f"{case['item_id']} missing models: {expected_all_keys - model_keys}"

        g_anns = [p["annotation"] for p in case["models"]["gemini-4-neon"]["periods"] if p.get("annotation")]
        assert len(g_anns) >= 1, f"{case['item_id']} missing gemini-4-neon turning-point annotations"
        for ann in g_anns:
            assert ann.get("badge") and ann.get("badge_zh")
            assert ann.get("note") and ann.get("note_zh")

        for mk, mdata in case["models"].items():
            assert mdata.get("edition") in ("llm", "decision_model")
            assert isinstance(mdata.get("is_full_context"), bool)
            assert isinstance(mdata.get("short_label"), str) and 1 <= len(mdata["short_label"]) <= 18
            assert len(mdata["periods"]) == 8
            if mk in expected_dm_keys:
                assert mdata["edition"] == "decision_model"
                assert mdata["is_full_context"] is True
                for p in mdata["periods"]:
                    assert p.get("dm_telemetry") is not None, f"{case['item_id']} {mk} period {p['period']} missing dm_telemetry"

    case_025 = next(c for c in cases if c["item_id"] == "CORE_V07_025_D2_BASE")
    assert "gemini-4-neon" in case_025["featured_pair"]
    assert "Gemini 4 Neon" in case_025["headline"]
    assert "Gemini 4 Neon" in case_025["headline_zh"]

    # 3. play_challenge.json
    play_models = play["model_benchmarks"]
    assert len(play_models) == 11
    play_keys = {m["key"] for m in play_models}
    assert play_keys == expected_all_keys
    for m in play_models:
        assert m.get("edition") in ("llm", "decision_model")
        assert isinstance(m.get("is_full_context"), bool)
        assert isinstance(m.get("short_label"), str) and 1 <= len(m["short_label"]) <= 18


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js runtime not available")
def test_replays_js_tag_layout_short_labels_and_dm_telemetry_rendering() -> None:
    """Verify replays.js right-axis label de-overlap for 11 models, short labels, and structured DM telemetry."""
    driver = r"""
const fs = require("fs");
const vm = require("vm");

const commonSrc = fs.readFileSync(process.argv[1], "utf8");
const i18nSrc = fs.readFileSync(process.argv[2], "utf8");
const replaysSrc = fs.readFileSync(process.argv[3], "utf8");
const replaysData = JSON.parse(fs.readFileSync(process.argv[4], "utf8"));

const doc = {
  documentElement: { lang: "en" },
  addEventListener() {},
  getElementById() { return null; },
  querySelector() { return null; },
  querySelectorAll() { return []; },
};
const ctx = {
  console,
  Math,
  Number,
  Array,
  Object,
  String,
  Boolean,
  Set,
  Map,
  URLSearchParams,
  setTimeout,
  clearTimeout,
  localStorage: { getItem() { return null; }, setItem() {} },
  location: { search: "", href: "http://localhost/replays.html" },
  history: { replaceState() {} },
  document: doc,
  window: { addEventListener() {}, location: { search: "" } },
};
ctx.window.document = doc;
vm.createContext(ctx);
vm.runInContext(commonSrc, ctx);
vm.runInContext(i18nSrc, ctx);
vm.runInContext(replaysSrc, ctx);

const utils = ctx.window.SPOF_REPLAYS_UTILS;
if (!utils) throw new Error("SPOF_REPLAYS_UTILS not exported");

const c0 = replaysData.replays[0];
const entries = Object.entries(c0.models);
const shortLabels = entries.map(([k, m]) => ({ key: k, label: utils.getShortLabel(m) }));

// Simulate tightly clustered Y positions for all 11 models to stress-test bidirectional repulsion
const clustered = entries.map(([k, m], idx) => ({
  key: k,
  y: 120 + (idx % 3) * 2,
  label: utils.getShortLabel(m),
}));
const laidOut = utils.layoutRightAxisTags(clustered, 24, 340, 22);
laidOut.sort((a, b) => a.y - b.y);
let minGap = Infinity;
for (let i = 1; i < laidOut.length; i++) {
  minGap = Math.min(minGap, laidOut[i].y - laidOut[i - 1].y);
}

const dmModel = entries.find(([, m]) => m.edition === "decision_model")[1];
const dmHtml = utils.renderDecisionTelemetryHtml(dmModel.periods[0], false);
const dmHtmlZh = utils.renderDecisionTelemetryHtml(dmModel.periods[0], true);

console.log(JSON.stringify({
  shortLabels,
  laidOutCount: laidOut.length,
  minGap,
  minY: laidOut[0].y,
  maxY: laidOut[laidOut.length - 1].y,
  dmHtml,
  dmHtmlZh,
}));
"""
    res = _run_node(driver, str(COMMON_JS), str(I18N_JS), str(REPLAYS_JS), str(REPLAYS_DATA_JSON))

    assert len(res["shortLabels"]) == 11
    for item in res["shortLabels"]:
        assert 1 <= len(item["label"]) <= 18
        assert "…" not in item["label"]

    assert res["laidOutCount"] == 11
    assert res["minGap"] >= 16.5, f"Right-axis tags overlapped: minGap={res['minGap']}"
    assert res["minY"] >= 20
    assert res["maxY"] <= 345

    assert "dm-telemetry" in res["dmHtml"]
    assert "{" not in res["dmHtml"]
    assert "dm-telemetry" in res["dmHtmlZh"]
    assert "{" not in res["dmHtmlZh"]


def test_html_and_i18n_consistency_across_site() -> None:
    """Ensure HTML structure, deep links, methodology pair counts, and i18n EN/ZH copy are consistent."""
    replays_html = REPLAYS_HTML.read_text(encoding="utf-8")
    index_html = INDEX_HTML.read_text(encoding="utf-8")
    methodology_html = METHODOLOGY_HTML.read_text(encoding="utf-8")
    i18n_js = I18N_JS.read_text(encoding="utf-8")

    # replays.html structure
    assert 'id="replay-edition-tabs"' in replays_html
    assert 'data-edition="all"' in replays_html
    assert 'data-edition="llm"' in replays_html
    assert 'data-edition="decision"' in replays_html
    assert 'id="behavioral-profiles-grid"' in replays_html
    assert 'id="kline-legend"' in replays_html

    # methodology.html must not have stale 15-pair or 10-pair claims
    assert "15-pair" not in methodology_html
    assert "10-pair" not in methodology_html
    assert "all-15" not in methodology_html
    assert "55-pair" in methodology_html or "all-55" in methodology_html

    # index.html case studies reference Gemini 4 Neon & Clef 2 with deep links
    assert "Gemini 4 Neon" in index_html
    assert "Clef 2" in index_html
    assert "replays.html?case=CORE_V07_025_D2_BASE" in index_html
    assert "replays.html?case=CORE_V07_004_D2_BASE" in index_html

    # i18n.js must not retain stale GLM-5.4 "highest silent-switch" claim
    assert "highest silent-switch re-probing" not in i18n_js.lower()
    assert "rep.ed.all" in i18n_js
    assert "rep.ed.llm" in i18n_js
    assert "rep.ed.dm" in i18n_js

    # play.js renders protocol badges and bilingual protocol note
    play_js = (SITE_DIR / "assets" / "play.js").read_text(encoding="utf-8")
    assert "play-protocol-note" in play_js
    assert "Decision Model" in play_js
    assert "play-edition-tabs" in play_js
