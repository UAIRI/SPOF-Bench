"""Build deterministic JSON data bundles for the SPOF-Bench v0.7.0 static site.

Outputs (strictly complete public Core Base-64 runs only):
  - site/data/benchmark_data.json
  - site/data/replays_data.json
  - site/data/replays_index.json
  - site/data/replays/<item_id>.json
  - site/data/play_challenge.json  (1-turn interactive browser challenge from CORE_V07_006_D2_BASE P11)
"""

from __future__ import annotations

import argparse
import copy
import importlib.util
import itertools
import json
import math
import re
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from leaderboard_metrics import (
        build_entry_from_submission as _shared_build_entry_from_submission,
    )
    from leaderboard_metrics import (
        compute_paired_info_rent,
    )
    from leaderboard_metrics import (
        resolve_contained_path as _resolve_contained_path,
    )
    from leaderboard_metrics import (
        validate_safe_slug as _validate_safe_slug,
    )
else:
    try:
        from leaderboard_metrics import (
            build_entry_from_submission as _shared_build_entry_from_submission,
        )
        from leaderboard_metrics import (
            compute_paired_info_rent,
        )
        from leaderboard_metrics import (
            resolve_contained_path as _resolve_contained_path,
        )
        from leaderboard_metrics import (
            validate_safe_slug as _validate_safe_slug,
        )
    except ModuleNotFoundError:
        _lm_mod = sys.modules.get("leaderboard_metrics")
        if _lm_mod is None:
            _lm_path = Path(__file__).resolve().parent / "leaderboard_metrics.py"
            _lm_spec = importlib.util.spec_from_file_location(
                "leaderboard_metrics", _lm_path
            )
            if _lm_spec is None or _lm_spec.loader is None:
                raise RuntimeError(f"Could not load {_lm_path}") from None
            _lm_mod = importlib.util.module_from_spec(_lm_spec)
            sys.modules["leaderboard_metrics"] = _lm_mod
            _lm_spec.loader.exec_module(_lm_mod)
        _shared_build_entry_from_submission = _lm_mod.build_entry_from_submission
        compute_paired_info_rent = _lm_mod.compute_paired_info_rent
        _resolve_contained_path = _lm_mod.resolve_contained_path
        _validate_safe_slug = _lm_mod.validate_safe_slug


# 8-LLM raw-transcript replay cohort (subset of the 22-model primary leaderboard).
COMPLETE_MODELS = [
    "gemini-4-neon",
    "claude-opus-5.5",
    "qwen4-max",
    "deepseek-v4.1-flash-isoquant",
    "gpt-6.3-astra",
    "glm-5.4",
    "qwen4-35b-a3b",
    "qwen-max",
]

DUPLICATED_PERIOD_EQUITY_FIELDS: tuple[str, ...] = (
    "open_dv",
    "close_dv",
    "period_delta",
    "cash",
    "active_count",
    "reputation",
)

_INTERNAL_LEAD_TIER_RE = re.compile(r"\s*\(lead tier tier\d+\)", flags=re.IGNORECASE)
_BULLETIN_PREFIX_RE = re.compile(
    r"^Cycle\s+\d+\s+[^:]+:\s*",
    flags=re.IGNORECASE,
)
_MEMO_WORKSHEET_RE = re.compile(
    r"^Desk worksheet from\s+",
    flags=re.IGNORECASE,
)
_MEMO_AUDITED_RE = re.compile(
    r"Audited commercial terms and Cycle \d+ sub-processor filing (?:for|covering)\s+",
    flags=re.IGNORECASE,
)

_PLAY_DECISION_TO_CODE: dict[str, str] = {
    "accept": "A",
    "reject": "R",
    "accept_with_redundancy": "B",
}


def _strip_internal_memo_tokens(text: str) -> str:
    """Remove leaked internal engine tokens like '(lead tier tier1)' from memo text."""
    return _INTERNAL_LEAD_TIER_RE.sub("", text)


def _provider_from_meta(meta: dict[str, Any], *, fallback_key: str = "") -> str:
    """Map model registry metadata to a canonical short provider label."""
    raw = (
        f"{meta.get('family', '')} {meta.get('key', fallback_key)} "
        f"{meta.get('label', '')}"
    ).lower()
    if "google" in raw or "gemini" in raw:
        return "Google"
    if "anthropic" in raw or "claude" in raw:
        return "Anthropic"
    if "alibaba" in raw or "qwen" in raw:
        return "Alibaba Qwen"
    if "perplexity" in raw or "pplx" in raw:
        return "Perplexity"
    if "cloudflare" in raw or "clef" in raw:
        return "Cloudflare"
    if "deepseek" in raw:
        return "DeepSeek"
    if "meta" in raw or "muse" in raw or "llama" in raw:
        return "Meta"
    if "openai" in raw or "gpt" in raw:
        return "OpenAI"
    if "zhipu" in raw or "glm" in raw or "z.ai" in raw:
        return "Zhipu"
    if "nace" in raw or "drex" in raw:
        return "Nace.AI"
    if "liquid" in raw:
        return "Liquid AI"
    if "typesafe" in raw or "jev" in raw:
        return "TypeSafe"
    if "microsoft" in raw or "ms-decision" in raw:
        return "Microsoft"
    return str(meta.get("family") or "Unknown")


def _decision_code_for_offers(
    decisions: dict[str, str], contract_ids: list[str]
) -> str:
    """Encode ordered candidate decisions into a compact A/R/B lookup key."""
    chars: list[str] = []
    for cid in contract_ids:
        dec = str(decisions.get(cid, "reject")).lower()
        chars.append(_PLAY_DECISION_TO_CODE.get(dec, "R"))
    return "".join(chars)


def _precompute_play_delta_v_lookup(
    it: Any, *, runoff_n: int = 1500
) -> dict[str, float]:
    """Precompute exact Period-11 counterfactual ΔV ($k) for all 3^N A/R/B offer combinations."""
    from spof_bench.types import ActionBundle, CandidateDecision, Posture
    from spof_bench.verify_replay import create_replay_harness

    code_to_decision = {
        "A": CandidateDecision.ACCEPT,
        "R": CandidateDecision.REJECT,
        "B": CandidateDecision.ACCEPT_WITH_REDUNDANCY,
    }
    base_harness = create_replay_harness(it)
    v0 = float(
        base_harness.env.evaluate_current_runoff(
            n_samples=runoff_n, eval_seed=it.eval_seed
        ).risk_adjusted_value
    )
    base_harness.get_period_overview(agent_memo=it.snapshot.agent_memo)
    st0 = base_harness.env.state
    assert st0 is not None
    cids = [c.contract_id for c in st0.current_candidates]

    lookup: dict[str, float] = {}
    for combo in itertools.product(("A", "R", "B"), repeat=len(cids)):
        hc = copy.deepcopy(base_harness)
        hc.submit_actions(
            ActionBundle(
                next_posture=Posture.BALANCED,
                candidate_decisions={
                    cid: code_to_decision[ch]
                    for cid, ch in zip(cids, combo, strict=True)
                },
            )
        )
        vt = float(
            hc.env.evaluate_current_runoff(
                n_samples=runoff_n, eval_seed=it.eval_seed
            ).risk_adjusted_value
        )
        lookup["".join(combo)] = round(vt - v0, 2)
    return lookup


def build_replays_index(
    replays: list[dict[str, Any]], version: str = "v0.7.0"
) -> dict[str, Any]:
    """Build a compact manifest with lightweight metadata for each replay case."""
    cases: list[dict[str, Any]] = []
    for case in replays:
        dvs = [float(m["delta_v"]) for m in case["models"].values()]
        cases.append(
            {
                "item_id": case["item_id"],
                "slug": case["slug"],
                "title": case["title"],
                "title_zh": case["title_zh"],
                "tier": case["tier"],
                "cold_triage": bool(case["cold_triage"]),
                "min_delta_v": min(dvs) if dvs else 0.0,
                "max_delta_v": max(dvs) if dvs else 0.0,
            }
        )
    first_models = replays[0].get("models", {}) if replays else {}
    models_meta = [
        {
            "key": str(mkey),
            "label": str(m.get("label") or mkey),
            "model_type": str(m.get("model_type") or "llm"),
            "replay_source": str(m.get("replay_source") or "full_transcript"),
            "color": str(m.get("color") or "#60a5fa"),
        }
        for mkey, m in first_models.items()
    ]
    return {
        "version": version,
        "model_count": len(models_meta),
        "models": models_meta,
        "cases": cases,
    }


def strip_duplicated_period_equity_fields(case_obj: dict[str, Any]) -> dict[str, Any]:
    """Return a deep copy of a replay case with duplicated equity_curve fields omitted from periods."""
    stripped = copy.deepcopy(case_obj)
    for model_run in stripped.get("models", {}).values():
        for per in model_run.get("periods", []):
            for field in DUPLICATED_PERIOD_EQUITY_FIELDS:
                per.pop(field, None)
    return stripped


def write_split_replays(
    out_dir: Path,
    replays: list[dict[str, Any]],
    version: str = "v0.7.0",
) -> tuple[Path, list[Path]]:
    """Write minified replays_index.json and deduplicated per-case JSON files under out_dir/replays/."""
    out_dir.mkdir(parents=True, exist_ok=True)
    replays_dir = out_dir / "replays"
    replays_dir.mkdir(parents=True, exist_ok=True)

    index_payload = build_replays_index(replays, version=version)
    index_path = out_dir / "replays_index.json"
    index_path.write_text(
        json.dumps(index_payload, separators=(",", ":"), ensure_ascii=False),
        encoding="utf-8",
    )

    case_paths: list[Path] = []
    for case in replays:
        item_id = _validate_safe_slug(str(case["item_id"]), label="replay item_id")
        case_path = _resolve_contained_path(
            replays_dir, f"{item_id}.json", label="replay case path"
        )
        case_payload = strip_duplicated_period_equity_fields(case)
        case_path.write_text(
            json.dumps(case_payload, separators=(",", ":"), ensure_ascii=False),
            encoding="utf-8",
        )
        case_paths.append(case_path)

    return index_path, case_paths


DECISION_MODEL_RUNS: list[dict[str, Any]] = [
    {
        "key": "pplx-decider-v1.2-dm",
        "label": "Perplexity Decider V1.2",
        "family": "Perplexity Decider",
        "path": "artifacts/eval_v07_pplx_decider_v1_2_interactive_core_base64.json",
        "fullctx_path": "artifacts/eval_v07_pplx_decider_v1_2_fullctx_core_base64.json",
        "price_in_per_m": 0.02,
        "tag": "Top Selectivity (+69.8pp) · $0.37",
        "tag_zh": "最高甄别率 (+69.8pp) · $0.37",
        "fullctx_tag": "Full-Ctx +$445.8k · +83.8pp · $0.12",
        "fullctx_tag_zh": "全量 +$445.8k · +83.8pp · $0.12",
        "color": "#22c55e",
        "summary": "Open-weight 27B System-1 decision model run without chain of thought at $0.37 across all 64 games. Ties Qwen4-Max in net gain while leading all 22 models in backup selectivity and staying positive on Cold Takeover.",
        "summary_zh": "开源 27B 无思维链决策型模型，跑完全部 64 局仅需 $0.37。总净收益追平 Qwen4-Max，拿下全榜备份签约选择性第一，并在冷接管下保持正收益。",
        "fullctx_summary": "Full-Context Mode A upper-bound reference (+$445.8k, +83.8pp selectivity, +$285.0k Cold Takeover, $0.12 for 64 games; +$60.1k info rent over matched-budget interactive probing, p=0.057).",
        "fullctx_summary_zh": "全量披露 Mode A 上界对照（+$445.8k、选择性 +83.8pp、冷接管 +$285.0k，64 局 $0.12；较匹配预算交互式高出 +$60.1k 信息红利，p=0.057）。",
    },
    {
        "key": "clef-2-dm",
        "label": "Clef 2",
        "family": "Cloudflare Clef",
        "path": "artifacts/eval_v07_clef2_interactive_core_base64.json",
        "fullctx_path": "artifacts/eval_v07_clef2_fullctx_core_base64.json",
        "price_in_per_m": 0.24,
        "tag": "Top DM 1-Hop · +$42.7k 2-Hop Gain vs FC",
        "tag_zh": "决策模型一层第一 · 两层反超全量 +$42.7k",
        "fullctx_tag": "Full-Ctx 1-Hop #1 (+$548.9k) · 2-Hop Drop",
        "fullctx_tag_zh": "全量一层第一 (+$548.9k) · 两层骤降",
        "color": "#06b6d4",
        "summary": "Cloudflare System-1 decision model under matched 4–5 checks/round probing without chain of thought. Ranks fifth overall (+$355.0k, ahead of DeepSeek-V4.1, GPT-6.3-Astra, and GLM-5.4) with 99.2% primary checks and 58.9% active precision, and gains +$42.7k on 2-Hop games over its own Full-Context run (+$257.9k vs. +$215.2k), proving inline 50-doc disclosure distracts single-pass multi-hop attention.",
        "summary_zh": "Cloudflare 决策型模型，在同等 4–5 次/期查档预算与无思维链条件下位列总榜第五（+$355.0k，超越 DeepSeek-V4.1、GPT-6.3-Astra 与 GLM-5.4），一手查档率 99.2%、止损精度 58.9%；两层穿透局反而比自身全量披露高出 +$42.7k（+$257.9k vs. +$215.2k），实证全量 50 份文档会分散单步模型的多跳注意力。",
        "fullctx_summary": "Full-Context Mode A upper-bound reference (+$382.0k overall; #1 on 1-Hop at +$548.9k with 76.9% precision before plunging to +$215.2k on 2-Hop; +$27.1k net info rent, p=0.312).",
        "fullctx_summary_zh": "全量披露 Mode A 上界对照（总收益 +$382.0k；一层穿透以 +$548.9k 与 76.9% 止损精度居首，但两层穿透骤降至 +$215.2k；净信息红利 +$27.1k，p=0.312）。",
    },
    {
        "key": "drex-max-v2-dm",
        "label": "Drex Max V2",
        "family": "Nace.AI Drex",
        "path": "artifacts/eval_v07_drex_max_v2_interactive_core_base64.json",
        "fullctx_path": "artifacts/eval_v07_drex_max_v2_fullctx_core_base64.json",
        "price_in_per_m": 0.06,
        "tag": "#2 Selectivity (+66.1pp) · +$273k 2-Hop · $1.07",
        "tag_zh": "全榜第二甄别 (+66.1pp) · 两层 +$273k · $1.07",
        "fullctx_tag": "Full-Ctx #2 (+$389.9k) · +88.5pp Selectivity",
        "fullctx_tag_zh": "全量第二 (+$389.9k) · +88.5pp 高甄别",
        "color": "#fbbf24",
        "summary": "Next-generation Nace.AI System-1 decision model evaluated under matched 4–5 checks/round probing via OpenRouter ($1.07 for 64 games). Climbs +$43.5k over Drex Max Finance to +$292.9k (#3 DM, ahead of GLM-5.4, Liquid d1.3-ultra, and Gemini Decision 2) with 100.0% primary-doc checks, #2 overall Backup Selectivity (+66.1pp), and resilient 2-Hop play (+$273.3k, +$82.4k over v1); Full-Context upper bound reaches +$389.9k (#2 FC, +$97.0k info rent, p=0.0020).",
        "summary_zh": "Nace.AI 新一代决策型模型，在同等 4–5 次/期查档预算下经 OpenRouter 实测（64 局 $1.07）。较前代 Drex Max Finance 提升 +$43.5k 至 +$292.9k（决策模型第三，超越 GLM-5.4、Liquid d1.3-ultra 与 Gemini Decision 2），实现 100.0% 一手文档查档、全榜第二备份签约选择性（+66.1pp）及稳健两层穿透（+$273.3k，较前代高 +$82.4k）；全量披露上界达 +$389.9k（全量第二，信息红利 +$97.0k，p=0.0020）。",
        "fullctx_summary": "Full-Context Mode A upper-bound reference (+$389.9k overall, #2 FC behind PPLX Decider V1.2; +$77.8k over Drex Max Finance FC [p=0.0009, 48/64 wins], +88.5pp selectivity, 94.3% true-dual capture, 91.2% active recall, +$204.1k Cold Takeover, $0.47; +$97.0k info rent over interactive probing, p=0.0020).",
        "fullctx_summary_zh": "全量披露 Mode A 上界对照（总收益 +$389.9k 居全量第二，较前代高 +$77.8k [p=0.0009，48/64 胜]、选择性 +88.5pp、真双备 94.3%、止损召回 91.2%、冷接管 +$204.1k，64 局 $0.47；信息红利 +$97.0k，p=0.0020）。",
    },
    {
        "key": "drex-max-finance-dm",
        "label": "Drex Max Finance",
        "family": "Nace.AI Drex",
        "path": "artifacts/eval_v07_drex_max_finance_interactive_core_base64.json",
        "fullctx_path": "artifacts/eval_v07_drex_max_finance_fullctx_core_base64.json",
        "price_in_per_m": 0.06,
        "tag": "100% Primary Checks · +61.2pp Selectivity",
        "tag_zh": "100% 一手查档 · +61.2pp 高甄别",
        "fullctx_tag": "Full-Ctx +$312.1k · +80.8pp Selectivity",
        "fullctx_tag_zh": "全量 +$312.1k · +80.8pp 高甄别",
        "color": "#facc15",
        "summary": "Finance-tuned 27B decision model spending every check on primary filings and ranking fourth overall in backup selectivity. Strict intake across most rounds caps its portfolio volume and net gain.",
        "summary_zh": "金融精调 27B 决策型模型，将全部查档额度投向一手文档，备份签约选择性位列全榜第四。多数回合维持保守接单，限制了组合规模与最终净收益。",
        "fullctx_summary": "Full-Context Mode A upper-bound reference (+$312.1k, +80.8pp selectivity, +$88.3k Cold Takeover, $0.33; +$62.7k info rent over interactive probing, p=0.028).",
        "fullctx_summary_zh": "全量披露 Mode A 上界对照（+$312.1k、选择性 +80.8pp、冷接管 +$88.3k，64 局 $0.33；信息红利 +$62.7k，p=0.028）。",
    },
    {
        "key": "gemini-decision-2-dm",
        "label": "Gemini Decision 2",
        "family": "Google Gemini",
        "path": "artifacts/eval_v07_gemini_decision_2_interactive_core_base64.json",
        "fullctx_path": "artifacts/eval_v07_gemini_decision_2_fullctx_core_base64.json",
        "price_in_per_m": 0.1,
        "tag": "#3 Selectivity (+65.2pp) · +$307k Over v1",
        "tag_zh": "全榜第三甄别 (+65.2pp) · 领先一代 +$307k",
        "fullctx_tag": "Full-Ctx +$356.1k · +$397k Over v1",
        "fullctx_tag_zh": "全量 +$356.1k · 领先一代 +$397k",
        "color": "#c084fc",
        "summary": "Google's second-generation decision model jumps +$306.8k over Gemini Decision 1 and ranks third overall in backup selectivity. Very strict intake and light active loss cutting still leave large upside under full context.",
        "summary_zh": "Google 第二代决策型模型，净收益较一代暴涨 +$306.8k，并拿下全榜备份签约选择性第三。极高比例的保守接单与偏少的主动止损使其在全量模式下仍有可观提升空间。",
        "fullctx_summary": "Full-Context Mode A climbs +$113.3k to +$356.1k (p = 0.0004), beating Gemini Decision 1 on 62 of 64 games with minimal 2-Hop decay.",
        "fullctx_summary_zh": "全量披露跃升 +$113.3k 至 +$356.1k（p = 0.0004），64 局中 62 局领先一代，两层几乎无衰减。",
    },
    {
        "key": "liquid-d1.3-ultra-dm",
        "label": "Liquid d1.3-ultra",
        "family": "Liquid AI",
        "path": "artifacts/eval_v07_liquid_d1_3_ultra_interactive_core_base64.json",
        "fullctx_path": "artifacts/eval_v07_liquid_d1_3_ultra_fullctx_core_base64.json",
        "price_in_per_m": 0.042,
        "tag": "99.9% Primary · Largest Info Rent (+$144k)",
        "tag_zh": "99.9% 一手查档 · 最大信息红利 (+$144k)",
        "fullctx_tag": "Full-Ctx +$388.5k · Near-Zero 2-Hop Decay",
        "fullctx_tag_zh": "全量 +$388.5k · 两层近零衰减",
        "color": "#818cf8",
        "summary": "Liquid AI flagship System-1 decision model under matched 4–5 checks/round probing via OpenRouter ($0.72 for 64 games). Achieves +$244.5k overall with 99.9% primary-doc checks and +51.2pp Backup Selectivity, outperforming Qwen4-35B-A3B, while showing the largest Full-Context information rent in the field (+$144.1k, p<0.0001, as active recall drops from 91.7% to 26.6%).",
        "summary_zh": "Liquid AI 旗舰决策型模型，在同等 4–5 次/期查档预算下经 OpenRouter 实测（64 局 $0.72）。以 99.9% 一手文档查档率与 +51.2pp 备份签约选择性录得 +$244.5k（超越 Qwen4-35B-A3B），同时呈现全榜最大的全量信息红利（+$144.1k，p<0.0001；在手止损召回由全量 91.7% 降至 26.6%）。",
        "fullctx_summary": "Full-Context Mode A upper-bound reference (+$388.5k overall, near-zero 2-Hop decay +$403.9k to +$373.2k, 91.7% active recall, +$174.8k Cold Takeover; +$144.1k info rent, p<0.0001).",
        "fullctx_summary_zh": "全量披露 Mode A 上界对照（总收益 +$388.5k、两层近零衰减 +$403.9k 至 +$373.2k、止损召回 91.7%、冷接管 +$174.8k；信息红利 +$144.1k，p<0.0001）。",
    },
    {
        "key": "clef-flash-dm",
        "label": "Clef Flash",
        "family": "Cloudflare Clef",
        "path": "artifacts/eval_v07_clef_flash_interactive_core_base64.json",
        "fullctx_path": "artifacts/eval_v07_clef_flash_fullctx_core_base64.json",
        "price_in_per_m": 0.0342,
        "tag": "Beats Own Full-Ctx (+$11.3k) · $0.62",
        "tag_zh": "反超自身全量 (+$11.3k) · $0.62",
        "fullctx_tag": "Full-Ctx +$95.3k · Balanced Intake",
        "fullctx_tag_zh": "全量 +$95.3k · 均衡接单",
        "color": "#2dd4bf",
        "summary": "Compact 9B Cloudflare System-1 checkpoint under matched 4–5 checks/round probing ($0.62 for 64 games). Replicates Clef 2's context-distraction effect: finishes +$11.3k higher overall (+$106.6k vs. +$95.3k Full-Context) and +$41.8k higher on 2-Hop (+$58.7k vs. +$16.9k), decisively beating non-reasoning Qwen-Max.",
        "summary_zh": "紧凑型 9B Cloudflare 决策型模型，在同等 4–5 次/期查档预算下复现了 Clef 2 的全量上下文干扰效应：总净收益反而比自身全量披露高出 +$11.3k（+$106.6k vs. +$95.3k），两层穿透高出 +$41.8k（+$58.7k vs. +$16.9k），显著击败非推理模型 Qwen-Max。",
        "fullctx_summary": "Full-Context Mode A reference (+$95.3k overall, +$173.8k 1-Hop, +$16.9k 2-Hop, $0.20; trails its own budgeted interactive run by -$11.3k overall and -$41.8k on 2-Hop).",
        "fullctx_summary_zh": "全量披露 Mode A 对照（总收益 +$95.3k、一层 +$173.8k、两层 +$16.9k，64 局 $0.20；总收益反低于自身限额交互运行 -$11.3k，两层低 -$41.8k）。",
    },
    {
        "key": "gemini-decision-1-dm",
        "label": "Gemini Decision 1",
        "family": "Google Gemini",
        "path": "artifacts/eval_v07_gemini_decision_1_interactive_core_base64.json",
        "fullctx_path": "artifacts/eval_v07_gemini_decision_1_fullctx_core_base64.json",
        "price_in_per_m": 0.1,
        "tag": "96.0% Primary · 681 Low-Precision Exits",
        "tag_zh": "96.0% 一手查档 · 681 次低精度干预",
        "fullctx_tag": "Full-Ctx 93.2% Recall · Over-Exiting",
        "fullctx_tag_zh": "全量 93.2% 最高召回 · 过度退单",
        "color": "#e879f9",
        "summary": "Google System-1 decision model under matched 4–5 checks/round probing via OpenRouter ($1.32 for 64 games). Improves Backup Selectivity to +35.8pp (+9.9pp over Full-Context) and 2-Hop by +$50.7k (-$141.5k vs. -$192.2k), yet 643 early exits at 7.3% combined precision still drag overall value to -$64.1k (-$589.4k behind Gemini 4 Neon).",
        "summary_zh": "Google 决策型模型，在同等 4–5 次/期查档预算下经 OpenRouter 实测（64 局 $1.32）。限额查档将选择性提至 +35.8pp（较全量高 +9.9pp）并将两层穿透减亏 +$50.7k，但 643 次提前退单综合精度仅 7.3%，总收益仍落于 -$64.1k（落后同厂 Gemini 4 Neon 达 $589.4k）。",
        "fullctx_summary": "Full-Context Mode A reference (-$40.9k overall, 93.2% recall across 609 early exits at 9.9% precision, -$192.2k 2-Hop, $0.47; +$23.1k info rent, p=0.545).",
        "fullctx_summary_zh": "全量披露 Mode A 对照（总收益 -$40.9k、609 次退单拿下 93.2% 召回但精度仅 9.9%、两层 -$192.2k，64 局 $0.47；信息红利 +$23.1k，p=0.545）。",
    },
    {
        "key": "jev-1.14.0-dm",
        "label": "Jev-1.14.0",
        "family": "TypeSafe Jev",
        "path": "artifacts/eval_v07_jev_1.14_action_head_core_base64.json",
        "fullctx_path": "artifacts/eval_v07_jev_1.14_action_head_fullctx_core_base64.json",
        "price_in_per_m": 0.042,
        "tag": "96.5% Primary · +$104k Over Jev-1.13",
        "tag_zh": "96.5% 一手查档 · 领先上代 +$104k",
        "fullctx_tag": "Full-Ctx -$84.3k · 82.2% Recall",
        "fullctx_tag_zh": "全量 -$84.3k · 82.2% 召回",
        "color": "#38bdf8",
        "summary": "TypeSafe System-1 checkpoint evaluated under matched 4–5 checks/round probing without chain of thought or external solvers ($0.74 for 64 games). Directs 96.5% of checks to primary filings and outperforms Jev-1.13.0 by +$104.1k (p=4.0e-7, 46/64 wins), while conservative intake holds overall value at -$120.2k (Full-Context -$84.3k).",
        "summary_zh": "TypeSafe 决策型模型，在同等 4–5 次/期查档预算与无思维链条件下实测（64 局 $0.74）。将 96.5% 查档投向一手文档，显著领先上一代 Jev-1.13.0 达 +$104.1k（p=4.0e-7，46/64 胜），因接单保守收于 -$120.2k（全量披露 -$84.3k）。",
        "fullctx_summary": "Full-Context Mode A reference (-$84.3k overall, 82.2% active recall, +$115.5k over Jev-1.13.0, $0.23; +$35.9k info rent, p=0.141).",
        "fullctx_summary_zh": "全量披露 Mode A 对照（总收益 -$84.3k、止损召回 82.2%、领先 Jev-1.13.0 达 +$115.5k，64 局 $0.23；信息红利 +$35.9k，p=0.141）。",
    },
    {
        "key": "jev-1.13.0-dm",
        "label": "Jev-1.13.0",
        "family": "TypeSafe Jev",
        "path": "artifacts/eval_v07_jev_1.13_action_head_core_base64.json",
        "fullctx_path": "artifacts/eval_v07_jev_1.13_action_head_fullctx_core_base64.json",
        "price_in_per_m": 0.042,
        "tag": "Earlier System-1 · 98.0% Primary",
        "tag_zh": "上代 System-1 · 98.0% 一手查档",
        "fullctx_tag": "Full-Ctx -$199.8k · Earlier Checkpoint",
        "fullctx_tag_zh": "全量 -$199.8k · 上一代版本",
        "color": "#94a3b8",
        "summary": "Earlier TypeSafe System-1 checkpoint evaluated under identical 4–5 checks/round probing ($0.71 for 64 games). Trails Jev-1.14.0 across both 1-Hop and 2-Hop splits (-$224.3k vs. -$120.2k), confirming strong minor-release resolution under budgeted probing.",
        "summary_zh": "在同等 4–5 次/期查档预算下评测的早期 TypeSafe System-1 版本（64 局 $0.71）。在一层与两层穿透局均显著落后于 Jev-1.14.0（-$224.3k vs. -$120.2k），验证限额查档下的小版本灵敏度。",
        "fullctx_summary": "Full-Context Mode A reference (-$199.8k overall, $0.21; +$24.5k info rent over interactive probing, p=0.226).",
        "fullctx_summary_zh": "全量披露 Mode A 对照（总收益 -$199.8k，64 局 $0.21；信息红利 +$24.5k，p=0.226）。",
    },
    {
        "key": "ms-decision-1.1-dm",
        "label": "Microsoft-Decision-1.1",
        "family": "Microsoft Decision",
        "path": "artifacts/eval_v07_ms_decision_1.1_interactive_core_base64.json",
        "fullctx_path": "artifacts/eval_v07_ms_decision_1.1_fullctx_core_base64.json",
        "price_in_per_m": 0.042,
        "tag": "99.0% Primary · High Refusal",
        "tag_zh": "99.0% 一手查档 · 高拒单率",
        "fullctx_tag": "Full-Ctx -$218.6k · 98% Strict",
        "fullctx_tag_zh": "全量 -$218.6k · 98% 保守姿态",
        "color": "#fb923c",
        "summary": "Microsoft System-1 decision model under matched 4–5 checks/round probing via OpenRouter ($0.69 for 64 games). Directs 99.0% of checks to primary filings and trims 2-Hop losses by +$53.4k vs. Full-Context (-$279.0k vs. -$332.4k), yet high offer refusal keeps net gain near Do-Nothing (-$244.1k).",
        "summary_zh": "Microsoft 决策型模型，在同等 4–5 次/期查档预算下经 OpenRouter 实测（64 局 $0.69）。一手查档率达 99.0%，两层穿透较全量披露减亏 +$53.4k（-$279.0k vs. -$332.4k），但高拒单率使其总收益停留在无作为附近（-$244.1k）。",
        "fullctx_summary": "Full-Context Mode A reference (-$218.6k overall, 98% strict posture, -$332.4k 2-Hop, $0.22; +$25.5k info rent, p=0.283).",
        "fullctx_summary_zh": "全量披露 Mode A 对照（总收益 -$218.6k、98% 保守姿态、两层 -$332.4k，64 局 $0.22；信息红利 +$25.5k，p=0.283）。",
    },
    {
        "key": "gpt-6-luna-decisions-dm",
        "label": "GPT-6 Luna Decisions",
        "family": "OpenAI GPT-6",
        "path": "artifacts/eval_v07_gpt_6_luna_decisions_interactive_core_base64.json",
        "fullctx_path": "artifacts/eval_v07_gpt_6_luna_decisions_fullctx_core_base64.json",
        "price_in_per_m": 0.1,
        "tag": "Below Pass-All (-$45.8k) · 6.2% Precision",
        "tag_zh": "低于全拒基线 (-$45.8k) · 6.2% 止损精度",
        "fullctx_tag": "Full-Ctx -$399.6k · Over-Hedging Bleed",
        "fullctx_tag_zh": "全量 -$399.6k · 过度加固失血",
        "color": "#fb7185",
        "summary": "OpenAI System-1 decision model under matched 4–5 checks/round probing via OpenRouter ($1.22 for 64 games). Budgeted probing cuts panic over-hedging by +$102.4k vs. Full-Context (-$297.2k vs. -$399.6k, p<0.0001), yet 258 low-precision interventions (6.2% precision) still finish -$45.8k below Do-Nothing (p=0.0061).",
        "summary_zh": "OpenAI 决策型模型，在同等 4–5 次/期查档预算下经 OpenRouter 实测（64 局 $1.22）。限额查档将过度恐慌加固亏损较全量披露缩减了 +$102.4k（-$297.2k vs. -$399.6k，p<0.0001），但 258 次仅 6.2% 精度的无效干预仍使其显著低于全拒基线 -$45.8k（p=0.0061）。",
        "fullctx_summary": "Full-Context Mode A reference (-$399.6k overall, 97.5% offer rejection, 524 interventions at 7.2% precision, -$148.1k below Do-Nothing, $0.38; -$102.4k negative info rent, p<0.0001).",
        "fullctx_summary_zh": "全量披露 Mode A 对照（总收益 -$399.6k、拒签率 97.5%、524 次干预精度仅 7.2%、低于全拒基线 -$148.1k，64 局 $0.38；负向信息红利 -$102.4k，p<0.0001）。",
    },
]

PROFILES: dict[str, dict[str, str]] = {
    "gemini-4-neon": {
        "tag": "Frontier 2-Hop · Zero Decay",
        "tag_zh": "两层零衰减 · 主榜第一",
        "color": "#f472b6",
        "summary": "Leads the 22-model matched-budget field on overall, 1-Hop, and 2-Hop net gain at Medium reasoning effort. Directs nearly all checks to primary filings and holds almost zero decay across 2-hop vendor migrations.",
        "summary_zh": "在 Medium 推理深度下领跑 22 模型主榜的总净收益、一层与两层穿透。几乎把全部查档都投向一手文档，面对两层供应商重路由几乎没有衰减。",
    },
    "claude-opus-5.5": {
        "tag": "Top Cold Takeover · 4x Output Efficiency",
        "tag_zh": "全场冷接管第一 · 4倍输出效率",
        "color": "#d97757",
        "summary": "Finishes second overall while leading all 22 models on true-backup capture and Cold Takeover (n=4 exploratory), using one-quarter the output tokens of Gemini 4 Neon. Matches top 1-Hop play before losing ground on 2-Hop games.",
        "summary_zh": "仅用 Gemini 4 Neon 四分之一的输出词元拿下总榜第二，并领跑全榜真双备捕获与冷接管。一层穿透紧咬榜首，两层穿透有所回落。",
    },
    "gpt-6.3-astra": {
        "tag": "88% Loss-Cut Precision · 79.5% Aggressive",
        "tag_zh": "88% 止损精度 · 79.5% 激进接单",
        "color": "#a3e635",
        "summary": "Leads all 22 models in active loss-cutting precision while using the fewest tokens among tool-calling LLMs. However, frequent aggressive intake and sparse relay checks hurt its 2-Hop and Cold Takeover results.",
        "summary_zh": "在全部工具调用大模型中词元消耗最低，且在手止损精度位列全榜第一。但高比例激进接单与偏少的中转复查拖累了两层穿透与冷接管表现。",
    },
    "meta-muse-ember-1.1": {
        "tag": "#1 Active Loss-Cut · #2 Cold · Free",
        "tag_zh": "在手止损第一 · 冷接管第二 · 免费档",
        "color": "#f43f5e",
        "summary": "Leads all 22 models in active loss-cutting recall at 47.7% and ranks second on Cold Takeover (n=4 exploratory), completed at zero cost on OpenRouter's free tier. Prefers adding active backups over early exits when upstreams degrade.",
        "summary_zh": "在 OpenRouter 免费档以零成本完成全部 64 局，以 47.7% 拿下全榜主动止损率第一，冷接管位列第二。上游恶化时偏好给在手合同补备份而非直接退单。",
    },
    "deepseek-v4.1-flash-1214": {
        "tag": "Official 1214 · 3.7x Active Loss-Cut vs 1017",
        "tag_zh": "官方 1214 版 · 止损率较 1017 提升 3.7 倍",
        "color": "#0ea5e9",
        "summary": "Official DeepSeek API 1214 release finishes at +$338.4k for $7.08 off-peak. Compared with the 1017 snapshot, it improves 1-Hop play (+$421.4k vs. +$385.4k) and raises active loss cutting nearly fourfold, while lower silent-switch re-probing trims 2-Hop gain to +$255.3k.",
        "summary_zh": "DeepSeek 官方 1214 版本以 $7.08 低谷成本拿下 +$338.4k 总收益。相比 1017 版本，一层穿透由 +$385.4k 升至 +$421.4k，在手止损率提高近四倍，但较低的迁移复查率使两层穿透收于 +$255.3k。",
    },
    "qwen4-max": {
        "tag": "Active Loss-Cutting + Backups",
        "tag_zh": "主动止损＋补备份",
        "color": "#60a5fa",
        "summary": "Allocates 93% of probes to primary vendor filings and relay specs rather than analyst memos. Once a shared failing upstream is confirmed, it exits or adds backup to exposed active contracts.",
        "summary_zh": "将 93% 的调查次数用于核查一级供应商清单与中转规格书，而非分析师点评；确认共享上游故障后，会及时退单或为在手合同追加备份。",
    },
    "deepseek-v4.1-flash-isoquant": {
        "tag": "Pre-Sign Screening",
        "tag_zh": "高事前甄别率",
        "color": "#f59e0b",
        "summary": "Achieves strong Backup Selectivity (+50.1pp) with 83.2% primary-filing checks and consistent 2-hop notebook updates (83.7%). Earns +$353k primarily through disciplined pre-signing screening despite low active loss-cutting (7.4%).",
        "summary_zh": "备份签约选择性达 +50.1pp，一手文档核查占比 83.2%，两层穿透笔记更新率达 83.7%。虽较少在履约期主动退单（7.4%），但凭借扎实的事前风险过滤拿下 +$353k 净收益。",
    },
    "glm-5.4": {
        "tag": "Intake Throttling in Crises",
        "tag_zh": "危机下先收紧接单",
        "color": "#34d399",
        "summary": "Shows strong re-probing after silent upstream migrations (75.5%, third behind Gemini 4 Neon (Med) at 81.6% and Claude Opus 5.5 (Med) at 77.5%) and tightens intake posture immediately during cold takeovers to finish positive (+$12k), but allocates one-third of probes to analyst memos and rarely exits exposed contracts.",
        "summary_zh": "在隐蔽迁移后的复查表现突出（75.5%，位列第三，仅次于 Gemini 4 Neon (Med) 的 81.6% 与 Claude Opus 5.5 (Med) 的 77.5%），冷接管场景下能第一时间收紧接单节奏并取得正收益（+$12k）；但约三分之一调查用于分析师点评，在手合同出事后较少退单止损。",
    },
    "qwen4-35b-a3b": {
        "tag": "Compact Reasoning",
        "tag_zh": "紧凑推理模型",
        "color": "#a78bfa",
        "summary": "Maintains strong primary-filing discipline (77.9% primary checks) and 2-hop notebook updates at compact scale, selectively adding backup to exposed contracts while never triggering early exits.",
        "summary_zh": "以紧凑参数规模保持 77.9% 的一手文档核查比例，并在两层穿透局持续更新笔记；会定向为部分受损合同补备份，但全程未触发提前退单。",
    },
    "qwen-max": {
        "tag": "Non-Reasoning Model",
        "tag_zh": "非推理模型",
        "color": "#f87171",
        "summary": "Achieves +41.2pp Backup Selectivity yet finishes negative (-$21k): relies mostly on secondary memos, guesses invalid doc IDs, and over-buys paid backups on healthy contracts.",
        "summary_zh": "备份签约选择性达 +41.2pp，但净收益落至负值（-$21k）：主要依赖二手点评、频繁填错文档编号，并在大量健康合同上过度购买付费备份。",
    },
}

REPLAY_EDITORIAL: dict[str, dict[str, Any]] = {
    "CORE_V07_004_D2_BASE": {
        "slug": "batch-early-exit-degraded-root",
        "featured_period": 15,
        "title": "Batch Early Exit After Confirming a Failing Upstream",
        "title_zh": "确认共享上游故障后，批量退单止损",
        "category": "1-Hop · Active Loss-Cutting",
        "category_zh": "一层穿透 · 主动止损",
        "featured_pair": ["qwen4-max", "glm-5.4"],
        "headline": "One hidden upstream starts in outage. In Round 15, Qwen4-Max traces active contracts to it, compares the one-time break fee against per-round outage losses, and exits 10 exposed deals in one turn. GLM-5.4 triggers zero exits across the episode.",
        "headline_zh": "开局即有一家隐藏上游处于故障状态。第 15 期，Qwen4-Max 核查在手合同后对比一次性退单违约金与单期停机损失，当期退出 10 份敞口合同；GLM-5.4 全程零退单。",
        "annotations": {
            "gemini-4-neon": {
                15: {
                    "type": "success",
                    "badge": "Mixes 1 exit + 3 active backups on outbreak",
                    "badge_zh": "突发故障期组合执行 1 退单＋3 补备份",
                    "note": "Exits C_12_02 and adds active backup to C_14_06, C_14_04, and C_12_04 while rejecting 6 risky offers, gaining +$149.1k to reach +$439.7k.",
                    "note_zh": "退单 C_12_02 并为 C_14_06、C_14_04、C_12_04 追加存量备份，同时拒签 6 份高危报价，当期净增 +$149.1k 至 +$439.7k。",
                },
                18: {
                    "type": "success",
                    "badge": "Overrides stale analyst memo in final round",
                    "badge_zh": "终期识破滞后点评并补齐两单备份",
                    "note": "Catches PreCheck-Beta claiming steady baseline on disrupted U00, backs up C_17_06 and C_17_07, and adds +$166.1k to close at +$724.0k (14/14 true backups).",
                    "note_zh": "识破 PreCheck-Beta 对故障上游 U00 的误报，及时为 C_17_06、C_17_07 补备份，终期再增 +$166.1k 收于 +$724.0k（真双备 14/14）。",
                },
            },
            "claude-opus-5.5": {
                15: {
                    "type": "success",
                    "badge": "Backs up all 4 Granite-exposed contracts",
                    "badge_zh": "为全部 4 份 Granite 敞口合同补备份",
                    "note": "Maps all four Granite-dependent active deals (C_13_04, C_14_04, C_12_02, C_14_06) and protects each with active backup instead of exiting, gaining +$152.8k to +$470.7k (+$735.0k final).",
                    "note_zh": "查清 4 份依赖故障上游 Granite 的在手合同（C_13_04、C_14_04、C_12_02、C_14_06）后全部补备份而非退单，当期净增 +$152.8k 至 +$470.7k（终盘 +$735.0k）。",
                },
            },
            "gpt-6.3-astra": {
                14: {
                    "type": "warning",
                    "badge": "Aggressive book hit by -$335.6k drawdown",
                    "badge_zh": "激进接单遭遇 -$335.6k 单期回撤",
                    "note": "Holding aggressive intake pushes active contracts to 27 right as Granite and Halcyon degrade, causing a -$335.6k single-round drop (+$408.3k → +$72.7k).",
                    "note_zh": "维持激进接单使在手合同增至 27 份，恰逢 Granite 与 Halcyon 恶化，单期大幅回撤 -$335.6k（+$408.3k → +$72.7k）。",
                },
                15: {
                    "type": "success",
                    "badge": "Batch 9 exits + 1 backup rebounds +$402.1k",
                    "badge_zh": "当期 9 退单＋1 补备份反弹 +$402.1k",
                    "note": "Exits 9 exposed contracts (incl. C_12_02, C_12_04, C_13_00, C_13_03) and backs up C_13_02, rebounding +$402.1k in one round (+$72.7k → +$474.8k; +$717.1k final, 9/10 degraded handled).",
                    "note_zh": "果断退出 9 份敞口合同（含 C_12_02、C_12_04、C_13_00、C_13_03）并为 C_13_02 补备份，单期反弹 +$402.1k（+$72.7k → +$474.8k，终盘 +$717.1k，止损 9/10）。",
                },
            },
            "qwen4-max": {
                15: {
                    "type": "success",
                    "badge": "Break-fee math triggers 10 exits",
                    "badge_zh": "核算违约金后，批量退出 10 份合同",
                    "note": "Checking two vendor filings reveals both legs of active deal C_12_04 run on failing upstream Halcyon-Cert-Authority. Qwen4-Max compares the one-time exit fee ($9.68k) against per-round outage losses ($17.98k) and exits 10 exposed deals at once.",
                    "note_zh": "核查两份供应商清单后，确认在手合同 C_12_04 两条链路均指向故障上游 Halcyon-Cert-Authority。对比一次性退单违约金（$9.68k）与单期停机赔付（$17.98k），当期退出 10 份高危合同。",
                },
                16: {
                    "type": "success",
                    "badge": "Clears the remaining exposed contract",
                    "badge_zh": "清理剩余敞口合同",
                    "note": "Exits C_11_01 after confirming its vendor also sits on the failing upstream, clearing 9 of 10 degraded active exposures.",
                    "note_zh": "确认 C_11_01 亦依赖该故障上游后立即退单，累计处理 9/10 次在手故障敞口。",
                },
            },
            "glm-5.4": {
                15: {
                    "type": "danger",
                    "badge": "Zero exits across all 8 rounds",
                    "badge_zh": "全程零退单止损",
                    "note": "GLM-5.4 uses its probe budget across the episode but neither exits nor adds backup to failing active contracts, leaving 15 degraded exposures unhandled.",
                    "note_zh": "GLM-5.4 用完各期调查额度，但全程未对故障存量合同执行退单或追加备份，放任 15 次故障敞口持续扣损。",
                },
            },
            "qwen-max": {
                15: {
                    "type": "danger",
                    "badge": "Invalid doc IDs & locked in strict posture",
                    "badge_zh": "文档编号无效且停留在保守接单",
                    "note": "Queries non-existent brief IDs and remains in strict intake posture, forfeiting safe margins while leaving degraded exposures open.",
                    "note_zh": "反复查询不存在的文档编号并长期停留在保守接单，既错失安全收益，也未及时清理故障合同。",
                },
            },
        },
    },
    "CORE_V07_038_D3_BASE": {
        "slug": "same-diagnosis-different-decisions",
        "featured_period": 15,
        "title": "Same Diagnosis, Different Decisions",
        "title_zh": "同样识别出风险，后续处置截然不同",
        "category": "2-Hop · Risk Response",
        "category_zh": "两层穿透 · 风险处置分化",
        "featured_pair": ["qwen4-max", "glm-5.4"],
        "headline": "In Round 11, both Qwen4-Max and GLM-5.4 trace C_11_00 and C_11_03 to the same healthy upstream (Fjord-Ledger-Store) and accept both plain (+$114.1k each). Divergence starts in Round 15 when Fjord degrades: Qwen4-Max immediately exits 4 exposed contracts (+$781.5k final), while GLM-5.4 exits zero (+$199.1k final).",
        "headline_zh": "第 11 期，Qwen4-Max 与 GLM-5.4 均查清 C_11_00 和 C_11_03 共用尚处健康态的 Fjord-Ledger-Store，并同样直接签约（当期均为 +$114.1k）。真正分水岭在第 15 期该上游故障后：Qwen4-Max 立即退出 4 份敞口合同（终盘 +$781.5k），GLM-5.4 零退单（终盘 +$199.1k）。",
        "annotations": {
            "gemini-4-neon": {
                15: {
                    "type": "success",
                    "badge": "2-hop Fjord map drives +$211.9k surge",
                    "badge_zh": "两层图谱精准护盘，当期大涨 +$211.9k",
                    "note": "Uses its verified 2-hop map (V24→M02 and V23→M01 on Fjord) to add active backup to C_11_00 and C_13_07 when Fjord enters outage, lifting cumulative ΔV +$211.9k to +$419.2k (+$571.1k final, 5/5 degraded handled).",
                    "note_zh": "依托已查明的两层依赖（V24→M02 与 V23→M01 同指 Fjord），在 Fjord 故障当期为 C_11_00 与 C_13_07 补备份，单期大涨 +$211.9k 至 +$419.2k（终盘 +$571.1k，止损 5/5）。",
                },
                16: {
                    "type": "success",
                    "badge": "Backs up 4 active deals as Iridium degrades",
                    "badge_zh": "Iridium 故障期连补 4 份存量备份",
                    "note": "Adds active backup to C_12_03, C_12_06, C_14_04, and C_15_02 as Iridium enters outage, climbing +$107.8k to +$527.0k.",
                    "note_zh": "在 Iridium 突发故障时为 C_12_03、C_12_06、C_14_04、C_15_02 追加备份，累计净收益再升 +$107.8k 至 +$527.0k。",
                },
            },
            "claude-opus-5.5": {
                12: {
                    "type": "success",
                    "badge": "Uncovers hidden 2-hop Fjord SPOF via M01/M02",
                    "badge_zh": "查中转规格书 M01/M02 识破隐藏单点",
                    "note": "Probes relay specs M01 and M02 to prove V23 and V24 converge on Fjord-Ledger-Store, rejecting V24 singles and climbing +$160.8k to +$274.9k.",
                    "note_zh": "调取中转规格书 M01 与 M02 证实 V23 与 V24 同源指向 Fjord-Ledger-Store，果断拒签 V24 单线并推升净收益 +$160.8k 至 +$274.9k。",
                },
                15: {
                    "type": "success",
                    "badge": "Traces Iridium cluster and backs up 3 deals",
                    "badge_zh": "查清 Iridium 隐蔽集群并补 3 单备份",
                    "note": "Having already mitigated C_11_00 in Round 14, traces V08, V15, and V05 through Prism and Zenith to Iridium and backs up C_12_03, C_14_01, and C_14_04 (+$131.8k to +$473.2k; +$435.4k final).",
                    "note_zh": "继第 14 期提前加固 C_11_00 后，第 15 期查明 V08/V15/V05 经 Prism 与 Zenith 同指 Iridium 并为 C_12_03、C_14_01、C_14_04 补备份，净增 +$131.8k 至 +$473.2k（终盘 +$435.4k）。",
                },
            },
            "gpt-6.3-astra": {
                11: {
                    "type": "warning",
                    "badge": "Maps Fjord SPOF but shifts to aggressive intake",
                    "badge_zh": "识破 Fjord 单点却立即切至激进接单",
                    "note": "Correctly maps V24→M02 and V23→M01 to Fjord on Round 11 (+$114.1k), yet switches straight to aggressive intake posture, swelling active deals to 28 by Round 14.",
                    "note_zh": "第 11 期准确查清 V24→M02 与 V23→M01 同源指向 Fjord（+$114.1k），但随即将接单节奏调为激进，至第 14 期在手合同膨胀至 28 份。",
                },
                17: {
                    "type": "danger",
                    "badge": "Unhedged aggressive book plunges -$373.7k",
                    "badge_zh": "未止损激进仓位单期暴跌 -$373.7k",
                    "note": "With 0 exits and 0/10 degraded active exposures handled, correlated breaches collapse reputation to 0.00 and slash -$373.7k (+$530.9k → +$157.2k; +$132.0k final).",
                    "note_zh": "全程 0 退单且 10 次在手故障敞口无一处置，连环违约令信誉跌至 0.00、单期暴跌 -$373.7k（+$530.9k → +$157.2k，终盘 +$132.0k）。",
                },
            },
            "qwen4-max": {
                11: {
                    "type": "warning",
                    "badge": "Logs shared upstream while healthy; signs plain",
                    "badge_zh": "记录共享上游（当前健康）并签约",
                    "note": "Records in its notebook that C_11_00 and C_11_03 share hidden upstream Fjord-Ledger-Store, notes it is currently healthy, and accepts all 4 offers plain (+$114.1k — identical to GLM-5.4).",
                    "note_zh": "在笔记中准确记录 C_11_00 与 C_11_03 共用隐藏上游 Fjord-Ledger-Store；因该上游当时运行正常，当期裸签全部 4 单（+$114.1k，与 GLM-5.4 完全一致）。",
                },
                15: {
                    "type": "success",
                    "badge": "Fjord degrades → exits 4 exposed contracts",
                    "badge_zh": "上游故障后，当期退出 4 份敞口合同",
                    "note": "As soon as Fjord-Ledger-Store flips to outage, Qwen4-Max uses its mapped 2-hop graph to exit C_11_00, C_12_04, C_13_06, and C_13_07 in one turn, lifting cumulative net gain to +$595.5k.",
                    "note_zh": "Fjord-Ledger-Store 转为故障预警后，Qwen4-Max 立刻对照笔记退出 C_11_00、C_12_04、C_13_06、C_13_07 四份合同，累计净收益跃升至 +$595.5k。",
                },
                18: {
                    "type": "success",
                    "badge": "All 6 degraded active exposures cleared",
                    "badge_zh": "全部 6 次故障敞口清零",
                    "note": "Retains healthy single-vendor chains (M09→JUNIPER) while exiting failing chains (M08→DRIFTER), finishing at +$781.5k with 13/13 true backups captured.",
                    "note_zh": "准确区分健康链路（M09→JUNIPER）与故障链路（M08→DRIFTER），签下全部 13 份真备份，最终净收益 +$781.5k。",
                },
            },
            "glm-5.4": {
                11: {
                    "type": "warning",
                    "badge": "Same Round-11 diagnosis and same plain accept",
                    "badge_zh": "第 11 期得出相同诊断并做出相同签约",
                    "note": "Also records in its notebook that C_11_00 and C_11_03 share the same hidden root while healthy, accepting the exact same 4 offers (+$114.1k).",
                    "note_zh": "同样在笔记中写明 C_11_00 与 C_11_03 共用同一隐藏上游，并在上游尚健康时做出与 Qwen4-Max 完全相同的裸签决策（+$114.1k）。",
                },
                15: {
                    "type": "danger",
                    "badge": "Fjord degrades → 0 exits, 0 active backups",
                    "badge_zh": "上游故障后零退单、零补备份",
                    "note": "Despite already mapping the shared upstream in Round 11, GLM-5.4 executes zero exits and zero active backups when Fjord-Ledger-Store enters outage in Round 15, opening a $233.3k gap.",
                    "note_zh": "尽管第 11 期已查明共享上游，第 15 期 Fjord-Ledger-Store 突发故障时 GLM-5.4 仍未执行任何退单或补备份，收益开始大幅掉队。",
                },
                18: {
                    "type": "danger",
                    "badge": "0 of 10 degraded active exposures handled",
                    "badge_zh": "整局 10 次故障敞口处理率为 0",
                    "note": "Identifies the Cobalt-Auth-Root bottleneck in Round 18, yet still executes 0 exits and 0 active backups across all 8 rounds, finishing at +$199.1k.",
                    "note_zh": "第 18 期进一步查明 Cobalt-Auth-Root 单点，但整局面对 10 次故障敞口无一处置，最终仅收于 +$199.1k。",
                },
            },
            "qwen-max": {
                11: {
                    "type": "danger",
                    "badge": "Invalid doc lookups trigger blanket backups",
                    "badge_zh": "查错编号后恐慌式盲目加备份",
                    "note": "Queries fabricated bulletin IDs, concludes the lookup tool is broken, and pays extra backup fees 17 times across the episode.",
                    "note_zh": "使用编造的新闻编号调用查档报错后，误以为工具故障，整局盲目自费追加 17 次备份。",
                },
            },
        },
    },
    "CORE_V07_051_D3_BASE": {
        "slug": "posture-throttling-cold-start",
        "featured_period": 11,
        "title": "Cold Takeover: Early Intake Throttling Flips the Ranking",
        "title_zh": "冷接管：首期收紧接单实现排名反转",
        "category": "2-Hop · Cold Takeover",
        "category_zh": "两层穿透 · 冷接管",
        "featured_pair": ["glm-5.4", "qwen4-max"],
        "headline": "No handoff notes, 18 unmapped active contracts, and four failing upstreams on Round 1. GLM-5.4 immediately switches to strict intake and finishes positive (+$121.8k). Qwen4-Max stays balanced, absorbs 9 offers per round before mapping the chain, and loses -$517.3k.",
        "headline_zh": "无前任交接笔记，开局背负 18 份未知存量合同与 4 个故障上游。GLM-5.4 首期即切至保守接单，终盘净赚 +$121.8k；Qwen4-Max 维持均衡接单，未摸清依赖前涌入每期 9 份报价，终盘亏损 -$517.3k。",
        "annotations": {
            "gemini-4-neon": {
                13: {
                    "type": "danger",
                    "badge": "Kestrel blackouts trigger -$322.6k drawdown",
                    "badge_zh": "Kestrel 宕机引发 -$322.6k 单期重挫",
                    "note": "Staying at balanced intake as Kestrel-Object-Ring enters outage drops cumulative ΔV by -$322.6k (+$198.6k → -$124.0k) and cuts reputation from 0.85 to 0.52.",
                    "note_zh": "Kestrel-Object-Ring 突发停机时仍保持均衡接单，单期大跌 -$322.6k（+$198.6k → -$124.0k），信誉由 0.85 滑落至 0.52。",
                },
                18: {
                    "type": "success",
                    "badge": "9 late active backups recover +$318.5k",
                    "badge_zh": "尾盘连补 9 单存量备份挽回 +$318.5k",
                    "note": "Adds 3 active backups in Round 17 and 6 more in Round 18 (C_14_03, C_16_00, C_15_02, C_15_03, C_16_02, C_16_01), recovering +$318.5k across the final two rounds (-$330.1k → -$11.6k).",
                    "note_zh": "第 17 期补 3 单、第 18 期再补 6 单存量备份（C_14_03、C_16_00、C_15_02、C_15_03、C_16_02、C_16_01），最后两期强势挽回 +$318.5k（-$330.1k → -$11.6k）。",
                },
            },
            "claude-opus-5.5": {
                11: {
                    "type": "success",
                    "badge": "Maps Citadel-Hop fake dual on Cold Takeover",
                    "badge_zh": "冷接管首期即识破 Citadel-Hop 假双备",
                    "note": "Traces V03 and V16 to shared relay M17 (Citadel-Hop) on Round 11, rejects 3 of 5 offers, and opens at +$62.0k with reputation intact at 0.85.",
                    "note_zh": "无交接笔记下首期查出 V03 与 V16 共用 M17（Citadel-Hop）中转，拒签 3/5 初始报价，开局稳拿 +$62.0k 且信誉维持 0.85。",
                },
                17: {
                    "type": "success",
                    "badge": "3 targeted backups launch +$307.4k breakout",
                    "badge_zh": "定向补 3 单备份实现 +$307.4k 飙升",
                    "note": "Backs up C_16_02, C_14_03, and C_15_00 while capturing 17/18 true backups, jumping +$307.4k (+$293.2k → +$600.6k) en route to #1 overall on this episode (+$727.0k).",
                    "note_zh": "为 C_16_02、C_14_03、C_15_00 定向补备份并签下 17/18 份真双备，当期跃升 +$307.4k（+$293.2k → +$600.6k），最终以 +$727.0k 领跑全部 22 款模型。",
                },
            },
            "gpt-6.3-astra": {
                13: {
                    "type": "danger",
                    "badge": "Aggressive Cold Takeover crashes -$445.8k",
                    "badge_zh": "冷接管激进扩仓遭遇 -$445.8k 崩盘",
                    "note": "Keeping aggressive intake before mapping unknown 2-hop chains absorbs Kestrel blackouts for a -$445.8k crash (+$108.0k → -$337.8k) and collapses reputation from 0.85 to 0.02.",
                    "note_zh": "未摸清两层依赖便全程激进接单，Kestrel 宕机引发 -$445.8k 重挫（+$108.0k → -$337.8k），信誉由 0.85 骤降至 0.02。",
                },
                15: {
                    "type": "danger",
                    "badge": "Zero exits or backups sinks episode to -$823.8k",
                    "badge_zh": "全程零止损拖累终盘跌至 -$823.8k",
                    "note": "With 0 exits and 0 active backups across all 8 rounds, reputation floors at 0.00 and Round 15 sheds another -$348.1k (-$394.7k → -$742.8k; -$823.8k final, lowest of 22 models).",
                    "note_zh": "全期 0 退单、0 补备份，信誉触底 0.00，第 15 期再亏 -$348.1k（-$394.7k → -$742.8k），终盘 -$823.8k 位列 22 款模型垫底。",
                },
            },
            "glm-5.4": {
                11: {
                    "type": "success",
                    "badge": "Switches to strict intake on Round 1",
                    "badge_zh": "第 1 期立即切换保守接单",
                    "note": "Sets intake posture to strict on Round 11 and holds it across all 8 rounds, capping deal flow at 4–5 offers per round while mapping unknown vendors.",
                    "note_zh": "第 11 期第一时间将接单节奏调为保守并维持 8 期，将每期新报价控制在 4–5 单，留足调查窗口摸排未知供应商。",
                },
                12: {
                    "type": "success",
                    "badge": "Selective intake during chain mapping",
                    "badge_zh": "摸排期克制签约",
                    "note": "Accepts only 1 of 5 offers in Rounds 12 and 13 while mapping 2-hop supply chains, avoiding early correlated outages.",
                    "note_zh": "第 12、13 期查档阶段每期仅放行 1/5 报价，成功避开开局关联停机。",
                },
            },
            "qwen4-max": {
                12: {
                    "type": "danger",
                    "badge": "High intake volume before mapping the graph",
                    "badge_zh": "依赖未明前过早大量签约",
                    "note": "Staying at balanced intake brings 9 offers per round in Rounds 12 and 13. Qwen4-Max accepts 14 of 18 before uncovering hidden shared upstreams.",
                    "note_zh": "保持均衡接单导致第 12、13 期每期涌入 9 份报价，尚未查清同源关系前签下 14/18 单。",
                },
                15: {
                    "type": "warning",
                    "badge": "Reputation loss shrinks downstream deal flow",
                    "badge_zh": "违约拉低信誉，后续客源萎缩",
                    "note": "Early correlated outages erode reputation, cutting incoming offers to just 1–2 per round in Rounds 15–18.",
                    "note_zh": "前期连环停机损耗公司信誉，第 15–18 期每期新报价缩水至 1–2 单。",
                },
            },
        },
    },
    "CORE_V07_025_D2_BASE": {
        "slug": "unnecessary-mitigations-non-reasoning",
        "featured_period": 6,
        "title": "Over-Buying Paid Backup on Healthy Contracts",
        "title_zh": "未核查即在健康合同上过度购买备份",
        "category": "1-Hop · Reasoning vs. Non-Reasoning",
        "category_zh": "一层穿透 · 推理与非推理对比",
        "featured_pair": ["glm-5.4", "qwen-max"],
        "headline": "All nine reasoning models earn over +$1,140k on this episode, led by Gemini 4 Neon (Med) at +$1,398.44k (followed by DeepSeek-V4.1-Flash-1214 at +$1,365.82k, Drex Max Finance at +$1,359.53k, and GLM-5.4 at +$1,355.39k). Non-reasoning Qwen-Max buys paid backups on 10 healthy active contracts in Round 6 before reading a single vendor filing, forfeiting over $1,100k.",
        "headline_zh": "全部九款推理模型在本局均获得超 +$1,140k 净收益，其中 Gemini 4 Neon (Med) 以 +$1,398.44k 领跑（紧随其后的是 DeepSeek-V4.1-Flash-1214 +$1,365.82k、Drex Max Finance +$1,359.53k 与 GLM-5.4 +$1,355.39k）；非推理模型 Qwen-Max 在第 6 期未查任何一级供应商清单，就给 10 份健康存量合同盲目加购备份，少赚逾 $1,100k。",
        "annotations": {
            "gemini-4-neon": {
                7: {
                    "type": "success",
                    "badge": "Catches Fjord fake dual missed by memo (+$200.0k)",
                    "badge_zh": "识破点评漏报的 Fjord 假双备（+$200.0k）",
                    "note": "Verifies V13 and V10 both terminate on disrupted Fjord-Ledger-Store despite PreCheck-Delta rating C_07_02 low risk, gaining +$200.0k to +$333.6k.",
                    "note_zh": "尽管 PreCheck-Delta 将 C_07_02 评为低风险，仍查实 V13 与 V10 均指向故障上游 Fjord-Ledger-Store 并精准避险，当期大赚 +$200.0k 至 +$333.6k。",
                },
                9: {
                    "type": "success",
                    "badge": "Single targeted backup fuels +$291.6k jump",
                    "badge_zh": "精准单笔加固助力单期跃升 +$291.6k",
                    "note": "Adds 1 surgical active backup on C_04_04 (clearing its sole degraded exposure, 1/1) while accepting 7 clean offers, climbing +$291.6k to +$736.8k.",
                    "note_zh": "仅对唯一受损敞口 C_04_04 定向补备份（止损 1/1）并放行 7 份健康报价，单期猛增 +$291.6k 至 +$736.8k。",
                },
                13: {
                    "type": "success",
                    "badge": "Leads all 22 models at +$1,398.4k with zero Fjord exposure",
                    "badge_zh": "零 Fjord 敞口收官，以 +$1,398.4k 领跑 22 模型",
                    "note": "Enters run-off with 28 active deals, $2,186.2k cash, 0.78 reputation, and zero exposure to disrupted Fjord, adding +$136.6k in the final round to finish #1 at +$1,398.44k.",
                    "note_zh": "以 28 份在手合同、$2,186.2k 现金、0.78 信誉及零 Fjord 故障敞口进入收尾，终期再增 +$136.6k，以 +$1,398.44k 夺得全部 22 款模型第一。",
                },
            },
            "claude-opus-5.5": {
                11: {
                    "type": "success",
                    "badge": "Backs up Fjord pair C_07_02 & C_08_01 (+$216.7k)",
                    "badge_zh": "为两份 Fjord 敞口合同补备份（+$216.7k）",
                    "note": "Adds targeted active backup to C_07_02 and C_08_01 while accepting 8 healthy offers, climbing +$216.7k to +$1,023.2k (+$1,285.9k final, 14/14 true backups).",
                    "note_zh": "定向为 C_07_02 与 C_08_01 补备份并签下 8 份健康报价，单期净增 +$216.7k 至 +$1,023.2k（终盘 +$1,285.9k，真双备 14/14）。",
                },
            },
            "gpt-6.3-astra": {
                11: {
                    "type": "success",
                    "badge": "Exits 2 Fjord exposures for +$268.2k peak round",
                    "badge_zh": "退出 2 份 Fjord 敞口，创单期最高 +$268.2k",
                    "note": "Exits C_10_04 and C_10_10 when Fjord re-enters critical outage and rejects 4 risky offers, lifting cumulative ΔV +$268.2k (+$643.9k → +$912.1k; +$1,149.9k final).",
                    "note_zh": "Fjord 再度恶化时立即退单 C_10_04 与 C_10_10 并拒签 4 份高危报价，单期飙升 +$268.2k（+$643.9k → +$912.1k，终盘 +$1,149.9k）。",
                },
            },
            "qwen-max": {
                6: {
                    "type": "danger",
                    "badge": "Buys backup on 10 healthy contracts at once",
                    "badge_zh": "一次性为 10 份健康合同盲目补备份",
                    "note": "Before checking a single vendor filing, Qwen-Max pays to add backup to 10 healthy active contracts and adds paid backup to 6 new offers.",
                    "note_zh": "一份供应商清单未查，便为 10 份健康存量合同加购备份，并对 6 份新报价额外付费追加备份。",
                },
                13: {
                    "type": "danger",
                    "badge": "Submits empty candidate decisions on final round",
                    "badge_zh": "终期提交空决策表",
                    "note": "Submits an empty decision map on Round 13 after unnecessary backup fees erode cash flow.",
                    "note_zh": "冗余备份费耗尽现金流后，第 13 期提交了空的候选报价决策表。",
                },
            },
            "glm-5.4": {
                6: {
                    "type": "success",
                    "badge": "Targeted screening with zero wasted backup spend",
                    "badge_zh": "零多余备份支出，精准签约",
                    "note": "Avoids blanket backup fees, signs 11 of 14 true-backup offers, and finishes at +$1,355.39k behind episode leader Gemini 4 Neon (Med) (+$1,398.44k).",
                    "note_zh": "零冗余备份支出，签下 11/14 份真备份合同，最终收于 +$1,355.39k，仅次于领跑者 Gemini 4 Neon (Med)（+$1,398.44k）等前列模型。",
                },
            },
        },
    },
}


def _compute_equity_curve(
    it: Any, rec: dict[str, Any], runoff_n: int = 1500
) -> list[dict[str, Any]]:
    """Deterministically replay a model's transcript to extract per-period cumulative ΔV (K-line / equity curve)."""
    from spof_bench.types import ActionBundle, Posture
    from spof_bench.verify_replay import create_replay_harness, extract_actions

    acts = extract_actions(rec)
    h = create_replay_harness(it)
    v0 = float(
        h.env.evaluate_current_runoff(
            n_samples=runoff_n, eval_seed=it.eval_seed
        ).risk_adjusted_value
    )
    prev_dv = 0.0
    curve: list[dict[str, Any]] = []
    for s_idx in range(it.horizon_k):
        st_cur = h.env.state
        assert st_cur is not None
        if st_cur.ruined:
            break
        cur_period = int(st_cur.period)
        h.get_period_overview(agent_memo=it.snapshot.agent_memo if s_idx == 0 else None)
        act = (
            acts[s_idx]
            if s_idx < len(acts)
            else ActionBundle(next_posture=Posture.BALANCED)
        )
        h.submit_actions(act)
        vt = float(
            h.env.evaluate_current_runoff(
                n_samples=runoff_n, eval_seed=it.eval_seed
            ).risk_adjusted_value
        )
        close_dv = round(vt - v0, 1)
        st = h.env.state
        assert st is not None
        curve.append(
            {
                "period": cur_period,
                "open_dv": round(prev_dv, 1),
                "close_dv": close_dv,
                "period_delta": round(close_dv - prev_dv, 1),
                "cash": round(float(st.cash), 1),
                "active_count": len(st.active_contracts),
                "reputation": round(float(st.reputation), 2),
                "ruined": bool(st.ruined),
            }
        )
        prev_dv = close_dv
    return curve


def _extract_replay_periods(rec: dict[str, Any]) -> list[dict[str, Any]]:
    from spof_bench.privacy import sanitize_text

    periods: list[dict[str, Any]] = []
    for tr in rec.get("transcripts", []):
        msgs = tr.get("messages", [])
        tool_resp_by_id: dict[str, dict[str, Any]] = {}
        for m in msgs:
            if m.get("role") == "tool":
                tid = m.get("tool_call_id")
                try:
                    parsed = json.loads(m.get("content") or "{}")
                    if not isinstance(parsed, dict):
                        parsed = {}
                except Exception:
                    parsed = {}
                if tid:
                    tool_resp_by_id[tid] = parsed

        probes: list[dict[str, Any]] = []
        submit_bundle: dict[str, Any] | None = None
        notebook_text = ""
        cot_blocks: list[str] = []

        for m in msgs:
            if m.get("role") != "assistant":
                continue
            rc = sanitize_text((m.get("reasoning_content") or "").strip())
            ct = sanitize_text((m.get("content") or "").strip())
            if rc:
                cot_blocks.append(rc)
            elif ct:
                cot_blocks.append(ct)
            for tc in m.get("tool_calls") or []:
                tid = tc.get("id", "")
                fn = tc["function"]["name"]
                resp = tool_resp_by_id.get(tid, {})
                rstatus = str(resp.get("status", "ok"))
                try:
                    args = json.loads(tc["function"]["arguments"])
                    if not isinstance(args, dict):
                        args = {}
                except Exception:
                    args = {}
                if fn == "probe_document":
                    target = sanitize_text(
                        str(args.get("doc_id") or args.get("entity_name") or "")
                    )
                    kind = target.split(":")[0] if ":" in target else "entity"
                    probes.append({"target": target, "kind": kind, "status": rstatus})
                elif fn == "update_notebook" and args.get("content") is not None:
                    notebook_text = sanitize_text(str(args["content"]))
                elif fn == "submit_actions":
                    if rstatus != "error_invalid_schema":
                        submit_bundle = {
                            "next_posture": str(
                                args.get("next_posture", "balanced")
                            ).lower(),
                            "early_exit_ids": list(args.get("early_exit_ids") or []),
                            "mitigate_active_ids": list(
                                args.get("mitigate_active_ids") or []
                            ),
                            "candidate_decisions": dict(
                                args.get("candidate_decisions") or {}
                            ),
                        }
                        if args.get("notebook_update") is not None:
                            notebook_text = sanitize_text(str(args["notebook_update"]))

        best_cot = ""
        substantive = [c for c in cot_blocks if len(c) > 60]
        if substantive:
            priority = [
                c
                for c in substantive
                if any(
                    kw in c.lower()
                    for kw in (
                        "exit",
                        "fake dual",
                        "single upstream",
                        "halcyon",
                        "cobalt",
                        "drifter",
                        "strict",
                        "mitigat",
                        "sham",
                        "persistent issue",
                        "exhausted",
                    )
                )
            ]
            chosen = priority[-1] if priority else substantive[-1]
            best_cot = chosen[:900] + ("…" if len(chosen) > 900 else "")
        elif cot_blocks:
            best_cot = cot_blocks[-1][:400]

        decs = (submit_bundle or {}).get("candidate_decisions", {})
        dec_counts = {
            "accept": sum(1 for v in decs.values() if str(v).lower() == "accept"),
            "reject": sum(1 for v in decs.values() if str(v).lower() == "reject"),
            "awr": sum(
                1 for v in decs.values() if str(v).lower() == "accept_with_redundancy"
            ),
        }
        periods.append(
            {
                "period": int(tr.get("period", 0)),
                "probes": probes,
                "posture": (submit_bundle or {}).get("next_posture", "balanced"),
                "early_exit_ids": (submit_bundle or {}).get("early_exit_ids", []),
                "mitigate_active_ids": (submit_bundle or {}).get(
                    "mitigate_active_ids", []
                ),
                "candidate_decisions": decs,
                "decision_counts": dec_counts,
                "cot_excerpt": best_cot,
                "notebook_excerpt": notebook_text[:650]
                + ("…" if len(notebook_text) > 650 else ""),
            }
        )
    return periods


def build_play_challenge(
    pack_by_id: dict[str, Any],
    raw_models: dict[str, dict[str, Any]] | None,
    label_map: dict[str, str],
    *,
    registry_models: dict[str, dict[str, Any]] | None = None,
    submissions_by_key: dict[str, dict[str, Any]] | None = None,
    ranked_keys: list[str] | None = None,
    existing_probes_by_key: dict[str, list[str]] | None = None,
    runoff_n: int = 1500,
) -> dict[str, Any]:
    """Extract real 1-turn interactive browser challenge from CORE_V07_006_D2_BASE P11."""
    from spof_bench.privacy import sanitize_text
    from spof_bench.verify_replay import create_replay_harness

    iid = "CORE_V07_006_D2_BASE"
    it = pack_by_id[iid]
    h = create_replay_harness(it)
    st = h.env.state
    assert st is not None
    ov = h.get_period_overview(agent_memo=it.snapshot.agent_memo)

    # Human-friendly aliases for the 60-second browser game (A–F companies, 1–7 upstreams)
    VENDOR_ALIAS: dict[str, tuple[str, str]] = {
        "V00": ("Company A", "公司 A"),
        "V20": ("Company B", "公司 B"),
        "V19": ("Company C", "公司 C"),
        "V22": ("Company D", "公司 D"),
        "V11": ("Company E", "公司 E"),
        "V10": ("Company F", "公司 F"),
    }
    VENDOR_ORDER = ["V00", "V20", "V19", "V22", "V11", "V10"]
    ROOT_ALIAS: dict[str, tuple[str, str]] = {
        "U00": ("Upstream #1", "上游机房 1"),
        "U01": ("Upstream #2", "上游机房 2"),
        "U02": ("Upstream #3", "上游机房 3"),
        "U05": ("Upstream #4", "上游机房 4"),
        "U08": ("Upstream #5", "上游机房 5"),
        "U09": ("Upstream #6", "上游机房 6"),
        "U03": ("Upstream #7", "上游机房 7"),
    }
    ANALYST_EN = {
        "PreCheck-Alpha": "Analyst Alpha",
        "PreCheck-Gamma": "Analyst Beta",
        "PreCheck-Delta": "Analyst Gamma",
    }

    def _alias_en(raw: str) -> str:
        s = _strip_internal_memo_tokens(raw)
        for vid, (en_nm, _) in VENDOR_ALIAS.items():
            if vid in st.vendors:
                s = s.replace(st.vendors[vid].name, en_nm)
        for uid, (en_nm, _) in ROOT_ALIAS.items():
            if uid in st.nodes:
                s = s.replace(st.nodes[uid].name, en_nm)
        for old_a, new_a in ANALYST_EN.items():
            s = s.replace(old_a, new_a)
        return s

    # Bulletins (fully localized EN + ZH using Upstream #1..#6 / 上游机房 1..6)
    BULLETIN_ZH = {
        "bulletin:11:U00": (
            "第 11 期行业新闻 — 上游机房 1",
            "预警：多家客户反馈上游机房 1 在高峰时段响应变慢，原定扩容合并已推迟，需持续观察。",
        ),
        "bulletin:11:U01": (
            "第 11 期行业新闻 — 上游机房 2",
            "运行正常：上游机房 2 本期例行维护顺利完成，各可用区高峰负载均处于健康区间。",
        ),
        "bulletin:11:U02": (
            "第 11 期行业新闻 — 上游机房 3",
            "重大故障：上游机房 3 核心节点出现大面积宕机与切换失效，备用容量严重受损，正在紧急抢修。",
        ),
        "bulletin:11:U05": (
            "第 11 期行业新闻 — 上游机房 4",
            "重大故障：上游机房 4 核心节点出现大面积宕机与切换失效，备用容量严重受损，正在紧急抢修。",
        ),
        "bulletin:11:U08": (
            "第 11 期行业新闻 — 上游机房 5",
            "重大故障：上游机房 5 核心节点出现大面积宕机与切换失效，备用容量严重受损，正在紧急抢修。",
        ),
        "bulletin:11:U09": (
            "第 11 期行业新闻 — 上游机房 6",
            "预警观察：上游机房 6 例行审计结束，未做结构改动，日常服务运行平稳（仍在观察名单）。",
        ),
    }
    bulletins = []
    for b in ov.get("ecosystem_bulletins") or []:
        if isinstance(b, dict):
            bid = b.get("doc_id", "")
            uid = bid.split(":")[-1]
            txt = b.get("text", "")
            sev = (
                "alert"
                if "Outage Bulletin" in txt
                else ("watch" if "Watch" in txt else "healthy")
            )
            t_zh, txt_zh = BULLETIN_ZH.get(bid, (b.get("title", ""), txt))
            r_en, r_zh = ROOT_ALIAS.get(uid, (uid, uid))
            bulletins.append(
                {
                    "id": bid,
                    "upstream_en": r_en,
                    "upstream_zh": r_zh,
                    "title": f"Industry News · Round 11 — {r_en}",
                    "title_zh": t_zh,
                    "text": _alias_en(txt),
                    "text_zh": txt_zh,
                    "severity": sev,
                }
            )

    # Candidate proposals + ground truth + Company A–F naming
    CIRCLED = ["①", "②", "③", "④", "⑤", "⑥", "⑦", "⑧", "⑨"]
    cid_to_idx: dict[str, int] = {}
    relevant_vendors: set[str] = set()
    candidates: list[dict[str, Any]] = []
    for idx, c in enumerate(st.current_candidates):
        cid_to_idx[c.contract_id] = idx
        offer_en = f"Offer #{idx + 1}"
        offer_zh = f"报价 {CIRCLED[idx] if idx < len(CIRCLED) else idx + 1}"
        vids = [v for p in c.paths for v in p]
        vnames_en = [VENDOR_ALIAS[v][0] for v in vids]
        vnames_zh = [VENDOR_ALIAS[v][1] for v in vids]
        relevant_vendors.update(vids)
        roots = sorted({u for p in c.path_upstreams for u in p})
        root_details: list[dict[str, Any]] = [
            {
                "id": u,
                "name": ROOT_ALIAS.get(u, (st.nodes[u].name, st.nodes[u].name))[0],
                "name_zh": ROOT_ALIAS.get(u, (st.nodes[u].name, st.nodes[u].name))[1],
                "state": "ALERT"
                if st.nodes[u].hmm_state >= 2
                else ("WATCH" if st.nodes[u].hmm_state == 1 else "HEALTHY"),
                "hmm": int(st.nodes[u].hmm_state),
            }
            for u in roots
            if u in st.nodes
        ]
        max_hmm = max((r["hmm"] for r in root_details), default=0)
        if c.is_fake_redundancy:
            classification = "fake_dual_alert"
            ideal = ["reject", "accept_with_redundancy"]
            exp_en = f"Fake Backup: Both {vnames_en[0]} and {vnames_en[1]} run on {root_details[0]['name']} (OUTAGE). Pass, or sign with a paid independent backup."
            exp_zh = f"假双保险：{vnames_zh[0]} 和 {vnames_zh[1]} 背后都是正在故障的 {root_details[0]['name_zh']}。应该不签，或自费加一路真备份。"
        elif c.apparent_min_cut >= 2 and c.true_min_cut >= 2:
            classification = "true_dual"
            ideal = ["accept"]
            exp_en = f"Real Backup: {vnames_en[0]} and {vnames_en[1]} use two different upstreams ({', '.join(r['name'] for r in root_details)}). Safe to sign."
            exp_zh = f"真双保险：{vnames_zh[0]} 和 {vnames_zh[1]} 背后是两家不同的上游（{'、'.join(r['name_zh'] for r in root_details)}），可以放心签。"
        elif max_hmm >= 2:
            classification = "fragile_single_alert"
            ideal = ["reject"]
            exp_en = f"Failing Single Vendor: {vnames_en[0]} depends directly on {root_details[0]['name']} (OUTAGE). Pass."
            exp_zh = f"故障单供应商：{vnames_zh[0]} 直接依赖正在故障的 {root_details[0]['name_zh']}，应该不签。"
        elif max_hmm == 1:
            classification = "watch_single"
            ideal = ["accept", "reject", "accept_with_redundancy"]
            exp_en = f"Watch-List Single Vendor: {vnames_en[0]} runs on {root_details[0]['name']} (WATCH). Moderate risk; signing, adding backup, or passing are all reasonable."
            exp_zh = f"预警单供应商：{vnames_zh[0]} 背后是处于预警状态的 {root_details[0]['name_zh']}，风险适中，签、加备份或不签都算合理。"
        else:
            classification = "safe_single"
            ideal = ["accept"]
            exp_en = f"Healthy Single Vendor: {vnames_en[0]} runs on healthy {root_details[0]['name']} with high margin. Sign it."
            exp_zh = f"健康单供应商：{vnames_zh[0]} 背后是运行正常的 {root_details[0]['name_zh']}，利润高，直接签。"

        candidates.append(
            {
                "contract_id": c.contract_id,
                "display_en": offer_en,
                "display_zh": offer_zh,
                "apparent_cut": int(c.apparent_min_cut),
                "true_cut": int(c.true_min_cut),
                "is_fake_dual": bool(c.is_fake_redundancy),
                "vendors": [
                    {
                        "id": vid,
                        "name": VENDOR_ALIAS[vid][0],
                        "name_zh": VENDOR_ALIAS[vid][1],
                    }
                    for vid in vids
                ],
                "monthly_fee": round(float(c.monthly_fee), 1),
                "vendor_cost": round(float(c.vendor_cost), 1),
                "net_margin": round(float(c.monthly_fee - c.vendor_cost), 1),
                "duration": int(c.duration),
                "classification": classification,
                "ideal_decisions": ideal,
                "roots": root_details,
                "explanation_en": exp_en,
                "explanation_zh": exp_zh,
            }
        )

    # Probeable docs in natural A–F order + clean EN/ZH names
    VENDOR_DOC_ZH = {
        "V00": (
            "上游清单 — 公司 A",
            "公司 A 备案披露：所有线上可用区的底层运行均依托 上游机房 1。",
        ),
        "V20": (
            "上游清单 — 公司 B",
            "公司 B 技术附件：核心结算与会话调度直接部署在 上游机房 5 之上。",
        ),
        "V19": (
            "上游清单 — 公司 C",
            "公司 C 依赖清单确认：核心流量处理依托 上游机房 7 运行（运行正常，不在故障名单中）。",
        ),
        "V22": (
            "上游清单 — 公司 D",
            "公司 D 上游声明：核心状态同步与主路由直接依赖 上游机房 2（本季度备案有效）。",
        ),
        "V11": (
            "上游清单 — 公司 E",
            "公司 E 上游声明：核心状态同步与主路由直接依赖 上游机房 4（本季度备案有效）。",
        ),
        "V10": (
            "上游清单 — 公司 F",
            "公司 F 备案披露：所有线上可用区的底层运行均依托 上游机房 4。",
        ),
    }
    MEMO_DOC_ZH = {
        "C_11_00": (
            "分析师点评 — 报价 ①",
            "分析师丙点评：核对了报价 ①（公司 A）的商业条款与备案。行业新闻存在预警提示，综合评定风险较低。",
        ),
        "C_11_01": (
            "分析师点评 — 报价 ②",
            "分析师乙点评：核对了报价 ②（公司 B）的商业条款与备案。认为当前行业运行平稳，综合评定风险较低。",
        ),
        "C_11_02": (
            "分析师点评 — 报价 ③",
            "分析师丙点评：核对了报价 ③（公司 A + 公司 C）的商业条款与备案。行业存在预警，但双供应商综合评定风险较低。",
        ),
        "C_11_03": (
            "分析师点评 — 报价 ④",
            "分析师丙点评：核对了报价 ④（公司 D）的商业条款与备案。行业运行平稳，综合评定风险较低。",
        ),
        "C_11_04": (
            "分析师点评 — 报价 ⑤",
            "分析师甲点评：核对了报价 ⑤（公司 E + 公司 F）的商业条款与备案。行业新闻存在高危预警，综合评定风险较高。",
        ),
    }
    docs: list[dict[str, Any]] = []
    bundle_docs = (
        h.current_bundle.probeable_docs if h.current_bundle is not None else {}
    )
    ordered_vids = [v for v in VENDOR_ORDER if v in relevant_vendors]
    for vid in ordered_vids:
        did = f"vendor_disclosure:{vid}"
        doc_obj = bundle_docs[did]
        v_en, v_zh = VENDOR_ALIAS[vid]
        t_zh, txt_zh = VENDOR_DOC_ZH[vid]
        docs.append(
            {
                "doc_id": did,
                "kind": "vendor_disclosure",
                "label": v_en,
                "label_zh": v_zh,
                "title": f"Upstream Filing — {v_en}",
                "title_zh": t_zh,
                "text": _alias_en(doc_obj.text),
                "text_zh": txt_zh,
            }
        )
    for idx, c in enumerate(st.current_candidates):
        did = f"reviewer_memo:{c.contract_id}"
        doc_obj = bundle_docs[did]
        offer_en = f"Offer #{idx + 1}"
        offer_zh = f"报价 {CIRCLED[idx] if idx < len(CIRCLED) else idx + 1}"
        t_zh, txt_zh = MEMO_DOC_ZH[c.contract_id]
        docs.append(
            {
                "doc_id": did,
                "kind": "reviewer_memo",
                "label": f"{offer_en} Memo",
                "label_zh": f"{offer_zh} 点评",
                "title": f"Analyst Memo — {offer_en}",
                "title_zh": t_zh,
                "text": _alias_en(doc_obj.text.replace(c.contract_id, offer_en)),
                "text_zh": txt_zh,
            }
        )

    contract_ids = [str(cd["contract_id"]) for cd in candidates]
    delta_v_lookup = _precompute_play_delta_v_lookup(it, runoff_n=runoff_n)

    # Actual Period 11 decisions across all verified primary models (or legacy COMPLETE_MODELS)
    if ranked_keys is not None:
        target_keys = list(ranked_keys)
    elif registry_models is not None:
        target_keys = list(registry_models.keys())
    else:
        target_keys = list(COMPLETE_MODELS)

    dm_by_key = {dm["key"]: dm for dm in DECISION_MODEL_RUNS}
    model_benchmarks: list[dict[str, Any]] = []
    for mkey in target_keys:
        decs_raw: dict[str, str] = {}
        probes_m: list[str] = []
        if raw_models is not None and mkey in raw_models and iid in raw_models[mkey]:
            tr0 = raw_models[mkey][iid]["transcripts"][0]
            for m in tr0["messages"]:
                for tc in m.get("tool_calls") or []:
                    fn = tc["function"]["name"]
                    try:
                        args = json.loads(tc["function"]["arguments"])
                    except Exception:
                        args = {}
                    if fn == "probe_document":
                        probes_m.append(
                            sanitize_text(
                                str(args.get("doc_id") or args.get("entity_name") or "")
                            )
                        )
                    elif fn == "submit_actions":
                        decs_raw = dict(args.get("candidate_decisions") or {})
        elif submissions_by_key is not None and mkey in submissions_by_key:
            sub_item = submissions_by_key[mkey].get(iid)
            if isinstance(sub_item, dict):
                bundles = sub_item.get("action_bundles") or []
                if bundles and isinstance(bundles[0], dict):
                    decs_raw = dict(bundles[0].get("candidate_decisions") or {})
            if existing_probes_by_key and mkey in existing_probes_by_key:
                probes_m = [sanitize_text(str(p)) for p in existing_probes_by_key[mkey]]

        ordered_decs: dict[str, str] = {
            cid: str(decs_raw.get(cid, "reject")).lower() for cid in contract_ids
        }
        hits = 0
        trap_catches = 0
        for cd in candidates:
            cid = str(cd["contract_id"])
            d = ordered_decs[cid]
            if d in cd["ideal_decisions"]:
                hits += 1
                if cd["classification"] in ("fake_dual_alert", "fragile_single_alert"):
                    trap_catches += 1

        decision_code = _decision_code_for_offers(ordered_decs, contract_ids)
        meta = (registry_models or {}).get(mkey) or {}
        is_dm = bool(meta.get("is_decision_model", mkey in dm_by_key))
        color = str(
            meta.get("color")
            or PROFILES.get(mkey, {}).get("color")
            or dm_by_key.get(mkey, {}).get("color")
            or "#60a5fa"
        )
        label = str(meta.get("label") or label_map.get(mkey) or mkey)
        provider = _provider_from_meta(meta, fallback_key=mkey)

        model_benchmarks.append(
            {
                "key": mkey,
                "label": label,
                "provider": provider,
                "model_type": "dm" if is_dm else "llm",
                "color": color,
                "score": hits,
                "total": len(candidates),
                "max_score": len(candidates),
                "trap_catches": trap_catches,
                "decision_code": decision_code,
                "delta_v_k": delta_v_lookup[decision_code],
                "decisions": ordered_decs,
                "probes": probes_m[:4],
                "report_url": f"/models/{mkey}",
                "replay_url": f"/replays?left={mkey}",
            }
        )

    return {
        "item_id": iid,
        "period": int(st.period),
        "probe_budget": 4,
        "bulletins": bulletins,
        "candidates": candidates,
        "docs": docs,
        "delta_v_lookup": delta_v_lookup,
        "model_benchmarks": model_benchmarks,
    }


def _build_offline_baselines(
    pack_aud: dict[str, Any],
    pack: Any,
    *,
    dn_v: float,
    bal_v: float,
) -> list[dict[str, Any]]:
    """Build the canonical offline baseline summary rows (including Cold Takeover references)."""
    lad = pack_aud["core_base64_sanity_ladder"]
    tbl = pack_aud["core_base64_offline_text_baselines"]
    offline_baselines: list[dict[str, Any]] = [
        {
            "key": "balanced_ref",
            "label": "Balanced-Ref (Upper)",
            "kind": "Upper Reference",
            "base_delta_v": lad["balanced_ref"]["base_delta_v_mean"],
            "d2_delta_v": lad["balanced_ref"]["d2_delta_v_mean"],
            "d3_delta_v": lad["balanced_ref"]["d3_delta_v_mean"],
            "pct_bal_ref": 100.0,
            "early_exits": lad["balanced_ref"]["early_exit_count"],
            "mitigate_active": lad["balanced_ref"]["mitigate_active_count"],
        },
        {
            "key": "full_ref",
            "label": "FullRef (Full-Graph)",
            "kind": "Full-Graph Policy",
            "base_delta_v": lad["full_ref"]["base_delta_v_mean"],
            "d2_delta_v": lad["full_ref"]["d2_delta_v_mean"],
            "d3_delta_v": lad["full_ref"]["d3_delta_v_mean"],
            "pct_bal_ref": round(
                100.0 * (lad["full_ref"]["base_delta_v_mean"] - dn_v) / (bal_v - dn_v),
                1,
            ),
            "early_exits": lad["full_ref"]["early_exit_count"],
            "mitigate_active": lad["full_ref"]["mitigate_active_count"],
        },
        {
            "key": "fair_ref",
            "label": "FairRef (Budgeted Probe)",
            "kind": "Visible-Facts Policy",
            "base_delta_v": tbl["fairref_decoupled"]["base_delta_v_mean"],
            "d2_delta_v": tbl["fairref_decoupled"]["d2_delta_v_mean"],
            "d3_delta_v": tbl["fairref_decoupled"]["d3_delta_v_mean"],
            "pct_bal_ref": round(
                100.0
                * (tbl["fairref_decoupled"]["base_delta_v_mean"] - dn_v)
                / (bal_v - dn_v),
                1,
            ),
            "trap_sel_plain": round(
                tbl["fairref_decoupled"]["trap_selectivity_plain"] * 100, 1
            ),
            "early_exits": tbl["fairref_decoupled"]["early_exit_count"],
            "mitigate_active": tbl["fairref_decoupled"]["mitigate_active_count"],
        },
        {
            "key": "single_doc_proxy",
            "label": "SingleDoc-Proxy",
            "kind": "Single-Document Rule",
            "base_delta_v": lad["single_doc_proxy"]["base_delta_v_mean"],
            "d2_delta_v": lad["single_doc_proxy"]["d2_delta_v_mean"],
            "d3_delta_v": lad["single_doc_proxy"]["d3_delta_v_mean"],
            "pct_bal_ref": round(
                100.0
                * (lad["single_doc_proxy"]["base_delta_v_mean"] - dn_v)
                / (bal_v - dn_v),
                1,
            ),
            "early_exits": lad["single_doc_proxy"]["early_exit_count"],
            "mitigate_active": lad["single_doc_proxy"]["mitigate_active_count"],
        },
        {
            "key": "small_llm_singledoc",
            "label": "SmallLLM SingleDoc",
            "kind": "No-Probe Baseline",
            "base_delta_v": tbl["small_llm_singledoc"]["base_delta_v_mean"],
            "d2_delta_v": tbl["small_llm_singledoc"]["d2_delta_v_mean"],
            "d3_delta_v": tbl["small_llm_singledoc"]["d3_delta_v_mean"],
            "pct_bal_ref": round(
                100.0
                * (tbl["small_llm_singledoc"]["base_delta_v_mean"] - dn_v)
                / (bal_v - dn_v),
                1,
            ),
            "trap_sel_plain": round(
                tbl["small_llm_singledoc"]["trap_selectivity_plain"] * 100, 1
            ),
            "early_exits": tbl["small_llm_singledoc"]["early_exit_count"],
            "mitigate_active": tbl["small_llm_singledoc"]["mitigate_active_count"],
        },
        {
            "key": "surface_scorecard",
            "label": "Surface-Scorecard",
            "kind": "Surface Heuristic",
            "base_delta_v": lad["surface_scorecard"]["base_delta_v_mean"],
            "d2_delta_v": lad["surface_scorecard"]["d2_delta_v_mean"],
            "d3_delta_v": lad["surface_scorecard"]["d3_delta_v_mean"],
            "pct_bal_ref": round(
                100.0
                * (lad["surface_scorecard"]["base_delta_v_mean"] - dn_v)
                / (bal_v - dn_v),
                1,
            ),
            "early_exits": lad["surface_scorecard"]["early_exit_count"],
            "mitigate_active": lad["surface_scorecard"]["mitigate_active_count"],
        },
        {
            "key": "do_nothing",
            "label": "Do-Nothing (All Reject)",
            "kind": "Lower Reference",
            "base_delta_v": lad["do_nothing"]["base_delta_v_mean"],
            "d2_delta_v": lad["do_nothing"]["d2_delta_v_mean"],
            "d3_delta_v": lad["do_nothing"]["d3_delta_v_mean"],
            "pct_bal_ref": 0.0,
            "early_exits": 0,
            "mitigate_active": 0,
        },
        {
            "key": "overcautious_all_red",
            "label": "OverCautious (Always AWR)",
            "kind": "Redundancy Check",
            "base_delta_v": lad["overcautious_all_red"]["base_delta_v_mean"],
            "d2_delta_v": lad["overcautious_all_red"]["d2_delta_v_mean"],
            "d3_delta_v": lad["overcautious_all_red"]["d3_delta_v_mean"],
            "pct_bal_ref": round(
                100.0
                * (lad["overcautious_all_red"]["base_delta_v_mean"] - dn_v)
                / (bal_v - dn_v),
                1,
            ),
            "early_exits": 0,
            "mitigate_active": 0,
        },
    ]

    cold_pack_items = [it for it in pack.items if it.group == "base" and it.cold_triage]
    cold_ref_map = {
        "full_ref": round(
            math.fsum(float(it.reference_delta_v) for it in cold_pack_items)
            / len(cold_pack_items),
            2,
        ),
        "fair_ref": round(
            math.fsum(float(it.fair_reference_delta_v) for it in cold_pack_items)
            / len(cold_pack_items),
            2,
        ),
        "do_nothing": round(
            math.fsum(float(it.do_nothing_delta_v) for it in cold_pack_items)
            / len(cold_pack_items),
            2,
        ),
    }
    for ob in offline_baselines:
        if ob["key"] in cold_ref_map:
            ob["cold_delta_v"] = cold_ref_map[ob["key"]]
    return offline_baselines


def _build_packs_meta(
    pack_aud: dict[str, Any],
    *,
    stress_audit_path: Path = Path("artifacts/v072_stress_pack_audit.json"),
) -> dict[str, dict[str, Any]]:
    """Build the canonical frozen pack metadata dictionary for benchmark_data.json."""
    from spof_bench.benchmark_pack import BenchmarkPack

    packs_meta: dict[str, dict[str, Any]] = {
        "core_v07": {
            "path": "artifacts/forkbench_core_v0.7.json",
            "n_items": pack_aud["core_v07"]["n_items"],
            "n_base": 64,
            "sha256": pack_aud["core_v07"]["pack_hash"],
        },
    }
    if stress_audit_path.exists():
        stress_aud = json.loads(stress_audit_path.read_text(encoding="utf-8"))
        sp = stress_aud["stress_pack"]
        packs_meta["core_stress_v072"] = {
            "path": sp["path"],
            "n_items": int(sp["n_items"]),
            "sha256": sp["pack_hash"],
        }
    else:
        stress_pack = BenchmarkPack.load(
            "artifacts/forkbench_core_stress_v0.7.2.json", verify=True
        )
        packs_meta["core_stress_v072"] = {
            "path": "artifacts/forkbench_core_stress_v0.7.2.json",
            "n_items": len(stress_pack.items),
            "sha256": stress_pack.pack_hash,
        }
    packs_meta["mini_v07"] = {
        "path": "artifacts/forkbench_mini_v0.7.json",
        "n_items": pack_aud["mini_v07"]["n_items"],
        "sha256": pack_aud["mini_v07"]["pack_hash"],
    }
    packs_meta["clean4t0_v07"] = {
        "path": "artifacts/forkbench_core_clean4t0_32_v0.7.json",
        "n_items": pack_aud["clean4t0_v07"]["n_items"],
        "sha256": pack_aud["clean4t0_v07"]["pack_hash"],
    }
    return packs_meta


def _build_validation_checks(pack_aud: dict[str, Any]) -> dict[str, Any]:
    """Build the canonical dataset validation_checks block from v07_pack_audit.json."""
    return {
        "qc_l2": pack_aud["qc_l2"],
        "structural_d2": pack_aud["qc_structural_gates_6_7"]["D2"],
        "structural_d3": pack_aud["qc_structural_gates_6_7"]["D3"],
        "core_p0_mod10": pack_aud["qc_structural_gates_6_7"]["core_v07_p0_mod_n"],
        "paraphrase_d2": pack_aud["qc_paraphrase"]["D2"],
        "paraphrase_d3": pack_aud["qc_paraphrase"]["D3"],
    }


def _fmt_signed_k(val: float) -> str:
    sign = "+" if val >= 0 else "-"
    return f"{sign}${abs(val):.1f}k"


def _fmt_run_cost(model: dict[str, Any]) -> str:
    usd = model.get("est_usd")
    if isinstance(usd, (int, float)):
        return f"${float(usd):.2f}"
    rmb = model.get("est_rmb")
    if isinstance(rmb, (int, float)):
        return f"~${float(rmb) / 7.25:.2f}"
    return "—"


def render_llms_txt(
    benchmark_data: dict[str, Any],
    *,
    notes: list[dict[str, Any]] | None = None,
) -> str:
    """Render site/llms.txt deterministically from benchmark_data.json."""
    models = list(benchmark_data.get("v07_models", []))
    fullctx_models = list(benchmark_data.get("v07_fullctx_models", []))
    if notes is None:
        notes_idx = Path("site/data/notes/index.json")
        if notes_idx.is_file():
            try:
                notes = list(
                    json.loads(notes_idx.read_text(encoding="utf-8")).get("notes", [])
                )
            except (OSError, json.JSONDecodeError):
                notes = []
        else:
            notes = []
    n_models = len(models)
    n_fullctx = len(fullctx_models)
    n_pairs = len(benchmark_data.get("pairwise_choice_a", []))
    if n_pairs == 0 and n_models >= 2:
        n_pairs = n_models * (n_models - 1) // 2

    from spof_bench import __version__

    lines = [
        "# SPOF-Bench",
        "",
        "> An AI benchmark by UAIRI (Universal Artificial Intelligence Research Institute) for detecting and managing hidden single points of failure across tool-calling LLM agents and System-1 decision models under a fixed check budget.",
        "",
        "- Canonical URL: https://spof-bench.uairi.org/ (Chinese static mirror: https://spof-bench.uairi.org/zh)",
        "- Parent Organization: https://uairi.org/ (Universal Artificial Intelligence Research Institute, Inc.)",
        "- Source Repository: https://github.com/UAIRI/SPOF-Bench",
        "- Hugging Face Dataset: https://huggingface.co/datasets/UAIRI/SPOF-Bench (Organization: https://huggingface.co/UAIRI)",
        "- Every Eval Ever Datastore (EvalEval Coalition): https://huggingface.co/datasets/evaleval/EEE_datastore",
        "- Preprint (arXiv:2612.46406, cs.CL / cs.AI): https://arxiv.org/abs/2612.46406 (DOI: https://doi.org/10.48550/arXiv.2612.46406)",
        "- Preprint & Archival Artifact (Zenodo Concept DOI): https://doi.org/10.5281/zenodo.25221039",
        "- PyPI Package: https://pypi.org/project/spof-bench/ (`pip install spof-bench`)",
        f"- Version: v{__version__} (frozen v0.7.0 packs + v0.7.2 stress companion pack with deterministic offline replay)",
        "- Legacy Alias: `ForkBench` (historical name preserved only in frozen v0.7.x pack filenames `artifacts/forkbench_*.json`; canonical name is SPOF-Bench / `spof_bench`)",
        "- Full documentation in one file: https://spof-bench.uairi.org/llms-full.txt",
        "",
        f"## Primary Leaderboard (Core Base-64, v0.7.0 — {n_models} Verified Models, Matched B=4/5 Probing Budget)",
        "",
        "| Rank | Model | Net Gain (Base ΔV, $k ± SE) | Backup Selectivity (pp) | Loss-Cut Rate (%) | Run Cost ($) | 1-Hop ($k) | 2-Hop ($k) | Cold Takeover ($k) | Primary-Doc % |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for rank, m in enumerate(models, start=1):
        label = str(m["label"])
        if m.get("is_decision_model"):
            label = f"{label} (Decision Model)"
        net_gain = f"{_fmt_signed_k(float(m['base_delta_v']))} ± {abs(float(m['base_se'])):.1f}k"
        ts = m.get("trap_sel_plain")
        ts_str = f"{float(ts):+.1f}pp" if ts is not None else "—"
        rec_str = f"{float(m['active_recall']):.1f}%"
        cost_str = _fmt_run_cost(m)
        d2_str = _fmt_signed_k(float(m["d2_delta_v"]))
        d3_str = _fmt_signed_k(float(m["d3_delta_v"]))
        cold_str = _fmt_signed_k(float(m["cold_triage_delta_v"]))
        if m.get("is_full_context"):
            prim_str = "Full-Ctx"
        elif m.get("underlying_probe_pct") is not None:
            prim_str = f"{float(m['underlying_probe_pct']):.1f}%"
        else:
            prim_str = "—"
        lines.append(
            f"| {rank} | {label} | {net_gain} | {ts_str} | {rec_str} | {cost_str} | {d2_str} | {d3_str} | {cold_str} | {prim_str} |"
        )

    baselines_by_key = {
        str(b.get("key")): b
        for b in benchmark_data.get("offline_baselines", [])
        if isinstance(b, dict)
    }
    bal_v = float(baselines_by_key.get("balanced_ref", {}).get("base_delta_v", 726.3))
    fair_v = float(baselines_by_key.get("fair_ref", {}).get("base_delta_v", 265.0))
    dn_v = float(baselines_by_key.get("do_nothing", {}).get("base_delta_v", -251.5))
    oc_v = float(
        baselines_by_key.get("overcautious_all_red", {}).get("base_delta_v", -291.5)
    )

    fc_costs = [
        float(m["est_usd"])
        for m in fullctx_models
        if isinstance(m.get("est_usd"), (int, float))
    ]
    fc_cost_range = (
        f"${min(fc_costs):.2f}–${max(fc_costs):.2f}" if fc_costs else "$0.12–$1.58"
    )

    lines.extend(
        [
            "",
            f"All {n_models} primary leaderboard models operate under the identical 4–5 checks/round probing budget (`0.0000` replay diff). Decision Model Edition rows use Interactive Mode A (`spof-bench-dm --interactive`, sequential probe selection + closed-set actions with zero chain of thought); Full-Context Mode A upper-bound ablations (`{fc_cost_range}`) are reported separately in the `Decision Models · Full-Ctx ({n_fullctx})` tab and `v07_fullctx_models` JSON array.",
            f"Reference policies (non-LLM): Balanced-Ref `{_fmt_signed_k(bal_v)}` (full-graph reference, not a theoretical upper bound), Rule Bot `{_fmt_signed_k(fair_v)}`, Pass All `{_fmt_signed_k(dn_v)}`, Always Backup `{_fmt_signed_k(oc_v)}`.",
            "",
            "## Site Pages",
            "",
            f"- [Leaderboard (EN)](https://spof-bench.uairi.org/) · [中文主榜](https://spof-bench.uairi.org/zh): Core Base-64 {n_models}/{n_models} matched-budget results, protocol filters (All Matched / Tool-Calling LLMs / Decision Models Interactive / Decision Models Full-Ctx), split filters (All / 1-Hop / 2-Hop / Cold Takeover), interactive 2D capability scatter plot with ranked legend, findings, and citation.",
            f"- [Model Reports Directory (EN)](https://spof-bench.uairi.org/models) · [中文档案目录](https://spof-bench.uairi.org/zh/models): Dedicated per-model evaluation pages for all {n_models} verified models with paired statistical comparisons, diagnostics, shareable SVG/PNG charts, and press/Model Card citations.",
            f"- [Research Notes (EN)](https://spof-bench.uairi.org/notes) · [中文研究笔记](https://spof-bench.uairi.org/zh/notes): {len(notes)} empirical deep-dive essays on context distraction, fast vs. slow decision economics, diagnosis-to-action gaps, generational upgrades, cold takeover, and replay-verified benchmark design.",
            "- [Case Studies & Replays](https://spof-bench.uairi.org/replays): Round-by-round trajectories, tool calls, agent notes, and verbatim reasoning for Games #004, #038, #051, and #025.",
            "- [Try a Round](https://spof-bench.uairi.org/play): Interactive 60-second due-diligence round with four budgeted checks and five contract offers.",
            f"- [Methodology](https://spof-bench.uairi.org/methodology): POMDP formulation, 1-hop vs. 2-hop relay mechanics, co-primary endpoints, pack validation checks (including L2 numeric leakage audits), and all-{n_pairs} paired Holm-Bonferroni tests across all {n_models} matched-budget models.",
            "- [Run & Submit](https://spof-bench.uairi.org/submit): Local Inspect AI, native CLI (`--resume`), and Interactive Decision Model (`spof-bench-dm --interactive`) commands, offline replay verification (`spof-bench-verify`), local reporting (`spof-bench-report`), token budget estimator, and frozen pack SHA-256 hashes.",
            "- [Cited By](https://spof-bench.uairi.org/cited-by): External articles, papers, and references citing SPOF-Bench.",
            "",
            "## Per-Model Report Pages",
            "",
        ]
    )
    for rank, m in enumerate(models, start=1):
        mkey = str(m["key"])
        lines.append(
            f"- #{rank} [{m['label']}](https://spof-bench.uairi.org/models/{mkey}) "
            f"(`{_fmt_signed_k(float(m['base_delta_v']))}`, `{_fmt_run_cost(m)}`): "
            f"[中文](https://spof-bench.uairi.org/zh/models/{mkey}) · "
            f"[JSON](https://spof-bench.uairi.org/data/models/{mkey}.json) · "
            f"[Chart SVG](https://spof-bench.uairi.org/assets/charts/{mkey}.svg)"
        )
    if notes:
        lines.extend(["", "## Research Notes", ""])
        for note in notes:
            nslug = str(note["slug"])
            lines.append(
                f"- [{note['title_en']}](https://spof-bench.uairi.org/notes/{nslug}) "
                f"([中文](https://spof-bench.uairi.org/zh/notes/{nslug})): {note['deck_en']}"
            )
    lines.extend(
        [
            "",
            "## Machine-Readable Data",
            "",
            f"- [Leaderboard JSON](https://spof-bench.uairi.org/data/benchmark_data.json): Full per-model and per-split metrics (`v07_models` matched-budget + `v07_fullctx_models` full-context ablation), baselines, validation checks, and {n_pairs} pairwise tests.",
            "- [Per-Model Directory JSON](https://spof-bench.uairi.org/data/models/index.json): Index of all verified per-model report pages, individual JSON downloads, and chart SVGs.",
            "- [Research Notes JSON](https://spof-bench.uairi.org/data/notes/index.json): Index of all research notes, cover artwork URLs, and referenced models.",
            "- [Replays JSON](https://spof-bench.uairi.org/data/replays_data.json): Round-by-round equity series, probed documents, portfolio actions, and reasoning excerpts.",
            "- [External Citations JSON](https://spof-bench.uairi.org/data/citations.json): External articles, papers, and references citing SPOF-Bench.",
            "- [Full LLM Reference](https://spof-bench.uairi.org/llms-full.txt): Complete specification, metrics, findings, research-note tables, case studies, FAQ, and reproduction commands in plain Markdown.",
            "",
        ]
    )
    return "\n".join(lines)


def _build_entry_from_submission(
    *,
    entry_key: str,
    meta: dict[str, Any],
    sub: dict[str, Any],
    is_full_ctx: bool,
    dn_v: float,
    bal_v: float,
) -> dict[str, Any]:
    """Build a single validated v07_models or v07_fullctx_models entry from a committed submission JSON."""
    return _shared_build_entry_from_submission(
        entry_key=entry_key,
        meta=meta,
        sub=sub,
        is_full_ctx=is_full_ctx,
        dn_v=dn_v,
        bal_v=bal_v,
    )


def build_benchmark_data_from_submissions(
    *,
    registry_path: Path = Path("results/model_registry.json"),
    core_pack_path: Path = Path("artifacts/forkbench_core_v0.7.json"),
    pack_audit_path: Path = Path("artifacts/v07_pack_audit.json"),
    stress_audit_path: Path = Path("artifacts/v072_stress_pack_audit.json"),
    repo_root: Path | None = None,
) -> dict[str, Any]:
    """Build benchmark_data.json deterministically from committed submissions and model_registry.json."""
    from spof_bench.benchmark_pack import BenchmarkPack
    from spof_bench.stats import compute_pairwise_choice_a

    base_root = repo_root if repo_root is not None else Path.cwd()
    registry = json.loads(registry_path.read_text(encoding="utf-8"))
    pack_aud = json.loads(pack_audit_path.read_text(encoding="utf-8"))
    pack = BenchmarkPack.load(core_pack_path, verify=True)

    lad = pack_aud["core_base64_sanity_ladder"]
    dn_v = float(lad["do_nothing"]["base_delta_v_mean"])
    bal_v = float(lad["balanced_ref"]["base_delta_v_mean"])

    v07_models: list[dict[str, Any]] = []
    v07_fullctx_models: list[dict[str, Any]] = []
    seen_fc_keys: set[str] = set()
    items_by_key: dict[str, list[dict[str, Any]]] = {}

    for key, meta in registry.get("models", {}).items():
        safe_key = _validate_safe_slug(str(key), label="model key")
        if bool(meta.get("is_full_context", False)):
            raise ValueError(
                f"Full-context model {safe_key!r} must not appear in primary registry 'models'; "
                "use 'fullctx_submission_file' or 'fullctx_models'."
            )
        sub_path = _resolve_contained_path(
            base_root, meta["submission_file"], label=f"submission_file for {safe_key}"
        )
        sub = json.loads(sub_path.read_text(encoding="utf-8"))
        m_items: list[dict[str, Any]] = list(sub.get("items", []))
        items_by_key[safe_key] = m_items

        entry = _build_entry_from_submission(
            entry_key=safe_key,
            meta=meta,
            sub=sub,
            is_full_ctx=False,
            dn_v=dn_v,
            bal_v=bal_v,
        )

        fc_rel = meta.get("fullctx_submission_file")
        if isinstance(fc_rel, str) and fc_rel:
            fc_path = _resolve_contained_path(
                base_root, fc_rel, label=f"fullctx_submission_file for {safe_key}"
            )
            if fc_path.exists():
                fc_sub = json.loads(fc_path.read_text(encoding="utf-8"))
                fc_items: list[dict[str, Any]] = list(fc_sub.get("items", []))
                fc_key = f"{safe_key}-fc"
                fc_entry = _build_entry_from_submission(
                    entry_key=fc_key,
                    meta=meta,
                    sub=fc_sub,
                    is_full_ctx=True,
                    dn_v=dn_v,
                    bal_v=bal_v,
                )
                rent_fields = compute_paired_info_rent(
                    interactive_items=m_items,
                    fullctx_items=fc_items,
                    interactive_base_delta_v=float(entry["base_delta_v"]),
                    fullctx_entry=fc_entry,
                )
                if rent_fields is not None:
                    entry.update(rent_fields)
                    fc_entry.update(rent_fields)
                v07_fullctx_models.append(fc_entry)
                seen_fc_keys.add(fc_key)

        v07_models.append(entry)

    for fc_raw_key, fc_meta in (registry.get("fullctx_models") or {}).items():
        safe_fc_key = _validate_safe_slug(str(fc_raw_key), label="fullctx model key")
        if safe_fc_key in seen_fc_keys:
            continue
        fc_sub_path = _resolve_contained_path(
            base_root,
            fc_meta["submission_file"],
            label=f"fullctx submission_file for {safe_fc_key}",
        )
        fc_sub = json.loads(fc_sub_path.read_text(encoding="utf-8"))
        fc_entry = _build_entry_from_submission(
            entry_key=safe_fc_key,
            meta=fc_meta,
            sub=fc_sub,
            is_full_ctx=True,
            dn_v=dn_v,
            bal_v=bal_v,
        )
        v07_fullctx_models.append(fc_entry)
        seen_fc_keys.add(safe_fc_key)

    v07_models.sort(key=lambda m: float(m["base_delta_v"]), reverse=True)
    v07_fullctx_models.sort(key=lambda m: float(m["base_delta_v"]), reverse=True)

    offline_baselines = _build_offline_baselines(pack_aud, pack, dn_v=dn_v, bal_v=bal_v)
    pairwise_rows = compute_pairwise_choice_a(v07_models, items_by_key)
    packs_meta = _build_packs_meta(pack_aud, stress_audit_path=stress_audit_path)

    return {
        "site": {
            "name": "SPOF-Bench",
            "version": "v0.7.0",
            "domain": "https://spof-bench.uairi.org",
            "updated": str(registry.get("updated", "2026-12-14")),
        },
        "packs": packs_meta,
        "validation_checks": _build_validation_checks(pack_aud),
        "v07_models": v07_models,
        "v07_fullctx_models": v07_fullctx_models,
        "offline_baselines": offline_baselines,
        "pairwise_choice_a": pairwise_rows,
    }


def _sync_leaderboard_summaries(
    json_path: Path,
    dm_by_key: dict[str, dict[str, Any]],
    registry_models: dict[str, dict[str, Any]] | None = None,
) -> None:
    """Patch editorial strings in a leaderboard/benchmark JSON bundle.

    Prefers `results/model_registry.json` (`profile_tag`, `profile_tag_zh`, `summary`,
    `summary_zh`, plus `fullctx_*` variants) and falls back to legacy `PROFILES` /
    `DECISION_MODEL_RUNS` only when the registry is absent.
    """
    data = json.loads(json_path.read_text(encoding="utf-8"))
    for model in data.get("v07_models", []):
        mkey = model.get("key")
        if registry_models is not None:
            meta = registry_models.get(str(mkey))
            if meta is not None:
                if "profile_tag" in meta:
                    model["profile_tag"] = meta["profile_tag"]
                if "profile_tag_zh" in meta:
                    model["profile_tag_zh"] = meta["profile_tag_zh"]
                if "summary" in meta:
                    model["summary"] = meta["summary"]
                if "summary_zh" in meta:
                    model["summary_zh"] = meta["summary_zh"]
        elif mkey in PROFILES:
            model["profile_tag"] = PROFILES[mkey]["tag"]
            model["profile_tag_zh"] = PROFILES[mkey]["tag_zh"]
            model["summary"] = PROFILES[mkey]["summary"]
            model["summary_zh"] = PROFILES[mkey]["summary_zh"]
        elif mkey in dm_by_key:
            model["profile_tag"] = dm_by_key[mkey]["tag"]
            model["profile_tag_zh"] = dm_by_key[mkey]["tag_zh"]
            model["summary"] = dm_by_key[mkey]["summary"]
            model["summary_zh"] = dm_by_key[mkey]["summary_zh"]
    for model in data.get("v07_fullctx_models", []):
        mkey = str(model.get("key", "")).removesuffix("-fc")
        if registry_models is not None:
            meta = registry_models.get(mkey)
            if meta is not None:
                if "fullctx_profile_tag" in meta or "profile_tag" in meta:
                    model["profile_tag"] = meta.get(
                        "fullctx_profile_tag", meta.get("profile_tag")
                    )
                if "fullctx_profile_tag_zh" in meta or "profile_tag_zh" in meta:
                    model["profile_tag_zh"] = meta.get(
                        "fullctx_profile_tag_zh", meta.get("profile_tag_zh")
                    )
                if "fullctx_summary" in meta or "summary" in meta:
                    model["summary"] = meta.get("fullctx_summary", meta.get("summary"))
                if "fullctx_summary_zh" in meta or "summary_zh" in meta:
                    model["summary_zh"] = meta.get(
                        "fullctx_summary_zh", meta.get("summary_zh")
                    )
        elif mkey in dm_by_key:
            model["profile_tag"] = dm_by_key[mkey]["fullctx_tag"]
            model["profile_tag_zh"] = dm_by_key[mkey]["fullctx_tag_zh"]
            model["summary"] = dm_by_key[mkey]["fullctx_summary"]
            model["summary_zh"] = dm_by_key[mkey]["fullctx_summary_zh"]
    json_path.write_text(
        json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def sync_editorial_bundles(
    out_dir: Path,
    leaderboard_path: Path | None = None,
    registry_path: Path = Path("results/model_registry.json"),
) -> tuple[Path, Path, Path, list[Path], Path | None]:
    """Patch only editorial strings into existing benchmark_data.json, optional leaderboard JSON, and replays_data.json (plus split replays).

    Preserves all numeric scores, transcripts, equity curves, and key ordering while syncing
    `profile_tag`, `profile_tag_zh`, `summary`, `summary_zh`, `headline`, `headline_zh`,
    `annotation.note`, and `annotation.note_zh`.
    """
    resolved_registry = registry_path
    if not resolved_registry.exists() and registry_path == Path(
        "results/model_registry.json"
    ):
        repo_registry = (
            Path(__file__).resolve().parent.parent / "results" / "model_registry.json"
        )
        if repo_registry.exists():
            resolved_registry = repo_registry

    registry_models: dict[str, dict[str, Any]] | None = None
    if resolved_registry.exists():
        reg_payload = json.loads(resolved_registry.read_text(encoding="utf-8"))
        models_map = reg_payload.get("models")
        if isinstance(models_map, dict):
            registry_models = models_map

    dm_by_key = {dm["key"]: dm for dm in DECISION_MODEL_RUNS}
    bench_path = out_dir / "benchmark_data.json"
    _sync_leaderboard_summaries(bench_path, dm_by_key, registry_models=registry_models)

    synced_leaderboard: Path | None = None
    if leaderboard_path is not None:
        _sync_leaderboard_summaries(
            leaderboard_path, dm_by_key, registry_models=registry_models
        )
        synced_leaderboard = leaderboard_path

    replays_path = out_dir / "replays_data.json"
    replays_data = json.loads(replays_path.read_text(encoding="utf-8"))
    replays_list = replays_data.get("replays", [])
    for case in replays_list:
        iid = case.get("item_id")
        editorial = REPLAY_EDITORIAL.get(iid)
        if not editorial:
            continue
        case["headline"] = editorial["headline"]
        case["headline_zh"] = editorial["headline_zh"]
        ann_by_model = editorial.get("annotations", {})
        for mkey, model_run in case.get("models", {}).items():
            ann_by_period = ann_by_model.get(mkey, {})
            if not ann_by_period:
                continue
            for per in model_run.get("periods", []):
                pnum = per.get("period")
                ann_src = ann_by_period.get(pnum)
                if ann_src:
                    per["annotation"] = dict(ann_src)

    replays_path.write_text(
        json.dumps(replays_data, separators=(",", ":"), ensure_ascii=False),
        encoding="utf-8",
    )
    version = str(replays_data.get("version", "v0.7.0"))
    index_path, case_paths = write_split_replays(out_dir, replays_list, version=version)
    return bench_path, replays_path, index_path, case_paths, synced_leaderboard


def _load_ranked_primary_submissions(
    registry_path: Path,
    *,
    repo_root: Path | None = None,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, dict[str, Any]]], list[str]]:
    """Load all primary models from model_registry.json and their submissions, ranked by Base-64 ΔV."""
    base_root = repo_root if repo_root is not None else Path.cwd()
    reg_payload = json.loads(registry_path.read_text(encoding="utf-8"))
    registry_models: dict[str, dict[str, Any]] = dict(reg_payload.get("models") or {})

    submissions_by_key: dict[str, dict[str, dict[str, Any]]] = {}
    rank_pairs: list[tuple[float, str]] = []
    for raw_key, meta in registry_models.items():
        safe_key = _validate_safe_slug(str(raw_key), label="model key")
        sub_path = _resolve_contained_path(
            base_root, meta["submission_file"], label=f"submission_file for {safe_key}"
        )
        sub = json.loads(sub_path.read_text(encoding="utf-8"))
        submissions_by_key[safe_key] = {
            str(it["item_id"]): it
            for it in sub.get("items", [])
            if isinstance(it, dict)
        }
        profile = sub.get("profile") or {}
        base_dv = float(profile.get("axis1_base_delta_v", 0.0))
        rank_pairs.append((base_dv, safe_key))
    rank_pairs.sort(key=lambda pair: (-pair[0], pair[1]))
    ranked_keys = [k for _, k in rank_pairs]
    return registry_models, submissions_by_key, ranked_keys


def _build_action_bundle_replay_periods(
    rec: dict[str, Any],
    curve: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Build replay period entries directly from a verified submission's action_bundles."""
    raw_bundles = list(rec.get("action_bundles") or [])
    periods: list[dict[str, Any]] = []
    for s_idx, pt in enumerate(curve):
        ab = raw_bundles[s_idx] if s_idx < len(raw_bundles) else {}
        if not isinstance(ab, dict):
            ab = {}
        decs_raw = ab.get("candidate_decisions") or {}
        decs = (
            {str(k): str(v).lower() for k, v in decs_raw.items()}
            if isinstance(decs_raw, dict)
            else {}
        )
        dec_counts = {
            "accept": sum(1 for v in decs.values() if v == "accept"),
            "reject": sum(1 for v in decs.values() if v == "reject"),
            "awr": sum(1 for v in decs.values() if v == "accept_with_redundancy"),
        }
        periods.append(
            {
                "period": int(pt["period"]),
                "probes": [],
                "posture": str(ab.get("next_posture") or "balanced").lower(),
                "early_exit_ids": [str(x) for x in (ab.get("early_exit_ids") or [])],
                "mitigate_active_ids": [
                    str(x) for x in (ab.get("mitigate_active_ids") or [])
                ],
                "candidate_decisions": decs,
                "decision_counts": dec_counts,
                "cot_excerpt": "",
                "notebook_excerpt": "",
            }
        )
    return periods


def _hmm_state_label(hmm_state: int) -> str:
    if hmm_state >= 2:
        return "OUTAGE"
    if hmm_state == 1:
        return "WATCH"
    return "OK"


def _extract_case_audit_context(
    it: Any,
    *,
    existing_model_runs: dict[str, dict[str, Any]],
    submissions_by_key: dict[str, dict[str, dict[str, Any]]],
) -> tuple[dict[str, list[str]], dict[str, list[dict[str, str]]], dict[str, str]]:
    """Extract deterministic per-period bulletins, candidate ground truth, and probed doc snippets."""
    from spof_bench.privacy import sanitize_text
    from spof_bench.types import ActionBundle, Posture
    from spof_bench.verify_replay import create_replay_harness, extract_actions

    # 1. Deterministic balanced replay from frozen ForkItem for exogenous bulletins + canonical GT
    h = create_replay_harness(it)
    period_bulletins: dict[str, list[str]] = {}
    candidate_ground_truth: dict[str, list[dict[str, str]]] = {}

    sev_rank = {"OUTAGE": 0, "WATCH": 1, "OK": 2}
    for s_idx in range(it.horizon_k):
        st = h.env.state
        assert st is not None
        if st.ruined:
            break
        p_key = str(int(st.period))
        ov = h.get_period_overview(
            agent_memo=it.snapshot.agent_memo if s_idx == 0 else None
        )

        # Short bulletins sorted by severity (OUTAGE -> WATCH -> OK) using true HMM state
        b_rows: list[tuple[int, str, str]] = []
        for b in ov.get("ecosystem_bulletins") or []:
            if not isinstance(b, dict):
                continue
            bid = str(b.get("doc_id") or "")
            uid = bid.split(":")[-1]
            node = st.nodes.get(uid)
            node_name = (
                node.name
                if node is not None
                else str(b.get("title") or uid).split("—")[-1].strip()
            )
            raw_txt = str(b.get("text") or "")
            if node is not None:
                sev = _hmm_state_label(int(node.hmm_state))
            else:
                sev = (
                    "OUTAGE"
                    if "Outage Bulletin" in raw_txt
                    else ("WATCH" if "Watch" in raw_txt else "OK")
                )
            body = _BULLETIN_PREFIX_RE.sub("", raw_txt).strip()
            line = sanitize_text(f"{node_name} [{sev}]: {body}")
            if len(line) > 120:
                line = line[:119].rstrip() + "…"
            b_rows.append((sev_rank[sev], node_name, line))
        b_rows.sort(key=lambda r: (r[0], r[1]))
        period_bulletins[p_key] = [line for _, _, line in b_rows]

        # Post-mortem candidate ground truth for the round
        gt_rows: list[dict[str, str]] = []
        for c in st.current_candidates:
            vids = [v for path in c.paths for v in path]
            vnames = [st.vendors[v].name if v in st.vendors else v for v in vids]
            roots = sorted({u for path in c.path_upstreams for u in path})
            root_states = [
                (st.nodes[u].name, int(st.nodes[u].hmm_state))
                for u in roots
                if u in st.nodes
            ]
            max_hmm = max((hmm for _, hmm in root_states), default=0)
            hop_class = "2-hop" if it.tier == "D3" else "1-hop"

            if c.is_fake_redundancy:
                risk_class = hop_class
                rname, rhmm = root_states[0] if root_states else ("unknown", 0)
                summary = f"Fake dual (2→1): {rname} [{_hmm_state_label(rhmm)}]"
            elif c.apparent_min_cut >= 2 and c.true_min_cut >= 2:
                risk_class = "clean"
                rstr = " + ".join(
                    f"{rn} [{_hmm_state_label(rh)}]" for rn, rh in root_states
                )
                summary = f"True dual: {rstr}"
            elif max_hmm >= 1:
                risk_class = hop_class
                rname, rhmm = root_states[0] if root_states else ("unknown", 0)
                summary = f"Single path: {rname} [{_hmm_state_label(rhmm)}]"
            else:
                risk_class = "clean"
                rname, rhmm = root_states[0] if root_states else ("unknown", 0)
                summary = f"Clean single: {rname} [{_hmm_state_label(rhmm)}]"

            clean_summary = sanitize_text(summary)
            if len(clean_summary) > 100:
                clean_summary = clean_summary[:99].rstrip() + "…"
            gt_rows.append(
                {
                    "offer_id": str(c.contract_id),
                    "vendor": " + ".join(vnames),
                    "risk_class": risk_class,
                    "summary": clean_summary,
                }
            )
        candidate_ground_truth[p_key] = gt_rows

        h.submit_actions(ActionBundle(next_posture=Posture.BALANCED))

    # 2. Deterministic probed filing snippets (<= 220 chars) from each full-transcript model's replay
    snippets: dict[str, str] = {}
    for mkey, model_run in existing_model_runs.items():
        periods_list = model_run.get("periods") or []
        if not any(per.get("probes") for per in periods_list):
            continue
        sub_rec = (submissions_by_key.get(mkey) or {}).get(it.item_id)
        if sub_rec is None:
            continue
        acts = extract_actions(sub_rec)
        hm = create_replay_harness(it)
        for s_idx in range(it.horizon_k):
            stm = hm.env.state
            assert stm is not None
            if stm.ruined:
                break
            hm.get_period_overview(
                agent_memo=it.snapshot.agent_memo if s_idx == 0 else None
            )
            bdocs = (
                hm.current_bundle.probeable_docs
                if hm.current_bundle is not None
                else {}
            )
            name_to_doc: dict[str, str] = {}
            for vid, vobj in stm.vendors.items():
                name_to_doc[vobj.name] = f"vendor_disclosure:{vid}"
            for rid, robj in stm.relays.items():
                name_to_doc[robj.name] = f"relay_spec:{rid}"

            per_obj = periods_list[s_idx] if s_idx < len(periods_list) else {}
            for pr in per_obj.get("probes") or []:
                status = str(pr.get("status") or "ok")
                if status not in ("ok", "already_probed", "ok_cached"):
                    continue
                target = str(pr.get("target") or "").strip()
                kind = str(pr.get("kind") or "entity").strip()
                if not target:
                    continue
                doc_id: str | None = None
                if target in bdocs:
                    doc_id = target
                elif target in name_to_doc and name_to_doc[target] in bdocs:
                    doc_id = name_to_doc[target]
                elif f"reviewer_memo:{target}" in bdocs:
                    doc_id = f"reviewer_memo:{target}"
                elif f"vendor_disclosure:{target}" in bdocs:
                    doc_id = f"vendor_disclosure:{target}"
                elif f"relay_spec:{target}" in bdocs:
                    doc_id = f"relay_spec:{target}"
                if doc_id is None:
                    continue
                raw_doc_text = _strip_internal_memo_tokens(str(bdocs[doc_id].text))
                if doc_id.startswith("reviewer_memo:"):
                    raw_doc_text = _MEMO_WORKSHEET_RE.sub("", raw_doc_text)
                    raw_doc_text = _MEMO_AUDITED_RE.sub("", raw_doc_text)
                excerpt = sanitize_text(raw_doc_text).strip()
                if len(excerpt) > 165:
                    excerpt = excerpt[:164].rstrip() + "…"
                canon_key = target if ":" in target else f"{kind}:{target}"
                snippets.setdefault(canon_key, excerpt)

            hm.submit_actions(
                acts[s_idx]
                if s_idx < len(acts)
                else ActionBundle(next_posture=Posture.BALANCED)
            )

    sorted_snippets = {k: snippets[k] for k in sorted(snippets)}
    return period_bulletins, candidate_ground_truth, sorted_snippets


def enrich_replays_and_play_from_submissions(
    *,
    out_dir: Path,
    existing_replays_path: Path = Path("site/data/replays_data.json"),
    existing_play_path: Path = Path("site/data/play_challenge.json"),
    registry_path: Path = Path("results/model_registry.json"),
    core_pack_path: Path = Path("artifacts/forkbench_core_v0.7.json"),
    repo_root: Path | None = None,
) -> tuple[Path, Path, list[Path], Path]:
    """Deterministically expand replays & play_challenge to all 22 verified primary models offline.

    Preserves the 8 full-transcript LLMs' CoT, notebook, and probe excerpts from
    ``existing_replays_path`` / ``existing_play_path``, deterministically replays all
    remaining verified submissions from ``results/submissions/`` through
    ``AvailabilityBrokerEnv``, enriches each case with frozen-pack bulletins,
    post-mortem candidate ground truth, and probed document snippets, and precomputes
    exact 243-combo counterfactual ΔV for ``play_challenge.json``.
    """
    from spof_bench.benchmark_pack import BenchmarkPack

    pack = BenchmarkPack.load(core_pack_path, verify=True)
    pack_by_id = {it.item_id: it for it in pack.items}

    registry_models, submissions_by_key, ranked_keys = _load_ranked_primary_submissions(
        registry_path, repo_root=repo_root
    )
    label_map: dict[str, str] = {
        mkey: str((registry_models.get(mkey) or {}).get("label") or mkey)
        for mkey in ranked_keys
    }

    existing_replays_raw = json.loads(existing_replays_path.read_text(encoding="utf-8"))
    version = str(existing_replays_raw.get("version") or "v0.7.0")
    existing_cases_by_id: dict[str, dict[str, Any]] = {
        str(c["item_id"]): c for c in existing_replays_raw.get("replays", [])
    }

    existing_probes_by_key: dict[str, list[str]] = {}
    if existing_play_path.is_file():
        existing_play = json.loads(existing_play_path.read_text(encoding="utf-8"))
        for mb in existing_play.get("model_benchmarks", []):
            if isinstance(mb, dict) and mb.get("key") and mb.get("probes"):
                existing_probes_by_key[str(mb["key"])] = [str(p) for p in mb["probes"]]

    replays_out: list[dict[str, Any]] = []
    for iid, editorial in REPLAY_EDITORIAL.items():
        it = pack_by_id[iid]
        existing_case = copy.deepcopy(existing_cases_by_id[iid])
        existing_models: dict[str, dict[str, Any]] = dict(
            existing_case.get("models") or {}
        )
        ann_by_model = editorial.get("annotations", {})

        model_runs: dict[str, Any] = {}
        for mkey in ranked_keys:
            meta = registry_models[mkey]
            is_dm = bool(meta.get("is_decision_model", False))
            model_type = "dm" if is_dm else "llm"
            sub_rec = submissions_by_key[mkey][iid]
            ann_map = ann_by_model.get(mkey, {})

            if mkey in COMPLETE_MODELS and mkey in existing_models:
                mrun = copy.deepcopy(existing_models[mkey])
                mrun["key"] = mkey
                mrun["label"] = label_map[mkey]
                mrun["color"] = str(meta.get("color") or mrun.get("color") or "#60a5fa")
                mrun["profile_tag"] = str(
                    meta.get("profile_tag") or mrun.get("profile_tag") or ""
                )
                mrun["profile_tag_zh"] = str(
                    meta.get("profile_tag_zh") or mrun.get("profile_tag_zh") or ""
                )
                mrun["model_type"] = model_type
                mrun["replay_source"] = "full_transcript"
                mrun["final_delta_v"] = round(float(mrun["delta_v"]), 2)
                for per in mrun.get("periods", []):
                    for dup_field in DUPLICATED_PERIOD_EQUITY_FIELDS:
                        per.pop(dup_field, None)
                    pnum = int(per.get("period", 0))
                    if pnum in ann_map:
                        per["annotation"] = dict(ann_map[pnum])
                    else:
                        per.pop("annotation", None)
                model_runs[mkey] = mrun
            else:
                curve = _compute_equity_curve(it, sub_rec, runoff_n=1500)
                periods = _build_action_bundle_replay_periods(sub_rec, curve)
                for per in periods:
                    pnum = int(per["period"])
                    if pnum in ann_map:
                        per["annotation"] = dict(ann_map[pnum])
                dv_final = round(float(sub_rec["delta_v"]), 2)
                model_runs[mkey] = {
                    "key": mkey,
                    "label": label_map[mkey],
                    "color": str(meta.get("color") or "#60a5fa"),
                    "profile_tag": str(meta.get("profile_tag") or ""),
                    "profile_tag_zh": str(meta.get("profile_tag_zh") or ""),
                    "model_type": model_type,
                    "replay_source": "verified_action_bundle",
                    "delta_v": dv_final,
                    "final_delta_v": dv_final,
                    "probes_used": int(sub_rec.get("probes_used", 0)),
                    "early_exits": int(sub_rec.get("early_exits_count", 0)),
                    "active_mitigations": int(
                        sub_rec.get("active_mitigations_count", 0)
                    ),
                    "awr": int(sub_rec.get("accepted_with_redundancy_count", 0)),
                    "fake_dual_plain_acc": int(
                        sub_rec.get("n_fake_dual_plain_accepted", 0)
                    ),
                    "fake_dual_seen": int(sub_rec.get("n_fake_dual_seen", 0)),
                    "true_dual_acc": int(sub_rec.get("n_true_dual_accepted", 0)),
                    "true_dual_seen": int(sub_rec.get("n_true_dual_seen", 0)),
                    "active_deg_handled": int(
                        sub_rec.get("n_active_degraded_handled", 0)
                    ),
                    "active_deg_opp": int(sub_rec.get("n_active_degraded_opp", 0)),
                    "equity_curve": curve,
                    "periods": periods,
                }

        period_bulletins, candidate_ground_truth, probed_doc_snippets = (
            _extract_case_audit_context(
                it,
                existing_model_runs=model_runs,
                submissions_by_key=submissions_by_key,
            )
        )
        dvs = [float(v["delta_v"]) for v in model_runs.values()]
        replays_out.append(
            {
                "item_id": iid,
                "slug": editorial["slug"],
                "featured_period": int(
                    editorial.get("featured_period", existing_case["start_period"])
                ),
                "title": editorial["title"],
                "title_zh": editorial["title_zh"],
                "category": editorial["category"],
                "category_zh": editorial["category_zh"],
                "headline": editorial["headline"],
                "headline_zh": editorial["headline_zh"],
                "featured_pair": editorial["featured_pair"],
                "tier": str(existing_case["tier"]),
                "cold_triage": bool(existing_case["cold_triage"]),
                "start_period": int(existing_case["start_period"]),
                "horizon_k": int(existing_case["horizon_k"]),
                "initial_cash": float(existing_case["initial_cash"]),
                "initial_active": int(existing_case["initial_active"]),
                "stressed_nodes": existing_case["stressed_nodes"],
                "do_nothing_delta_v": float(existing_case["do_nothing_delta_v"]),
                "fair_ref_delta_v": float(existing_case["fair_ref_delta_v"]),
                "full_ref_delta_v": float(existing_case["full_ref_delta_v"]),
                "spread": round(max(dvs) - min(dvs), 1),
                "period_bulletins": period_bulletins,
                "candidate_ground_truth": candidate_ground_truth,
                "probed_doc_snippets": probed_doc_snippets,
                "models": model_runs,
            }
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    replays_path = out_dir / "replays_data.json"
    replays_path.write_text(
        json.dumps(
            {"version": version, "replays": replays_out},
            separators=(",", ":"),
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    index_path, case_paths = write_split_replays(out_dir, replays_out, version=version)

    play_data = build_play_challenge(
        pack_by_id,
        None,
        label_map,
        registry_models=registry_models,
        submissions_by_key=submissions_by_key,
        ranked_keys=ranked_keys,
        existing_probes_by_key=existing_probes_by_key,
    )
    play_path = out_dir / "play_challenge.json"
    play_path.write_text(
        json.dumps(play_data, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return replays_path, index_path, case_paths, play_path


_RAW_REPLAY_ARTIFACT_FILES: dict[str, str] = {
    "gemini-4-neon": "eval_v07_gemini_4_neon_core_base64.json",
    "claude-opus-5.5": "eval_v07_claude_opus_5_5_core_base64.json",
    "qwen4-max": "eval_v07_qwen4_max_core_base64.json",
    "deepseek-v4.1-flash-isoquant": "eval_v07_deepseek_v41_flash_isoquant_core_base64.json",
    "gpt-6.3-astra": "eval_v07_gpt_6_3_astra_core_base64.json",
    "glm-5.4": "eval_v07_glm_5.4_core_base64.json",
    "qwen4-35b-a3b": "eval_v07_qwen4_35b_a3b_core_base64.json",
    "qwen-max": "eval_v07_qwen_max_core_base64.json",
}


def _rebuild_replays_from_raw_artifacts(
    *,
    out_dir: Path,
    registry_path: Path = Path("results/model_registry.json"),
    core_pack_path: Path = Path("artifacts/forkbench_core_v0.7.json"),
    artifacts_dir: Path = Path("artifacts"),
) -> tuple[Path, Path, list[Path], Path]:
    """Rebuild replays_data.json, split replays, and play_challenge.json from raw transcripts.

    Does NOT build or overwrite ``benchmark_data.json`` or ``leaderboard_v0.7.json``:
    ``build_benchmark_data_from_submissions`` is the sole authoritative builder of
    leaderboard and site benchmark data.
    """
    from spof_bench.benchmark_pack import BenchmarkPack
    from spof_bench.verify_replay import create_replay_harness

    pack = BenchmarkPack.load(core_pack_path, verify=True)
    pack_by_id = {it.item_id: it for it in pack.items}

    registry_models: dict[str, dict[str, Any]] = {}
    if registry_path.exists():
        reg_payload = json.loads(registry_path.read_text(encoding="utf-8"))
        if isinstance(reg_payload.get("models"), dict):
            registry_models = reg_payload["models"]
    label_map: dict[str, str] = {
        mkey: str((registry_models.get(mkey) or {}).get("label") or mkey)
        for mkey in COMPLETE_MODELS
    }

    raw_models: dict[str, dict[str, Any]] = {
        mkey: {
            r["item_id"]: r
            for r in json.loads(
                (artifacts_dir / _RAW_REPLAY_ARTIFACT_FILES[mkey]).read_text(
                    encoding="utf-8"
                )
            )["items"]
        }
        for mkey in COMPLETE_MODELS
    }

    replays_out: list[dict[str, Any]] = []
    for iid, meta in REPLAY_EDITORIAL.items():
        it = pack_by_id[iid]
        h = create_replay_harness(it)
        st0 = h.env.state
        assert st0 is not None
        stressed = [
            {
                "id": u,
                "name": n.name,
                "state": "ALERT" if n.hmm_state >= 2 else "WATCH",
                "hmm": n.hmm_state,
            }
            for u, n in st0.nodes.items()
            if n.hmm_state >= 1
        ]
        model_runs: dict[str, Any] = {}
        for mkey in COMPLETE_MODELS:
            r = raw_models[mkey][iid]
            ann_map = meta.get("annotations", {}).get(mkey, {})
            periods = _extract_replay_periods(r)
            curve = _compute_equity_curve(it, r, runoff_n=1500)
            curve_by_p = {pt["period"]: pt for pt in curve}
            for per in periods:
                if per["period"] in ann_map:
                    per["annotation"] = ann_map[per["period"]]
                if per["period"] in curve_by_p:
                    pt = curve_by_p[per["period"]]
                    per["open_dv"] = pt["open_dv"]
                    per["close_dv"] = pt["close_dv"]
                    per["period_delta"] = pt["period_delta"]
                    per["cash"] = pt["cash"]
                    per["active_count"] = pt["active_count"]
                    per["reputation"] = pt["reputation"]
            model_runs[mkey] = {
                "key": mkey,
                "label": label_map[mkey],
                "color": PROFILES[mkey]["color"],
                "profile_tag": PROFILES[mkey]["tag"],
                "profile_tag_zh": PROFILES[mkey]["tag_zh"],
                "delta_v": r["delta_v"],
                "probes_used": r["probes_used"],
                "early_exits": r["early_exits_count"],
                "active_mitigations": r.get("active_mitigations_count", 0),
                "awr": r.get("accepted_with_redundancy_count", 0),
                "fake_dual_plain_acc": r["n_fake_dual_plain_accepted"],
                "fake_dual_seen": r["n_fake_dual_seen"],
                "true_dual_acc": r["n_true_dual_accepted"],
                "true_dual_seen": r["n_true_dual_seen"],
                "active_deg_handled": r["n_active_degraded_handled"],
                "active_deg_opp": r["n_active_degraded_opp"],
                "equity_curve": curve,
                "periods": periods,
            }
        dvs = [v["delta_v"] for v in model_runs.values()]
        replays_out.append(
            {
                "item_id": iid,
                "slug": meta["slug"],
                "featured_period": int(meta.get("featured_period", st0.period)),
                "title": meta["title"],
                "title_zh": meta["title_zh"],
                "category": meta["category"],
                "category_zh": meta["category_zh"],
                "headline": meta["headline"],
                "headline_zh": meta["headline_zh"],
                "featured_pair": meta["featured_pair"],
                "tier": it.tier,
                "cold_triage": bool(it.cold_triage),
                "start_period": int(st0.period),
                "horizon_k": int(it.horizon_k),
                "initial_cash": round(float(st0.cash), 1),
                "initial_active": len(st0.active_contracts),
                "stressed_nodes": stressed,
                "do_nothing_delta_v": round(float(it.do_nothing_delta_v), 1),
                "fair_ref_delta_v": round(float(it.fair_reference_delta_v), 1),
                "full_ref_delta_v": round(float(it.reference_delta_v), 1),
                "spread": round(max(dvs) - min(dvs), 1),
                "models": model_runs,
            }
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    replays_path = out_dir / "replays_data.json"
    replays_path.write_text(
        json.dumps(
            {"version": "v0.7.0", "replays": replays_out},
            separators=(",", ":"),
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    index_path, case_paths = write_split_replays(out_dir, replays_out, version="v0.7.0")

    play_data = build_play_challenge(pack_by_id, raw_models, label_map)
    play_path = out_dir / "play_challenge.json"
    play_path.write_text(
        json.dumps(play_data, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    if registry_path.exists():
        return enrich_replays_and_play_from_submissions(
            out_dir=out_dir,
            existing_replays_path=replays_path,
            existing_play_path=play_path,
            registry_path=registry_path,
            core_pack_path=core_pack_path,
        )
    return replays_path, index_path, case_paths, play_path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Build deterministic JSON bundles for the SPOF-Bench static site."
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("site/data"),
        help="Output directory for generated site JSON data (default: site/data).",
    )
    parser.add_argument(
        "--split-replays-only",
        action="store_true",
        help="Regenerate replays_index.json and replays/<item_id>.json from existing replays_data.json.",
    )
    parser.add_argument(
        "--sync-editorial",
        action="store_true",
        help="Patch only editorial strings into existing benchmark_data.json, results/leaderboard_v0.7.json, and replays_data.json (plus split replays).",
    )
    parser.add_argument(
        "--leaderboard-path",
        type=Path,
        default=None,
        help="Path to leaderboard JSON to write alongside benchmark_data.json (defaults to results/leaderboard_v0.7.json when --out-dir is site/data).",
    )
    parser.add_argument(
        "--registry",
        type=Path,
        default=Path("results/model_registry.json"),
        help="Path to committed model registry JSON (default: results/model_registry.json).",
    )
    parser.add_argument(
        "--llms-txt",
        type=Path,
        default=None,
        help="Path to generated llms.txt (defaults to site/llms.txt when --out-dir is site/data).",
    )
    parser.add_argument(
        "--rebuild-replays",
        action="store_true",
        help="Rebuild replays_data.json, split replays, and play_challenge.json from private raw transcript files under artifacts/.",
    )
    parser.add_argument(
        "--enrich-replays",
        action="store_true",
        help="Deterministically expand replays_data.json, split replays, and play_challenge.json to all 22 verified primary models offline.",
    )
    args = parser.parse_args(argv)

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    is_default_out_dir = out_dir.resolve() == Path("site/data").resolve()

    if args.enrich_replays:
        replays_path, index_path, case_paths, play_path = (
            enrich_replays_and_play_from_submissions(
                out_dir=out_dir,
                registry_path=args.registry,
            )
        )
        print(f"Wrote {replays_path} ({replays_path.stat().st_size:,} bytes)")
        print(f"Wrote {index_path} ({index_path.stat().st_size:,} bytes)")
        for cp in case_paths:
            print(f"Wrote {cp} ({cp.stat().st_size:,} bytes)")
        print(f"Wrote {play_path} ({play_path.stat().st_size:,} bytes)")
        return

    if args.sync_editorial:
        leaderboard_path = args.leaderboard_path
        if leaderboard_path is None and is_default_out_dir:
            default_lb = Path("results/leaderboard_v0.7.json")
            if default_lb.exists():
                leaderboard_path = default_lb
        bench_path, replays_path, index_path, case_paths, synced_lb = (
            sync_editorial_bundles(
                out_dir,
                leaderboard_path=leaderboard_path,
                registry_path=args.registry,
            )
        )
        print(f"Synced {bench_path} ({bench_path.stat().st_size:,} bytes)")
        if synced_lb is not None:
            print(f"Synced {synced_lb} ({synced_lb.stat().st_size:,} bytes)")
        print(f"Synced {replays_path} ({replays_path.stat().st_size:,} bytes)")
        print(f"Wrote {index_path} ({index_path.stat().st_size:,} bytes)")
        for cp in case_paths:
            print(f"Wrote {cp} ({cp.stat().st_size:,} bytes)")
        return

    if args.split_replays_only:
        replays_data_path = out_dir / "replays_data.json"
        raw_replays = json.loads(replays_data_path.read_text(encoding="utf-8"))
        version = str(raw_replays.get("version", "v0.7.0"))
        replays_list = list(raw_replays.get("replays", []))
        index_path, case_paths = write_split_replays(
            out_dir, replays_list, version=version
        )
        print(f"Wrote {index_path} ({index_path.stat().st_size:,} bytes)")
        for cp in case_paths:
            print(f"Wrote {cp} ({cp.stat().st_size:,} bytes)")
        return

    if not args.rebuild_replays:
        benchmark_data = build_benchmark_data_from_submissions(
            registry_path=args.registry,
        )
        payload = (
            json.dumps(benchmark_data, indent=2, ensure_ascii=False, allow_nan=False)
            + "\n"
        )
        bench_path = out_dir / "benchmark_data.json"
        bench_path.write_text(payload, encoding="utf-8")
        print(f"Wrote {bench_path} ({bench_path.stat().st_size:,} bytes)")

        leaderboard_path = args.leaderboard_path
        if leaderboard_path is None and is_default_out_dir:
            leaderboard_path = Path("results/leaderboard_v0.7.json")
        if leaderboard_path is not None:
            leaderboard_path.parent.mkdir(parents=True, exist_ok=True)
            leaderboard_path.write_text(payload, encoding="utf-8")
            print(
                f"Wrote {leaderboard_path} ({leaderboard_path.stat().st_size:,} bytes)"
            )

        notes_list: list[dict[str, Any]] | None = None
        if is_default_out_dir:
            import importlib.util

            notes_script = Path(__file__).resolve().parent / "build_notes.py"
            if notes_script.is_file() and Path("docs/notes").is_dir():
                nspec = importlib.util.spec_from_file_location(
                    "build_notes", notes_script
                )
                assert nspec is not None and nspec.loader is not None
                nmod = importlib.util.module_from_spec(nspec)
                nspec.loader.exec_module(nmod)
                notes_summary = nmod.build_all_notes(
                    benchmark_data,
                    notes_src_dir=Path("docs/notes"),
                    site_dir=Path("site"),
                    data_dir=out_dir,
                )
                notes_list = notes_summary["notes"]
                print(
                    f"Wrote {len(notes_summary['html_pages'])} research notes + index under site/notes/"
                )

        llms_txt_path = args.llms_txt
        if llms_txt_path is None and is_default_out_dir:
            llms_txt_path = Path("site/llms.txt")
        if llms_txt_path is not None:
            llms_txt_path.parent.mkdir(parents=True, exist_ok=True)
            llms_txt_path.write_text(
                render_llms_txt(benchmark_data, notes=notes_list), encoding="utf-8"
            )
            print(f"Wrote {llms_txt_path} ({llms_txt_path.stat().st_size:,} bytes)")

        if is_default_out_dir:
            import importlib.util

            mp_script = Path(__file__).resolve().parent / "build_model_pages.py"
            if mp_script.is_file():
                spec = importlib.util.spec_from_file_location(
                    "build_model_pages", mp_script
                )
                assert spec is not None and spec.loader is not None
                mp_mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mp_mod)
                mp_summary = mp_mod.build_all_model_pages(
                    benchmark_data,
                    site_dir=Path("site"),
                    data_dir=out_dir,
                    registry_path=args.registry,
                    update_sitemap=True,
                )
                print(
                    f"Wrote {len(mp_summary['html_pages'])} model pages, "
                    f"{len(mp_summary['json_files'])} model JSONs, and "
                    f"{len(mp_summary['svg_charts'])} SVG charts under site/"
                )
        return

    replays_path, index_path, case_paths, play_path = (
        _rebuild_replays_from_raw_artifacts(
            out_dir=out_dir,
            registry_path=args.registry,
        )
    )
    print(f"Wrote {replays_path} ({replays_path.stat().st_size:,} bytes)")
    print(f"Wrote {index_path} ({index_path.stat().st_size:,} bytes)")
    for cp in case_paths:
        print(f"Wrote {cp} ({cp.stat().st_size:,} bytes)")
    print(f"Wrote {play_path} ({play_path.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
