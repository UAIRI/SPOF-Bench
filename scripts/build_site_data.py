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
import json
import math
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    pass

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
    return {"version": version, "cases": cases}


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
        item_id = str(case["item_id"])
        case_path = replays_dir / f"{item_id}.json"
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
        "summary": "Open-weight 27B System-1 decision model evaluated under the matched 4–5 checks/round budget without chain of thought via OpenRouter ($0.37 for 64 games). Finishes fourth overall (+$385.7k, tying Qwen4-Max) while leading all 18 models on Backup Selectivity (+69.8pp) with 99.8% primary-doc checks and positive Cold Takeover (+$71.0k); Full-Context upper bound adds +$60.1k (+$445.8k).",
        "summary_zh": "开源 27B 决策型模型，在同等 4–5 次/期查档预算与无思维链条件下经 OpenRouter 实测（64 局仅耗 $0.37）。以 +$385.7k 位列 18 模型同口径总榜第四（紧咬 Qwen4-Max），以 +69.8pp 拿下全榜备份签约选择性第一，一手文档查档率达 99.8% 且冷接管收正（+$71.0k）；全量披露对照为 +$445.8k（信息红利 +$60.1k）。",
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
        "summary": "Finance-tuned 27B System-1 decision model evaluated under matched 4–5 checks/round probing via OpenRouter ($0.96 for 64 games). Directs 100.0% of checks to primary filings and reaches +61.2pp Backup Selectivity (second overall, above every tool-calling LLM), while 73.4% strict posture caps net gain at +$249.4k (Full-Context adds +$62.7k to +$312.1k).",
        "summary_zh": "金融精调 27B 决策型模型，在同等 4–5 次/期查档预算下经 OpenRouter 实测（64 局 $0.96）。将 100.0% 的查档额度全部投向一手文档，备份签约选择性达 +61.2pp（全榜第二、高于全部 LLM），但 73.4% 回合维持保守姿态限制了净收益（+$249.4k；全量披露为 +$312.1k，信息红利 +$62.7k）。",
        "fullctx_summary": "Full-Context Mode A upper-bound reference (+$312.1k, +80.8pp selectivity, +$88.3k Cold Takeover, $0.33; +$62.7k info rent over interactive probing, p=0.028).",
        "fullctx_summary_zh": "全量披露 Mode A 上界对照（+$312.1k、选择性 +80.8pp、冷接管 +$88.3k，64 局 $0.33；信息红利 +$62.7k，p=0.028）。",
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
        "summary": "Leads the 18-model matched-budget field on Net Gain (+$525.3k), 1-Hop (+$534.0k), 2-Hop (+$516.7k), and Active Loss-Cut Recall (46.2%), and leads the 8 tool-calling LLMs in Backup Selectivity (+58.0pp) and 2-Hop Re-Probing (81.6%) at Medium reasoning effort. Directs 97.2% of checks to primary filings with near-zero decay from 1-Hop to 2-Hop.",
        "summary_zh": "在 Medium 推理深度下位列 18 模型同口径主榜第一（+$525.3k）、一层穿透第一（+$534.0k）、两层穿透第一（+$516.7k）与在手止损率第一（46.2%），并在 8 款工具调用大模型中领跑备份签约选择性（+58.0pp）与静默迁移复查率（81.6%）。将 97.2% 的查档投向一手文档，一层至两层近乎零衰减。",
    },
    "claude-opus-5.5": {
        "tag": "Top Cold Takeover · 4x Output Efficiency",
        "tag_zh": "全场冷接管第一 · 4倍输出效率",
        "color": "#d97757",
        "summary": "Ranks second overall under matched-budget probing (+$419.2k) while leading all 18 models on True-Dual Capture (95.5%) and Cold Takeover (+$155.1k) using one-quarter the output tokens (1.06M) of Gemini 4 Neon. Matches top 1-Hop play (+$512.9k) before dropping -$187.5k on 2-Hop.",
        "summary_zh": "以 1/4 输出词元量（1.06M）拿下同口径主榜第二（+$419.2k），并包揽全 18 模型真双备捕获率第一（95.5%）与冷接管第一（+$155.1k）。一层穿透紧咬榜首（+$512.9k），两层穿透回落 -$187.5k。",
    },
    "gpt-6.3-astra": {
        "tag": "88% Loss-Cut Precision · 79.5% Aggressive",
        "tag_zh": "88% 止损精度 · 79.5% 激进接单",
        "color": "#a3e635",
        "summary": "Leads all 18 models on Active Loss-Cut Precision (88.0%) and the 8 tool-calling LLMs on Primary-Doc Share (97.7%) and Safe-Single Capture (80.6%) while matching top LLM Backup Selectivity (+56.9pp) at the lowest LLM token spend (10.0M). Yet 79.5% aggressive posture (+18pp adverse selection) and low relay follow-ups (6.2%) drag 2-Hop (+$218.5k) and Cold Takeover (-$256.0k).",
        "summary_zh": "以全部大模型最低词元消耗（10.0M）拿下全 18 模型在手止损精度第一（88.0%）及工具调用大模型一手查档率（97.7%）、安全单备捕获率（80.6%）第一，事前甄别率（+56.9pp）并列大模型前列；但 79.5% 回合激进接单叠加中转复查偏低（6.2%），拖累两层穿透（+$218.5k）与冷接管（-$256.0k）。",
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
                    "note": "Despite already mapping the shared upstream in Round 11, GLM-5.4 executes zero exits and zero active backups when Fjord-Ledger-Store enters outage in Round 15, opening a $300k+ gap.",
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
        "headline": "All seven reasoning models earn over +$1,140k on this episode, led by Gemini 4 Neon (Med) at +$1,398.44k (with GLM-5.4 at +$1,355.39k and DeepSeek-V4.1 at +$1,354.57k). Non-reasoning Qwen-Max buys paid backups on 10 healthy active contracts in Round 6 before reading a single vendor filing, forfeiting over $1,100k.",
        "headline_zh": "七款推理模型在本局均获得超 +$1,140k 净收益，其中 Gemini 4 Neon (Med) 以 +$1,398.44k 领跑（GLM-5.4 为 +$1,355.39k，DeepSeek-V4.1 为 +$1,354.57k）；非推理模型 Qwen-Max 在第 6 期未查任何一级供应商清单，就给 10 份健康存量合同盲目加购备份，少赚逾 $1,100k。",
        "annotations": {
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
                    "note": "Avoids blanket backup fees, signs 11 of 14 true-backup offers, and finishes second on this episode (+$1,355.39k) behind Gemini 4 Neon (Med) (+$1,398.44k).",
                    "note_zh": "零冗余备份支出，签下 11/14 份真备份合同，本局以 +$1,355.39k 位列第二，仅次于 Gemini 4 Neon (Med)（+$1,398.44k）。",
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
        if h.env.state.ruined:
            break
        cur_period = int(h.env.state.period)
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
    raw_models: dict[str, dict[str, Any]],
    label_map: dict[str, str],
) -> dict[str, Any]:
    """Extract real 1-turn interactive browser challenge from CORE_V07_006_D2_BASE P11."""
    from spof_bench.privacy import sanitize_text
    from spof_bench.verify_replay import create_replay_harness

    iid = "CORE_V07_006_D2_BASE"
    it = pack_by_id[iid]
    h = create_replay_harness(it)
    st = h.env.state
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
        s = raw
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
    candidates = []
    for idx, c in enumerate(st.current_candidates):
        cid_to_idx[c.contract_id] = idx
        offer_en = f"Offer #{idx + 1}"
        offer_zh = f"报价 {CIRCLED[idx] if idx < len(CIRCLED) else idx + 1}"
        vids = [v for p in c.paths for v in p]
        vnames_en = [VENDOR_ALIAS[v][0] for v in vids]
        vnames_zh = [VENDOR_ALIAS[v][1] for v in vids]
        relevant_vendors.update(vids)
        roots = sorted({u for p in c.path_upstreams for u in p})
        root_details = [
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

    # Actual Period 11 decisions of all complete models (COMPLETE_MODELS)
    model_benchmarks = []
    for mkey in COMPLETE_MODELS:
        tr0 = raw_models[mkey][iid]["transcripts"][0]
        decs: dict[str, str] = {}
        probes_m: list[str] = []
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
                    decs = dict(args.get("candidate_decisions") or {})
        hits = 0
        for cd in candidates:
            d = str(decs.get(cd["contract_id"], "reject")).lower()
            if d in cd["ideal_decisions"]:
                hits += 1
        model_benchmarks.append(
            {
                "key": mkey,
                "label": label_map[mkey],
                "color": PROFILES[mkey]["color"],
                "score": hits,
                "total": len(candidates),
                "decisions": decs,
                "probes": probes_m[:4],
            }
        )

    return {
        "item_id": iid,
        "period": int(st.period),
        "probe_budget": 4,
        "bulletins": bulletins,
        "candidates": candidates,
        "docs": docs,
        "model_benchmarks": model_benchmarks,
    }


def _holm_adjust(pvals: list[float]) -> list[float]:
    """Holm-Bonferroni step-down adjusted p-values across all comparisons in a family."""
    m = len(pvals)
    if m == 0:
        return []
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [0.0] * m
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * pvals[idx])
        running_max = max(running_max, val)
        adj[idx] = round(running_max, 5)
    return adj


def _compute_split_metrics(
    items: list[dict[str, Any]], is_full_context: bool = False
) -> dict[str, Any]:
    """Compute exact per-split metrics matching analyze_v07_core_base64_5model.py definitions."""
    n = len(items)
    dvs = [float(r["delta_v"]) for r in items]
    mean_dv = math.fsum(dvs) / n if n else 0.0
    se = (
        math.sqrt(math.fsum((x - mean_dv) ** 2 for x in dvs) / (n * (n - 1)))
        if n > 1
        else 0.0
    )

    td_a = sum(int(r["n_true_dual_accepted"]) for r in items)
    td_s = sum(int(r["n_true_dual_seen"]) for r in items)
    fd_a = sum(int(r["n_fake_dual_plain_accepted"]) for r in items)
    fd_s = sum(int(r["n_fake_dual_seen"]) for r in items)
    true_rate = (td_a / td_s) * 100.0 if td_s else 0.0
    fake_rate = (fd_a / fd_s) * 100.0 if fd_s else 0.0
    trap_sel = round(true_rate - fake_rate, 1) if (td_s and fd_s) else None

    ah = sum(int(r["n_active_degraded_handled"]) for r in items)
    ao = sum(int(r["n_active_degraded_opp"]) for r in items)
    active_recall = round((ah / ao) * 100.0, 1) if ao else 0.0

    exits = sum(int(r["early_exits_count"]) for r in items)
    mit = sum(int(r.get("active_mitigations_count", 0)) for r in items)

    counts = {
        "vendor_disclosure": 0,
        "entity_name": 0,
        "relay_spec": 0,
        "reviewer_memo": 0,
        "other": 0,
    }
    for r in items:
        for tr in r.get("transcripts", []):
            for msg in tr.get("messages", []):
                if msg.get("role") != "assistant":
                    continue
                for tc in msg.get("tool_calls") or []:
                    if (tc.get("function") or {}).get("name") != "probe_document":
                        continue
                    try:
                        args = json.loads(tc["function"].get("arguments", "{}"))
                        if not isinstance(args, dict):
                            args = {}
                    except Exception:
                        args = {}
                    q = str(args.get("doc_id") or args.get("entity_name") or "")
                    pt = q.split(":")[0] if ":" in q else "entity_name"
                    if pt in counts:
                        counts[pt] += 1
                    else:
                        counts["other"] += 1
    tot_p = sum(counts.values())
    if is_full_context or tot_p == 0:
        v_pct = 0.0
        r_pct = 0.0
        m_pct = 0.0
        u_pct: float | None = None if is_full_context else 0.0
    else:
        v_pct = round(
            100.0 * (counts["vendor_disclosure"] + counts["entity_name"]) / tot_p, 1
        )
        r_pct = round(100.0 * counts["relay_spec"] / tot_p, 1)
        m_pct = round(100.0 * counts["reviewer_memo"] / tot_p, 1)
        u_pct = round(
            100.0
            * (
                counts["vendor_disclosure"]
                + counts["entity_name"]
                + counts["relay_spec"]
            )
            / tot_p,
            1,
        )

    return {
        "n_items": n,
        "delta_v": round(mean_dv, 2),
        "se": round(se, 2),
        "trap_sel_plain": trap_sel,
        "true_dual_accept": round(true_rate, 1),
        "fake_dual_plain": round(fake_rate, 1),
        "active_recall": active_recall,
        "active_deg_handled": ah,
        "active_deg_opp": ao,
        "early_exits": exits,
        "mitigate_active": mit,
        "underlying_probe_pct": u_pct,
        "vendor_probe_pct": v_pct,
        "relay_probe_pct": r_pct,
        "memo_probe_pct": m_pct,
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
        "- Preprint & Archival Artifact (Zenodo Concept DOI): https://doi.org/10.5281/zenodo.25221039",
        "- PyPI Package: https://pypi.org/project/spof-bench/ (`pip install spof-bench`)",
        f"- Version: v{__version__} (frozen v0.7.0 packs + v0.7.2 stress companion pack with deterministic offline replay)",
        "- Legacy Alias: `ForkBench` / `forkbench` (deprecated shim; canonical name is SPOF-Bench / `spof_bench`)",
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
            "- [Run & Submit](https://spof-bench.uairi.org/submit): Local Inspect AI, native CLI, and Interactive Decision Model commands, offline replay verification, token budget estimator, and frozen pack SHA-256 hashes.",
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


def _compute_split_metrics_from_submission(
    items: list[dict[str, Any]],
    *,
    is_full_context: bool = False,
    legacy_split: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute per-split metrics from compact submission items with optional legacy v1 probe fallback."""
    from spof_bench.verify_replay import extract_probe_counts

    n = len(items)
    dvs = [float(r["delta_v"]) for r in items]
    mean_dv = math.fsum(dvs) / n if n else 0.0
    se = (
        math.sqrt(math.fsum((x - mean_dv) ** 2 for x in dvs) / (n * (n - 1)))
        if n > 1
        else 0.0
    )

    td_a = sum(int(r["n_true_dual_accepted"]) for r in items)
    td_s = sum(int(r["n_true_dual_seen"]) for r in items)
    fd_a = sum(int(r["n_fake_dual_plain_accepted"]) for r in items)
    fd_s = sum(int(r["n_fake_dual_seen"]) for r in items)
    true_rate = (td_a / td_s) * 100.0 if td_s else 0.0
    fake_rate = (fd_a / fd_s) * 100.0 if fd_s else 0.0
    trap_sel = round(true_rate - fake_rate, 1) if (td_s and fd_s) else None

    ah = sum(int(r["n_active_degraded_handled"]) for r in items)
    ao = sum(int(r["n_active_degraded_opp"]) for r in items)
    active_recall = round((ah / ao) * 100.0, 1) if ao else 0.0

    exits = sum(int(r.get("early_exits_count", 0)) for r in items)
    mit = sum(int(r.get("active_mitigations_count", 0)) for r in items)

    if is_full_context:
        v_pct: float | None = 0.0
        r_pct: float | None = 0.0
        m_pct: float | None = 0.0
        u_pct: float | None = None
    else:
        pc_list = [extract_probe_counts(r) for r in items]
        present = [pc for pc in pc_list if pc is not None]
        if present:
            totals = {
                k: sum(pc.get(k, 0) for pc in present)
                for k in (
                    "vendor_disclosure",
                    "entity_name",
                    "relay_spec",
                    "reviewer_memo",
                    "other",
                )
            }
            tot_p = sum(totals.values())
            if tot_p == 0:
                v_pct = r_pct = m_pct = u_pct = 0.0
            else:
                v_pct = round(
                    100.0
                    * (totals["vendor_disclosure"] + totals["entity_name"])
                    / tot_p,
                    1,
                )
                r_pct = round(100.0 * totals["relay_spec"] / tot_p, 1)
                m_pct = round(100.0 * totals["reviewer_memo"] / tot_p, 1)
                u_pct = round(
                    100.0
                    * (
                        totals["vendor_disclosure"]
                        + totals["entity_name"]
                        + totals["relay_spec"]
                    )
                    / tot_p,
                    1,
                )
        elif legacy_split is not None:
            v_pct = legacy_split.get("vendor_probe_pct")
            r_pct = legacy_split.get("relay_probe_pct")
            m_pct = legacy_split.get("memo_probe_pct")
            u_pct = legacy_split.get("underlying_probe_pct")
        else:
            v_pct = r_pct = m_pct = u_pct = None

    return {
        "n_items": n,
        "delta_v": round(mean_dv, 2),
        "se": round(se, 2),
        "trap_sel_plain": trap_sel,
        "true_dual_accept": round(true_rate, 1),
        "fake_dual_plain": round(fake_rate, 1),
        "active_recall": active_recall,
        "active_deg_handled": ah,
        "active_deg_opp": ao,
        "early_exits": exits,
        "mitigate_active": mit,
        "underlying_probe_pct": u_pct,
        "vendor_probe_pct": v_pct,
        "relay_probe_pct": r_pct,
        "memo_probe_pct": m_pct,
    }


def _build_entry_from_submission(
    *,
    entry_key: str,
    meta: dict[str, Any],
    sub: dict[str, Any],
    is_full_ctx: bool,
    dn_v: float,
    bal_v: float,
) -> dict[str, Any]:
    """Build a single v07_models or v07_fullctx_models entry from a committed submission JSON."""
    m_items: list[dict[str, Any]] = list(sub.get("items", []))
    pr = sub.get("profile") or {}
    legacy = (meta.get("legacy_telemetry") or {}) if not is_full_ctx else {}
    legacy_splits = legacy.get("splits") or {}

    is_dm = bool(meta.get("is_decision_model", False))
    is_reasoning = bool(meta.get("is_reasoning", not is_dm))

    splits = {
        "all": _compute_split_metrics_from_submission(
            m_items,
            is_full_context=is_full_ctx,
            legacy_split=legacy_splits.get("all"),
        ),
        "d2": _compute_split_metrics_from_submission(
            [r for r in m_items if r.get("tier") == "D2"],
            is_full_context=is_full_ctx,
            legacy_split=legacy_splits.get("d2"),
        ),
        "d3": _compute_split_metrics_from_submission(
            [r for r in m_items if r.get("tier") == "D3"],
            is_full_context=is_full_ctx,
            legacy_split=legacy_splits.get("d3"),
        ),
        "cold": _compute_split_metrics_from_submission(
            [r for r in m_items if r.get("cold_triage")],
            is_full_context=is_full_ctx,
            legacy_split=legacy_splits.get("cold"),
        ),
    }

    fd_seen = sum(int(r.get("n_fake_dual_seen", 0)) for r in m_items)
    fd_acc = sum(int(r.get("n_fake_dual_accepted", 0)) for r in m_items)
    fd_plain = sum(int(r.get("n_fake_dual_plain_accepted", 0)) for r in m_items)
    fake_dual_awr = (
        round(100.0 * max(0, fd_acc - fd_plain) / fd_seen, 1) if fd_seen else 0.0
    )

    ss_seen = sum(int(r.get("n_single_safe_seen", 0)) for r in m_items)
    ss_acc = sum(int(r.get("n_single_safe_accepted", 0)) for r in m_items)
    safe_single = round(100.0 * ss_acc / ss_seen, 1) if ss_seen else 0.0

    early_exits = splits["all"]["early_exits"]
    mit_active = splits["all"]["mitigate_active"]

    if all("early_exits_degraded" in r for r in m_items) and m_items:
        early_exits_deg: int | None = sum(
            int(r["early_exits_degraded"]) for r in m_items
        )
        early_exit_precision: float | None = (
            round(100.0 * early_exits_deg / early_exits, 1) if early_exits > 0 else None
        )
    else:
        early_exits_deg = legacy.get("early_exits_degraded")
        early_exit_precision = legacy.get("early_exit_precision")

    if all("mitigate_active_degraded" in r for r in m_items) and m_items:
        mit_active_deg: int | None = sum(
            int(r["mitigate_active_degraded"]) for r in m_items
        )
        mitigate_precision: float | None = (
            round(100.0 * mit_active_deg / mit_active, 1) if mit_active > 0 else None
        )
    else:
        mit_active_deg = legacy.get("mitigate_active_degraded")
        mitigate_precision = legacy.get("mitigate_precision")

    # D3 belief revision (v2 items or legacy v1 fallback)
    d3_rows = [
        r["d3_belief_revision"]
        for r in m_items
        if isinstance(r.get("d3_belief_revision"), dict)
    ]
    if is_full_ctx or is_dm:
        d3_reprobe_pct: float | None = None
        d3_nb_revision_pct: float | None = None
    elif d3_rows:
        rep_opp = sum(int(c.get("d3_reprobe_opp", 0)) for c in d3_rows)
        rep_done = sum(int(c.get("d3_reprobe_done", 0)) for c in d3_rows)
        nb_opp = sum(int(c.get("d3_nb_revision_opp", 0)) for c in d3_rows)
        nb_done = sum(int(c.get("d3_nb_revision_done", 0)) for c in d3_rows)
        d3_reprobe_pct = round(100.0 * rep_done / rep_opp, 1) if rep_opp > 0 else None
        d3_nb_revision_pct = round(100.0 * nb_done / nb_opp, 1) if nb_opp > 0 else None
    else:
        d3_reprobe_pct = legacy.get("d3_reprobe_pct")
        d3_nb_revision_pct = legacy.get("d3_nb_revision_pct")

    tot_prompt = sum(
        int((r.get("usage") or {}).get("prompt_tokens", 0)) for r in m_items
    )
    tot_cached = sum(
        int((r.get("usage") or {}).get("cached_prompt_tokens", 0)) for r in m_items
    )
    tot_comp = sum(
        int((r.get("usage") or {}).get("completion_tokens", 0)) for r in m_items
    )
    tot_tokens = tot_prompt + tot_comp
    if tot_tokens == 0 and isinstance(pr, dict):
        tot_prompt = int(pr.get("axis6_prompt_tokens") or 0)
        tot_cached = int(pr.get("axis6_cached_prompt_tokens") or 0)
        tot_tokens = int(pr.get("axis6_total_tokens") or tot_prompt)
    total_tokens_m = round(tot_tokens / 1e6, 2)
    cache_hit_pct = round(100.0 * tot_cached / tot_prompt, 1) if tot_prompt > 0 else 0.0

    est_usd = None if is_full_ctx else meta.get("est_usd")
    if est_usd is None and is_dm and meta.get("price_in_per_m") is not None:
        est_usd = round(tot_prompt * float(meta["price_in_per_m"]) / 1e6, 2)
    est_rmb = None if is_full_ctx else meta.get("est_rmb")

    base_delta_v = (
        float(pr["axis1_base_delta_v"])
        if "axis1_base_delta_v" in pr
        else splits["all"]["delta_v"]
    )
    base_se = (
        float(pr["axis1_base_se"]) if "axis1_base_se" in pr else splits["all"]["se"]
    )
    d2_delta_v = (
        float(pr["axis1_d2_delta_v"])
        if "axis1_d2_delta_v" in pr
        else splits["d2"]["delta_v"]
    )
    d3_delta_v = (
        float(pr["axis1_d3_delta_v"])
        if "axis1_d3_delta_v" in pr
        else splits["d3"]["delta_v"]
    )
    cold_triage_delta_v = (
        float(pr["axis1_cold_triage_delta_v"])
        if "axis1_cold_triage_delta_v" in pr
        else splits["cold"]["delta_v"]
    )
    trap_sel_plain = (
        round(float(pr["axis1a_trap_selectivity"]) * 100.0, 1)
        if "axis1a_trap_selectivity" in pr
        else splits["all"]["trap_sel_plain"]
    )
    fake_dual_plain = (
        round(float(pr["axis1a_fake_dual_plain_accept_rate"]) * 100.0, 1)
        if "axis1a_fake_dual_plain_accept_rate" in pr
        else splits["all"]["fake_dual_plain"]
    )
    fake_dual_awr_val = (
        round(float(pr["axis1a_fake_dual_awr_rate"]) * 100.0, 1)
        if "axis1a_fake_dual_awr_rate" in pr
        else fake_dual_awr
    )
    true_dual_accept = (
        round(float(pr["axis1a_true_dual_accept_rate"]) * 100.0, 1)
        if "axis1a_true_dual_accept_rate" in pr
        else splits["all"]["true_dual_accept"]
    )
    safe_single_val = (
        round(float(pr["axis1b_safe_single_capture_rate"]) * 100.0, 1)
        if "axis1b_safe_single_capture_rate" in pr
        else safe_single
    )
    pct_bal_ref = round(100.0 * (base_delta_v - dn_v) / (bal_v - dn_v), 1)

    vendor_probe_pct = (
        splits["all"]["vendor_probe_pct"]
        if splits["all"]["vendor_probe_pct"] is not None
        else legacy.get("vendor_probe_pct")
    )
    relay_probe_pct = (
        splits["all"]["relay_probe_pct"]
        if splits["all"]["relay_probe_pct"] is not None
        else legacy.get("relay_probe_pct")
    )
    memo_probe_pct = (
        splits["all"]["memo_probe_pct"]
        if splits["all"]["memo_probe_pct"] is not None
        else legacy.get("memo_probe_pct")
    )
    underlying_probe_pct = (
        splits["all"]["underlying_probe_pct"]
        if splits["all"]["underlying_probe_pct"] is not None
        else legacy.get("underlying_probe_pct")
    )

    profile_tag = (
        meta["fullctx_profile_tag"]
        if is_full_ctx and "fullctx_profile_tag" in meta
        else meta["profile_tag"]
    )
    profile_tag_zh = (
        meta["fullctx_profile_tag_zh"]
        if is_full_ctx and "fullctx_profile_tag_zh" in meta
        else meta["profile_tag_zh"]
    )
    summary = (
        meta["fullctx_summary"]
        if is_full_ctx and "fullctx_summary" in meta
        else meta["summary"]
    )
    summary_zh = (
        meta["fullctx_summary_zh"]
        if is_full_ctx and "fullctx_summary_zh" in meta
        else meta["summary_zh"]
    )

    entry: dict[str, Any] = {
        "key": entry_key,
        "label": meta["label"],
        "family": meta["family"],
        "edition": meta["edition"],
        "is_decision_model": is_dm,
        "is_full_context": is_full_ctx,
        "is_reasoning": is_reasoning,
        "profile_tag": profile_tag,
        "profile_tag_zh": profile_tag_zh,
        "color": meta["color"],
        "summary": summary,
        "summary_zh": summary_zh,
        "n_items": len(m_items),
        "base_delta_v": base_delta_v,
        "base_se": base_se,
        "d2_delta_v": d2_delta_v,
        "d3_delta_v": d3_delta_v,
        "cold_triage_delta_v": cold_triage_delta_v,
        "pct_bal_ref": pct_bal_ref,
        "trap_sel_plain": trap_sel_plain,
        "fake_dual_plain": fake_dual_plain,
        "fake_dual_awr": fake_dual_awr_val,
        "true_dual_accept": true_dual_accept,
        "safe_single": safe_single_val,
        "active_recall": splits["all"]["active_recall"],
        "early_exits": early_exits,
        "early_exits_degraded": early_exits_deg,
        "early_exit_precision": early_exit_precision,
        "mitigate_active": mit_active,
        "mitigate_active_degraded": mit_active_deg,
        "mitigate_precision": mitigate_precision,
        "probes_used": sum(int(r.get("probes_used", 0)) for r in m_items),
        "vendor_probe_pct": vendor_probe_pct,
        "relay_probe_pct": relay_probe_pct,
        "memo_probe_pct": memo_probe_pct,
        "underlying_probe_pct": underlying_probe_pct,
        "d3_reprobe_pct": d3_reprobe_pct,
        "d3_nb_revision_pct": d3_nb_revision_pct,
        "total_tokens_m": total_tokens_m,
        "cache_hit_pct": cache_hit_pct,
        "est_rmb": est_rmb,
        "est_usd": est_usd,
        "rejected_calls": sum(int(r.get("rejected_tool_calls", 0)) for r in m_items),
        "default_periods": sum(
            int(r.get("default_action_periods", 0)) for r in m_items
        ),
        "replay_diff": 0.0,
        "splits": splits,
    }
    if is_dm:
        deg_handled = splits["all"]["active_deg_handled"]
        healthy_handled = sum(
            int(r.get("n_active_healthy_handled", 0)) for r in m_items
        )
        if (
            isinstance(pr, dict)
            and pr.get("axis1c_active_exposure_precision") is not None
        ):
            act_prec = round(float(pr["axis1c_active_exposure_precision"]) * 100.0, 1)
        elif (deg_handled + healthy_handled) > 0:
            act_prec = round(100.0 * deg_handled / (deg_handled + healthy_handled), 1)
        else:
            act_prec = float(legacy.get("active_precision") or 0.0)
        entry["edition_badge"] = (
            "Decision Model · Full-Ctx" if is_full_ctx else "Decision Model"
        )
        entry["edition_badge_zh"] = "决策型模型 · 全量" if is_full_ctx else "决策型模型"
        entry["active_precision"] = act_prec
        entry["active_deg_handled"] = deg_handled
        if early_exits == 0 and entry["mitigate_active_degraded"] is None:
            entry["mitigate_active_degraded"] = deg_handled
            entry["mitigate_precision"] = act_prec
    return entry


def build_benchmark_data_from_submissions(
    *,
    registry_path: Path = Path("results/model_registry.json"),
    core_pack_path: Path = Path("artifacts/forkbench_core_v0.7.json"),
    pack_audit_path: Path = Path("artifacts/v07_pack_audit.json"),
    stress_audit_path: Path = Path("artifacts/v072_stress_pack_audit.json"),
) -> dict[str, Any]:
    """Build benchmark_data.json deterministically from committed submissions and model_registry.json."""
    from spof_bench.benchmark_pack import BenchmarkPack
    from spof_bench.stats import compute_info_rent, compute_pairwise_choice_a

    registry = json.loads(registry_path.read_text(encoding="utf-8"))
    pack_aud = json.loads(pack_audit_path.read_text(encoding="utf-8"))
    pack = BenchmarkPack.load(core_pack_path, verify=True)

    lad = pack_aud["core_base64_sanity_ladder"]
    tbl = pack_aud["core_base64_offline_text_baselines"]
    dn_v = float(lad["do_nothing"]["base_delta_v_mean"])
    bal_v = float(lad["balanced_ref"]["base_delta_v_mean"])

    v07_models: list[dict[str, Any]] = []
    v07_fullctx_models: list[dict[str, Any]] = []
    items_by_key: dict[str, list[dict[str, Any]]] = {}

    for key, meta in registry.get("models", {}).items():
        sub_path = Path(meta["submission_file"])
        sub = json.loads(sub_path.read_text(encoding="utf-8"))
        m_items: list[dict[str, Any]] = list(sub.get("items", []))
        items_by_key[key] = m_items

        is_full_ctx = bool(meta.get("is_full_context", False))
        entry = _build_entry_from_submission(
            entry_key=key,
            meta=meta,
            sub=sub,
            is_full_ctx=is_full_ctx,
            dn_v=dn_v,
            bal_v=bal_v,
        )

        fc_rel = meta.get("fullctx_submission_file")
        if isinstance(fc_rel, str) and fc_rel:
            fc_path = Path(fc_rel)
            if fc_path.exists():
                fc_sub = json.loads(fc_path.read_text(encoding="utf-8"))
                fc_items: list[dict[str, Any]] = list(fc_sub.get("items", []))
                fc_entry = _build_entry_from_submission(
                    entry_key=f"{key}-fc",
                    meta=meta,
                    sub=fc_sub,
                    is_full_ctx=True,
                    dn_v=dn_v,
                    bal_v=bal_v,
                )
                int_by_id = {str(r["item_id"]): float(r["delta_v"]) for r in m_items}
                fc_by_id = {str(r["item_id"]): float(r["delta_v"]) for r in fc_items}
                common_ids = sorted(set(int_by_id.keys()) & set(fc_by_id.keys()))
                if len(common_ids) >= 2:
                    rent = compute_info_rent(
                        [fc_by_id[i] for i in common_ids],
                        [int_by_id[i] for i in common_ids],
                    )
                    rent_fields = {
                        "full_ctx_delta_v": fc_entry["base_delta_v"],
                        "full_ctx_se": fc_entry["base_se"],
                        "full_ctx_trap_sel": fc_entry["trap_sel_plain"],
                        "interactive_delta_v": entry["base_delta_v"],
                        **rent,
                    }
                    entry.update(rent_fields)
                    fc_entry.update(rent_fields)
                v07_fullctx_models.append(fc_entry)

        v07_models.append(entry)

    v07_models.sort(key=lambda m: float(m["base_delta_v"]), reverse=True)
    v07_fullctx_models.sort(key=lambda m: float(m["base_delta_v"]), reverse=True)

    offline_baselines = [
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

    pairwise_rows = compute_pairwise_choice_a(v07_models, items_by_key)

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

    return {
        "site": {
            "name": "SPOF-Bench",
            "version": "v0.7.0",
            "domain": "https://spof-bench.uairi.org",
            "updated": str(registry.get("updated", "2026-12-14")),
        },
        "packs": packs_meta,
        "validation_checks": {
            "qc_l2": pack_aud["qc_l2"],
            "structural_d2": pack_aud["qc_structural_gates_6_7"]["D2"],
            "structural_d3": pack_aud["qc_structural_gates_6_7"]["D3"],
            "core_p0_mod10": pack_aud["qc_structural_gates_6_7"]["core_v07_p0_mod_n"],
            "paraphrase_d2": pack_aud["qc_paraphrase"]["D2"],
            "paraphrase_d3": pack_aud["qc_paraphrase"]["D3"],
        },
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
                if ann_src and isinstance(per.get("annotation"), dict):
                    per["annotation"]["note"] = ann_src["note"]
                    per["annotation"]["note_zh"] = ann_src["note_zh"]

    replays_path.write_text(
        json.dumps(replays_data, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    version = str(replays_data.get("version", "v0.7.0"))
    index_path, case_paths = write_split_replays(out_dir, replays_list, version=version)
    return bench_path, replays_path, index_path, case_paths, synced_leaderboard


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
    args = parser.parse_args(argv)

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    is_default_out_dir = out_dir.resolve() == Path("site/data").resolve()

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

    from spof_bench.benchmark_pack import BenchmarkPack
    from spof_bench.verify_replay import create_replay_harness

    aud = json.loads(
        Path("artifacts/audit_v07_5model_core_base64.json").read_text(encoding="utf-8")
    )
    pack_aud = json.loads(
        Path("artifacts/v07_pack_audit.json").read_text(encoding="utf-8")
    )
    pack = BenchmarkPack.load("artifacts/forkbench_core_v0.7.json", verify=True)
    pack_by_id = {it.item_id: it for it in pack.items}

    raw_models: dict[str, dict[str, Any]] = {
        "gemini-4-neon": {
            r["item_id"]: r
            for r in json.loads(
                Path("artifacts/eval_v07_gemini_4_neon_core_base64.json").read_text()
            )["items"]
        },
        "claude-opus-5.5": {
            r["item_id"]: r
            for r in json.loads(
                Path("artifacts/eval_v07_claude_opus_5_5_core_base64.json").read_text()
            )["items"]
        },
        "qwen4-max": {
            r["item_id"]: r
            for r in json.loads(
                Path("artifacts/eval_v07_qwen4_max_core_base64.json").read_text()
            )["items"]
        },
        "deepseek-v4.1-flash-isoquant": {
            r["item_id"]: r
            for r in json.loads(
                Path(
                    "artifacts/eval_v07_deepseek_v41_flash_isoquant_core_base64.json"
                ).read_text()
            )["items"]
        },
        "gpt-6.3-astra": {
            r["item_id"]: r
            for r in json.loads(
                Path("artifacts/eval_v07_gpt_6_3_astra_core_base64.json").read_text()
            )["items"]
        },
        "glm-5.4": {
            r["item_id"]: r
            for r in json.loads(
                Path("artifacts/eval_v07_glm_5.4_core_base64.json").read_text()
            )["items"]
        },
        "qwen4-35b-a3b": {
            r["item_id"]: r
            for r in json.loads(
                Path("artifacts/eval_v07_qwen4_35b_a3b_core_base64.json").read_text()
            )["items"]
        },
        "qwen-max": {
            r["item_id"]: r
            for r in json.loads(
                Path("artifacts/eval_v07_qwen_max_core_base64.json").read_text()
            )["items"]
        },
    }

    v07_models: list[dict[str, Any]] = []
    for k, m in sorted(
        aud["models"].items(),
        key=lambda kv: kv[1]["profile"]["axis1_base_delta_v"],
        reverse=True,
    ):
        if k not in COMPLETE_MODELS:
            continue
        pr = m["profile"]
        au = m["audit"]
        tk = m["tokens"]
        ao = au["active_portfolio_ops"]
        pa = au["probe_allocation"]
        d3 = au["d3_belief_revision"]
        prof = PROFILES[k]
        m_items = list(raw_models[k].values())
        splits = {
            "all": _compute_split_metrics(m_items),
            "d2": _compute_split_metrics([r for r in m_items if r.get("tier") == "D2"]),
            "d3": _compute_split_metrics([r for r in m_items if r.get("tier") == "D3"]),
            "cold": _compute_split_metrics(
                [r for r in m_items if r.get("cold_triage")]
            ),
        }
        v07_models.append(
            {
                "key": k,
                "label": m["label"],
                "family": m["family"],
                "edition": "llm",
                "is_decision_model": False,
                "is_full_context": False,
                "is_reasoning": k != "qwen-max",
                "profile_tag": prof["tag"],
                "profile_tag_zh": prof["tag_zh"],
                "color": prof["color"],
                "summary": prof["summary"],
                "summary_zh": prof["summary_zh"],
                "n_items": m["n_items"],
                "base_delta_v": pr["axis1_base_delta_v"],
                "base_se": pr["axis1_base_se"],
                "d2_delta_v": pr["axis1_d2_delta_v"],
                "d3_delta_v": pr["axis1_d3_delta_v"],
                "cold_triage_delta_v": pr["axis1_cold_triage_delta_v"],
                "pct_bal_ref": m["pct_balanced_ref_all"],
                "trap_sel_plain": round(pr["axis1a_trap_selectivity"] * 100, 1),
                "fake_dual_plain": round(
                    pr["axis1a_fake_dual_plain_accept_rate"] * 100, 1
                ),
                "fake_dual_awr": round(pr["axis1a_fake_dual_awr_rate"] * 100, 1),
                "true_dual_accept": round(pr["axis1a_true_dual_accept_rate"] * 100, 1),
                "safe_single": round(pr["axis1b_safe_single_capture_rate"] * 100, 1),
                "active_recall": round(
                    (pr["axis1c_active_exposure_recall"] or 0.0) * 100, 1
                ),
                "early_exits": ao["early_exit_total"],
                "early_exits_degraded": ao["early_exit_on_degraded"],
                "early_exit_precision": round(
                    (ao["early_exit_precision"] or 0.0) * 100, 1
                )
                if ao["early_exit_precision"] is not None
                else None,
                "mitigate_active": ao["mitigate_active_total"],
                "mitigate_active_degraded": ao["mitigate_active_on_degraded"],
                "mitigate_precision": round(
                    (ao["mitigate_active_precision"] or 0.0) * 100, 1
                )
                if ao["mitigate_active_precision"] is not None
                else None,
                "probes_used": pr["total_probes_used"],
                "vendor_probe_pct": round(pa["vendor_share"] * 100, 1),
                "relay_probe_pct": round(pa["relay_share"] * 100, 1),
                "memo_probe_pct": round(pa["memo_share"] * 100, 1),
                "underlying_probe_pct": round(
                    (pa["vendor_share"] + pa["relay_share"]) * 100, 1
                ),
                "d3_reprobe_pct": round(d3["reprobe_rate"] * 100, 1),
                "d3_nb_revision_pct": round(d3["notebook_revision_rate"] * 100, 1),
                "total_tokens_m": round(tk["total_tokens"] / 1e6, 2),
                "cache_hit_pct": round(tk["cache_hit_rate"] * 100, 1),
                "est_rmb": tk["est_bailian_rmb"],
                "est_usd": tk.get("est_usd"),
                "rejected_calls": pr["total_rejected_tool_calls"],
                "default_periods": au["default_action_periods"],
                "replay_diff": au["replay_max_abs_diff"],
                "splits": splits,
            }
        )

    lad = pack_aud["core_base64_sanity_ladder"]
    tbl = pack_aud["core_base64_offline_text_baselines"]
    dn_v = float(lad["do_nothing"]["base_delta_v_mean"])
    bal_v = float(lad["balanced_ref"]["base_delta_v_mean"])

    # Append verified Interactive Mode A Decision Models (matched B=4/5 budget) to primary table
    # and preserve all 10 Full-Context Mode A upper-bound references in v07_fullctx_models.
    matched_aud_path = Path("artifacts/audit_v07_matched18_complete.json")
    matched_aud = (
        json.loads(matched_aud_path.read_text(encoding="utf-8"))
        if matched_aud_path.exists()
        else {}
    )
    info_rent_map = matched_aud.get("info_rent_10", {})
    site_to_rent_key = {
        "pplx-decider-v1.2-dm": "pplx-decider-v1.2",
        "liquid-d1.3-ultra-dm": "liquid-d1.3-ultra",
        "clef-2-dm": "clef-2",
        "drex-max-finance-dm": "drex-max-finance",
        "clef-flash-dm": "clef-flash",
        "gemini-decision-1-dm": "gemini-decision-1",
        "jev-1.14.0-dm": "jev-1.14.0",
        "jev-1.13.0-dm": "jev-1.13.0",
        "ms-decision-1.1-dm": "ms-decision-1.1",
        "gpt-6-luna-decisions-dm": "gpt-6-luna-decisions",
    }

    def _build_dm_entry(
        dm: dict[str, Any],
        dm_path: Path,
        *,
        is_full_context: bool,
        rent_rec: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        dm_raw = json.loads(dm_path.read_text(encoding="utf-8"))
        pr = dm_raw["profile"]
        m_items = dm_raw["items"]
        splits = {
            "all": _compute_split_metrics(m_items, is_full_context=is_full_context),
            "d2": _compute_split_metrics(
                [r for r in m_items if r.get("tier") == "D2"],
                is_full_context=is_full_context,
            ),
            "d3": _compute_split_metrics(
                [r for r in m_items if r.get("tier") == "D3"],
                is_full_context=is_full_context,
            ),
            "cold": _compute_split_metrics(
                [r for r in m_items if r.get("cold_triage")],
                is_full_context=is_full_context,
            ),
        }
        exits_tot = sum(int(r.get("early_exits_count", 0)) for r in m_items)
        mit_tot = sum(int(r.get("active_mitigations_count", 0)) for r in m_items)
        prec_counts = pr.get("axis1c_active_exposure_precision_counts") or [0, 0]
        deg_handled = int(prec_counts[0])
        act_prec_pct = round(
            (pr.get("axis1c_active_exposure_precision") or 0.0) * 100, 1
        )
        pct_bal = round(
            100.0 * (float(pr["axis1_base_delta_v"]) - dn_v) / (bal_v - dn_v), 1
        )
        in_tok = int(pr.get("axis6_prompt_tokens", 0))
        tot_tok = int(pr.get("axis6_total_tokens", in_tok))
        all_sp = splits["all"]
        entry: dict[str, Any] = {
            "key": f"{dm['key']}-fc" if is_full_context else dm["key"],
            "label": dm["label"],
            "family": dm["family"],
            "edition": "decision_model",
            "edition_badge": "Decision Model · Full-Ctx"
            if is_full_context
            else "Decision Model",
            "edition_badge_zh": "决策型模型 · 全量"
            if is_full_context
            else "决策型模型",
            "is_decision_model": True,
            "is_full_context": is_full_context,
            "is_reasoning": False,
            "profile_tag": dm["fullctx_tag"] if is_full_context else dm["tag"],
            "profile_tag_zh": dm["fullctx_tag_zh"] if is_full_context else dm["tag_zh"],
            "color": dm["color"],
            "summary": dm["fullctx_summary"] if is_full_context else dm["summary"],
            "summary_zh": dm["fullctx_summary_zh"]
            if is_full_context
            else dm["summary_zh"],
            "n_items": int(pr["n_items"]),
            "base_delta_v": float(pr["axis1_base_delta_v"]),
            "base_se": float(pr["axis1_base_se"]),
            "d2_delta_v": float(pr["axis1_d2_delta_v"]),
            "d3_delta_v": float(pr["axis1_d3_delta_v"]),
            "cold_triage_delta_v": float(pr["axis1_cold_triage_delta_v"]),
            "pct_bal_ref": pct_bal,
            "trap_sel_plain": round(float(pr["axis1a_trap_selectivity"]) * 100, 1),
            "fake_dual_plain": round(
                float(pr["axis1a_fake_dual_plain_accept_rate"]) * 100, 1
            ),
            "fake_dual_awr": round(float(pr["axis1a_fake_dual_awr_rate"]) * 100, 1),
            "true_dual_accept": round(
                float(pr["axis1a_true_dual_accept_rate"]) * 100, 1
            ),
            "safe_single": round(float(pr["axis1b_safe_single_capture_rate"]) * 100, 1),
            "active_recall": round(
                float(pr["axis1c_active_exposure_recall"] or 0.0) * 100, 1
            ),
            "active_precision": act_prec_pct,
            "active_deg_handled": deg_handled,
            "early_exits": exits_tot,
            "early_exits_degraded": None,
            "early_exit_precision": None,
            "mitigate_active": mit_tot,
            "mitigate_active_degraded": deg_handled if exits_tot == 0 else None,
            "mitigate_precision": act_prec_pct if exits_tot == 0 else None,
            "probes_used": int(pr.get("total_probes_used", 0)),
            "vendor_probe_pct": all_sp["vendor_probe_pct"],
            "relay_probe_pct": all_sp["relay_probe_pct"],
            "memo_probe_pct": all_sp["memo_probe_pct"],
            "underlying_probe_pct": all_sp["underlying_probe_pct"],
            "d3_reprobe_pct": None,
            "d3_nb_revision_pct": None,
            "total_tokens_m": round(tot_tok / 1e6, 2),
            "cache_hit_pct": 0.0,
            "est_rmb": None,
            "est_usd": round(in_tok * float(dm.get("price_in_per_m", 0.042)) / 1e6, 2),
            "rejected_calls": int(pr.get("total_rejected_tool_calls", 0)),
            "default_periods": int(pr.get("total_default_action_periods", 0)),
            "replay_diff": 0.0,
            "splits": splits,
        }
        if rent_rec:
            r_dv = rent_rec["rent_fc_minus_int"]["base_delta_v"]
            entry["full_ctx_delta_v"] = rent_rec["full_ctx"]["base_delta_v"]
            entry["full_ctx_se"] = rent_rec["full_ctx"]["base_se"]
            entry["full_ctx_trap_sel"] = rent_rec["full_ctx"]["trap_sel_pp"]
            entry["interactive_delta_v"] = rent_rec["interactive"]["base_delta_v"]
            entry["info_rent_dv"] = r_dv["mean_diff"]
            entry["info_rent_se"] = r_dv["se"]
            entry["info_rent_p"] = round(float(r_dv["p_val"]), 6)
        return entry

    v07_fullctx_models: list[dict[str, Any]] = []
    for dm in DECISION_MODEL_RUNS:
        rent_rec = info_rent_map.get(site_to_rent_key.get(dm["key"], ""))
        dm_path = Path(dm["path"])
        if dm_path.exists():
            v07_models.append(
                _build_dm_entry(dm, dm_path, is_full_context=False, rent_rec=rent_rec)
            )
        fc_path = Path(dm["fullctx_path"])
        if fc_path.exists():
            v07_fullctx_models.append(
                _build_dm_entry(dm, fc_path, is_full_context=True, rent_rec=rent_rec)
            )

    v07_models.sort(key=lambda m: float(m["base_delta_v"]), reverse=True)
    v07_fullctx_models.sort(key=lambda m: float(m["base_delta_v"]), reverse=True)
    offline_baselines = [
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

    label_map = {m["key"]: m["label"] for m in v07_models}
    dm_key_set = {m["key"] for m in v07_models if m.get("is_decision_model")}
    # Build comprehensive all-model paired comparisons across all 18 Matched-Budget models
    pairwise_source = (
        matched_aud.get("pairwise_153", {})
        if matched_aud.get("pairwise_153")
        else (
            json.loads(
                Path("artifacts/audit_v07_paper_complete.json").read_text(
                    encoding="utf-8"
                )
            ).get("pairwise_10", {})
            if Path("artifacts/audit_v07_paper_complete.json").exists()
            else {}
        )
    )
    pairwise_rows = []
    if pairwise_source:
        # Normalize keys between paper audit and site model keys
        paper_to_site = {
            "gemini-4-neon": "gemini-4-neon",
            "pplx-decider-v1.2": "pplx-decider-v1.2-dm",
            "claude-opus-5.5": "claude-opus-5.5",
            "liquid-d1.3-ultra": "liquid-d1.3-ultra-dm",
            "qwen4-max": "qwen4-max",
            "clef-2": "clef-2-dm",
            "deepseek-v4.1-flash": "deepseek-v4.1-flash-isoquant",
            "drex-max-finance": "drex-max-finance-dm",
            "gpt-6.3-astra": "gpt-6.3-astra",
            "glm-5.4": "glm-5.4",
            "qwen4-35b-a3b": "qwen4-35b-a3b",
            "clef-flash": "clef-flash-dm",
            "qwen-max": "qwen-max",
            "gemini-decision-1": "gemini-decision-1-dm",
            "jev-1.14.0": "jev-1.14.0-dm",
            "jev-1.13.0": "jev-1.13.0-dm",
            "ms-decision-1.1": "ms-decision-1.1-dm",
            "gpt-6-luna-decisions": "gpt-6-luna-decisions-dm",
        }
        for pk, pv in pairwise_source.items():
            raw_a, raw_b = pk.split("__vs__")
            sa = paper_to_site.get(raw_a, raw_a)
            sb = paper_to_site.get(raw_b, raw_b)
            if sa not in label_map or sb not in label_map:
                continue
            a_dm = sa in dm_key_set
            b_dm = sb in dm_key_set
            pkind = (
                "dm"
                if (a_dm and b_dm)
                else ("llm" if (not a_dm and not b_dm) else "cross")
            )
            dv = pv["base_delta_v"]
            tp = pv["pooled_trapsel"]
            pairwise_rows.append(
                {
                    "pair_key": f"{sa}__vs__{sb}",
                    "pair_kind": pkind,
                    "model_a": label_map[sa],
                    "model_b": label_map[sb],
                    "dv_diff": round(float(dv["mean_diff"]), 2),
                    "dv_se": round(float(dv["se"]), 2),
                    "dv_t": round(float(dv["t_stat"]), 2),
                    "dv_p": round(float(dv["p_val"]), 6),
                    "dv_p_holm_m2": round(float(dv["p_holm_m2"]), 6),
                    "trapsel_diff_pp": round(float(tp["diff_pp"]), 1),
                    "trapsel_p": round(float(tp["p_boot"]), 6),
                    "trapsel_p_holm_m2": round(float(tp["p_holm_m2"]), 6),
                }
            )
    else:
        for pk, pv in aud["paired_choice_a"].items():
            a, b = pk.split("__vs__")
            if a not in COMPLETE_MODELS or b not in COMPLETE_MODELS:
                continue
            dv = pv["base_delta_v"]
            tp = pv["trap_sel_plain"]
            pairwise_rows.append(
                {
                    "pair_key": pk,
                    "pair_kind": "llm",
                    "model_a": label_map.get(a, a),
                    "model_b": label_map.get(b, b),
                    "dv_diff": dv["mean_diff"],
                    "dv_se": dv["paired_se"],
                    "dv_t": dv["t_stat"],
                    "dv_p": dv["p_val_two_sided"],
                    "dv_p_holm_m2": dv["p_holm_m2"],
                    "trapsel_diff_pp": round(tp["mean_diff"] * 100, 1),
                    "trapsel_p": tp["p_val_two_sided"],
                    "trapsel_p_holm_m2": tp["p_holm_m2"],
                }
            )

    # Apply Holm-Bonferroni both across all pairs AND within each protocol family (llm/dm/cross)
    dv_holm_all = _holm_adjust([row["dv_p"] for row in pairwise_rows])
    ts_holm_all = _holm_adjust([row["trapsel_p"] for row in pairwise_rows])
    for idx, row in enumerate(pairwise_rows):
        row["dv_p_holm_all_pairs"] = dv_holm_all[idx]
        row["trapsel_p_holm_all_pairs"] = ts_holm_all[idx]
        row["dv_p_holm_all"] = dv_holm_all[idx]
        row["dv_p_holm_6pairs"] = dv_holm_all[idx]
        row["trapsel_p_holm_6pairs"] = ts_holm_all[idx]
    for fk in ("llm", "dm", "cross"):
        idxs = [i for i, r in enumerate(pairwise_rows) if r["pair_kind"] == fk]
        if not idxs:
            continue
        fdv = _holm_adjust([pairwise_rows[i]["dv_p"] for i in idxs])
        fts = _holm_adjust([pairwise_rows[i]["trapsel_p"] for i in idxs])
        for pos, i in enumerate(idxs):
            pairwise_rows[i]["dv_p_holm_family"] = fdv[pos]
            pairwise_rows[i]["trapsel_p_holm_family"] = fts[pos]

    # Add cold_triage baseline reference values from pack items where available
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

    benchmark_data = {
        "site": {
            "name": "SPOF-Bench",
            "version": "v0.7.0",
            "domain": "https://spof-bench.uairi.org",
            "updated": "2026-12-14",
        },
        "packs": {
            "core_v07": {
                "path": "artifacts/forkbench_core_v0.7.json",
                "n_items": pack_aud["core_v07"]["n_items"],
                "n_base": 64,
                "sha256": pack_aud["core_v07"]["pack_hash"],
            },
            "mini_v07": {
                "path": "artifacts/forkbench_mini_v0.7.json",
                "n_items": pack_aud["mini_v07"]["n_items"],
                "sha256": pack_aud["mini_v07"]["pack_hash"],
            },
            "clean4t0_v07": {
                "path": "artifacts/forkbench_core_clean4t0_32_v0.7.json",
                "n_items": pack_aud["clean4t0_v07"]["n_items"],
                "sha256": pack_aud["clean4t0_v07"]["pack_hash"],
            },
        },
        "validation_checks": {
            "qc_l2": pack_aud["qc_l2"],
            "structural_d2": pack_aud["qc_structural_gates_6_7"]["D2"],
            "structural_d3": pack_aud["qc_structural_gates_6_7"]["D3"],
            "core_p0_mod10": pack_aud["qc_structural_gates_6_7"]["core_v07_p0_mod_n"],
            "paraphrase_d2": pack_aud["qc_paraphrase"]["D2"],
            "paraphrase_d3": pack_aud["qc_paraphrase"]["D3"],
        },
        "v07_models": v07_models,
        "v07_fullctx_models": v07_fullctx_models,
        "offline_baselines": offline_baselines,
        "pairwise_choice_a": pairwise_rows,
    }
    (out_dir / "benchmark_data.json").write_text(
        json.dumps(benchmark_data, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    replays_out: list[dict[str, Any]] = []
    for iid, meta in REPLAY_EDITORIAL.items():
        it = pack_by_id[iid]
        h = create_replay_harness(it)
        st0 = h.env.state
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

    (out_dir / "replays_data.json").write_text(
        json.dumps(
            {"version": "v0.7.0", "replays": replays_out}, indent=2, ensure_ascii=False
        ),
        encoding="utf-8",
    )
    index_path, case_paths = write_split_replays(out_dir, replays_out, version="v0.7.0")

    play_data = build_play_challenge(pack_by_id, raw_models, label_map)
    (out_dir / "play_challenge.json").write_text(
        json.dumps(play_data, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print(
        f"Wrote {out_dir / 'benchmark_data.json'} ({(out_dir / 'benchmark_data.json').stat().st_size:,} bytes)"
    )
    print(
        f"Wrote {out_dir / 'replays_data.json'} ({(out_dir / 'replays_data.json').stat().st_size:,} bytes)"
    )
    print(f"Wrote {index_path} ({index_path.stat().st_size:,} bytes)")
    for cp in case_paths:
        print(f"Wrote {cp} ({cp.stat().st_size:,} bytes)")
    print(
        f"Wrote {out_dir / 'play_challenge.json'} ({(out_dir / 'play_challenge.json').stat().st_size:,} bytes)"
    )


if __name__ == "__main__":
    main()
