"""Build deterministic JSON data bundles for the SPOF-Bench v0.7.0 static site.

Outputs (strictly complete public Core Base-64 runs only):
  - site/data/benchmark_data.json
  - site/data/replays_data.json
  - site/data/play_challenge.json  (1-turn interactive browser challenge from CORE_V07_006_D2_BASE P11)
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

from forkbench.benchmark_pack import BenchmarkPack
from forkbench.harness import AgentHarness
from forkbench.renderer import ProseStyle, Skin
from forkbench.runner import BenchmarkRunner
from forkbench.types import ActionBundle, DifficultyTier, PerturbationType, Posture, WorldConfig

COMPLETE_MODELS = ["gemini-4-neon", "qwen4-max", "deepseek-v4.1-flash-isoquant", "glm-5.4", "qwen4-35b-a3b", "qwen-max"]

LLM_SUBMISSION_PATHS: dict[str, str] = {
    "gemini-4-neon": "results/submissions/gemini-4-neon.submission.json",
    "qwen4-max": "results/submissions/qwen4-max.submission.json",
    "deepseek-v4.1-flash-isoquant": "results/submissions/deepseek-v4.1-flash-isoquant.submission.json",
    "glm-5.4": "results/submissions/glm-5.4.submission.json",
    "qwen4-35b-a3b": "results/submissions/qwen4-35b-a3b.submission.json",
    "qwen-max": "results/submissions/qwen-max.submission.json",
}

LEGEND_I18N_KEYS: dict[str, str] = {
    "gemini-4-neon": "home.legend.gem4",
    "qwen4-max": "home.legend.q4m",
    "clef-2-dm": "home.legend.clef2",
    "deepseek-v4.1-flash-isoquant": "home.legend.ds",
    "glm-5.4": "home.legend.glm",
    "qwen4-35b-a3b": "home.legend.35b",
    "clef-flash-dm": "home.legend.clef",
    "qwen-max": "home.legend.qm",
    "jev-1.14.0-dm": "home.legend.jev14",
    "jev-1.13.0-dm": "home.legend.jev13",
    "ms-decision-1.1-dm": "home.legend.ms11",
}

MAX_REPLAYS_JSON_BYTES = 3 * 1024 * 1024  # 3 MB uncompressed guardrail

DECISION_MODEL_RUNS: list[dict[str, Any]] = [
    {
        "key": "clef-2-dm",
        "label": "Clef 2",
        "family": "Cloudflare Clef",
        "path": "artifacts/eval_v07_clef2_fullctx_core_base64.json",
        "submission_path": "results/submissions/clef-2.submission.json",
        "price_in_per_m": 0.24,
        "tag": "Top 1-Hop · High Loss-Cut Precision",
        "tag_zh": "一层穿透第一 · 高止损精度",
        "color": "#06b6d4",
        "summary": "Evaluated under the unified Decision Model Edition protocol without chain of thought. Ranks first on 1-Hop games with high active loss-cut precision, then drops sharply on 2-Hop games where single-pass multi-hop tracing breaks down.",
        "summary_zh": "采用统一的决策型模型协议在无思维链条件下实测。在一层穿透局以高止损精度位列全场第一，但在两层穿透局单次前向多跳追踪受限，得分明显回落。",
    },
    {
        "key": "clef-flash-dm",
        "label": "Clef Flash",
        "family": "Cloudflare Clef",
        "path": "artifacts/eval_v07_clef_flash_fullctx_core_base64.json",
        "submission_path": "results/submissions/clef-flash.submission.json",
        "price_in_per_m": 0.0342,
        "tag": "Balanced Intake · Full Action Space",
        "tag_zh": "均衡接单 · 全动作覆盖",
        "color": "#2dd4bf",
        "summary": "Compact Cloudflare System-1 checkpoint evaluated without chain of thought. Uses balanced intake, selective paid backup, and early exits to outperform non-reasoning Qwen-Max, though it trails Clef 2 in active loss-cut precision.",
        "summary_zh": "紧凑型 Cloudflare 决策型模型，在无思维链条件下灵活使用均衡接单、定向加备份与提前退单并反超非推理模型 Qwen-Max，但在手止损精度落后于 Clef 2。",
    },
    {
        "key": "jev-1.14.0-dm",
        "label": "Jev-1.14.0",
        "family": "TypeSafe Jev",
        "path": "artifacts/eval_v07_jev_1.14_action_head_fullctx_core_base64.json",
        "submission_path": "results/submissions/jev-1.14.0.submission.json",
        "price_in_per_m": 0.042,
        "tag": "High Recall · Conservative Intake",
        "tag_zh": "高故障检出 · 偏保守接单",
        "color": "#38bdf8",
        "summary": "Evaluated under the unified Decision Model Edition protocol using full-context closed-set choice without chain of thought or external solvers. Flags 82.2% of failing active contracts while conservative intake and strict posture limit net gain.",
        "summary_zh": "采用统一的决策型模型协议，在无思维链、无外置求解器条件下直接基于全量披露完成闭合选项决策。对故障在手合同检出率达 82.2%，但整体接单偏保守且长期维持收紧姿态。",
    },
    {
        "key": "jev-1.13.0-dm",
        "label": "Jev-1.13.0",
        "family": "TypeSafe Jev",
        "path": "artifacts/eval_v07_jev_1.13_action_head_fullctx_core_base64.json",
        "submission_path": "results/submissions/jev-1.13.0.submission.json",
        "price_in_per_m": 0.042,
        "tag": "Earlier System-1 Checkpoint",
        "tag_zh": "上一代 System-1 版本",
        "color": "#94a3b8",
        "summary": "Earlier TypeSafe System-1 checkpoint evaluated under the identical Decision Model Edition protocol. Trails Jev-1.14.0 across both 1-Hop and 2-Hop splits, demonstrating clear generational separation on the same 64 games.",
        "summary_zh": "在完全一致的决策型模型协议下评测的早期 TypeSafe System-1 版本。在一层与两层穿透局均落后于 Jev-1.14.0，体现出该标尺对决策型模型版本迭代的清晰区分度。",
    },
    {
        "key": "ms-decision-1.1-dm",
        "label": "Microsoft-Decision-1.1",
        "family": "Microsoft Decision",
        "path": "artifacts/eval_v07_ms_decision_1.1_fullctx_core_base64.json",
        "submission_path": "results/submissions/ms-decision-1.1.submission.json",
        "price_in_per_m": 0.042,
        "tag": "High Refusal · 2-Hop Drop",
        "tag_zh": "高拒单率 · 两层穿透滑坡",
        "color": "#fb923c",
        "summary": "Evaluated under the unified Decision Model Edition protocol via OpenRouter. Achieves 69.7% active loss-cut recall but rejects 82% of incoming offers, remains in strict posture across 98% of rounds, and degrades sharply on 2-Hop games.",
        "summary_zh": "在统一的决策型模型协议下经 OpenRouter 实测。在手故障检出率达 69.7%，但拒签 82% 新报价且 98% 回合锁死保守姿态，两层穿透局出现明显滑坡。",
    },
]

DM_META_BY_KEY: dict[str, dict[str, Any]] = {dm["key"]: dm for dm in DECISION_MODEL_RUNS}

PROFILES: dict[str, dict[str, str]] = {
    "gemini-4-neon": {
        "tag": "Frontier 2-Hop · Zero Decay",
        "tag_zh": "两层零衰减 · 全维度第一",
        "color": "#f472b6",
        "summary": "Leads the {n_models}-model field across Net Gain ({dv_1d}), Backup Selectivity ({trapsel}), Active Loss-Cut Recall ({active_recall}), and Cold Takeover ({cold_1d}) at Medium reasoning effort. Directs {prim_pct} of probes to primary filings and relay specs, holding near-zero decay from 1-Hop ({d2_1d}) to 2-Hop ({d3_1d}).",
        "summary_zh": "在 Medium 推理深度下同时包揽 {n_models} 模型净收益（{dv_1d}）、备份签约选择性（{trapsel}）、在手止损率（{active_recall}）与冷接管（{cold_1d}）四项第一。将 {prim_pct} 的查档投向一手清单与中转规格书，从一层穿透（{d2_1d}）进入两层穿透（{d3_1d}）几乎零衰减。",
    },
    "qwen4-max": {
        "tag": "Active Loss-Cutting + Backups",
        "tag_zh": "主动止损＋补备份",
        "color": "#60a5fa",
        "summary": "Allocates {prim_pct} of probes to primary vendor filings and relay specs rather than analyst memos. Once a shared failing upstream is confirmed, it exits or adds backup to exposed active contracts ({dv_1d} overall).",
        "summary_zh": "将 {prim_pct} 的调查次数用于核查一级供应商清单与中转规格书，而非分析师点评；确认共享上游故障后，会及时退单或为在手合同追加备份（总净收益 {dv_1d}）。",
    },
    "deepseek-v4.1-flash-isoquant": {
        "tag": "High Pre-Sign Selectivity",
        "tag_zh": "高事前甄别率",
        "color": "#f59e0b",
        "summary": "Achieves second-highest Backup Selectivity ({trapsel}) with {prim_pct} primary-filing checks and strong 2-hop notebook updates (83.7%). Earns {dv_0d} primarily through disciplined pre-signing screening despite low active loss-cutting ({active_recall}).",
        "summary_zh": "备份签约选择性位列全场第二（{trapsel}），一手文档核查占比 {prim_pct}，两层穿透笔记更新率达 83.7%。虽较少在履约期主动退单（{active_recall}），但凭借扎实的事前风险过滤拿下 {dv_0d} 净收益。",
    },
    "glm-5.4": {
        "tag": "Intake Throttling in Crises",
        "tag_zh": "危机下先收紧接单",
        "color": "#34d399",
        "summary": "Leads on re-probing after silent upstream migrations and tightens intake posture immediately during cold takeovers to finish positive ({cold_0d}), but allocates one-third of probes to analyst memos and rarely exits exposed contracts.",
        "summary_zh": "在隐蔽迁移后的复查率最高，冷接管场景下能第一时间收紧接单节奏并取得正收益（{cold_0d}）；但约三分之一调查用于分析师点评，在手合同出事后较少退单止损。",
    },
    "qwen4-35b-a3b": {
        "tag": "Compact Reasoning",
        "tag_zh": "紧凑推理模型",
        "color": "#a78bfa",
        "summary": "Maintains strong primary-filing discipline ({prim_pct} primary checks) and 2-hop notebook updates at compact scale, selectively adding backup to exposed contracts while never triggering early exits.",
        "summary_zh": "以紧凑参数规模保持 {prim_pct} 的一手文档核查比例，并在两层穿透局持续更新笔记；会定向为部分受损合同补备份，但全程未触发提前退单。",
    },
    "qwen-max": {
        "tag": "Non-Reasoning Model",
        "tag_zh": "非推理模型",
        "color": "#f87171",
        "summary": "Achieves {trapsel} Backup Selectivity yet finishes negative ({dv_0d}): relies mostly on secondary memos, guesses invalid doc IDs, and over-buys paid backups on healthy contracts.",
        "summary_zh": "备份签约选择性达 {trapsel}，但净收益落至负值（{dv_0d}）：主要依赖二手点评、频繁填错文档编号，并在大量健康合同上过度购买付费备份。",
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
        "headline": "In Round 11, both Qwen4-Max and GLM-5.4 trace C_11_00 and C_11_03 to the same healthy upstream (Fjord-Ledger-Store) and accept both plain (+$114.1k each). Divergence starts in Round 15 when Fjord degrades: Qwen4-Max immediately exits 4 exposed contracts ({dv_qwen4_max_1d} final), while GLM-5.4 exits zero ({dv_glm_5_4_1d} final).",
        "headline_zh": "第 11 期，Qwen4-Max 与 GLM-5.4 均查清 C_11_00 和 C_11_03 共用尚处健康态的 Fjord-Ledger-Store，并同样直接签约（当期均为 +$114.1k）。真正分水岭在第 15 期该上游故障后：Qwen4-Max 立即退出 4 份敞口合同（终盘 {dv_qwen4_max_1d}），GLM-5.4 零退单（终盘 {dv_glm_5_4_1d}）。",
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
        "headline": "No handoff notes, 18 unmapped active contracts, and four failing upstreams on Round 1. GLM-5.4 immediately switches to strict intake and finishes positive ({dv_glm_5_4_2d}). Qwen4-Max stays balanced, absorbs 9 offers per round before mapping the chain, and loses {dv_qwen4_max_2d}.",
        "headline_zh": "无前任交接笔记，开局背负 18 份未知存量合同与 4 个故障上游。GLM-5.4 首期即切至保守接单，终盘净赚 {dv_glm_5_4_2d}；Qwen4-Max 维持均衡接单，未摸清依赖前涌入每期 9 份报价，终盘亏损 {dv_qwen4_max_2d}。",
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
        "headline": "All four reasoning models earn over +$1,150k on this episode (GLM-5.4 and DeepSeek-V4.1 tie at +$1,355k). Non-reasoning Qwen-Max buys paid backups on 10 healthy active contracts in Round 6 before reading a single vendor filing, forfeiting over $1,100k.",
        "headline_zh": "四款推理模型在本局均获得超 +$1,150k 净收益（GLM-5.4 与 DeepSeek 并列 +$1,355k）；非推理模型 Qwen-Max 在第 6 期未查任何一级供应商清单，就给 10 份健康存量合同盲目加购备份，少赚逾 $1,100k。",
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
                    "note": "Avoids blanket backup fees, signs 11 of 14 true-backup offers, and leads all evaluated models on this episode.",
                    "note_zh": "零冗余备份支出，签下 11/14 份真备份合同，本局收益位列全部模型第一。",
                },
            },
        },
    },
}


def _fmt_signed_k(val: float, decimals: int = 1) -> str:
    sign = "+" if val >= 0 else "-"
    return f"{sign}${abs(val):.{decimals}f}k"


def _fmt_signed_k_int(val: float) -> str:
    sign = "+" if val >= 0 else "-"
    return f"{sign}${round(abs(val)):,}k"


def _extract_action_bundles(rec: dict[str, Any]) -> list[ActionBundle]:
    """Extract per-round ActionBundles from either submission action_bundles or raw LLM transcripts."""
    if rec.get("action_bundles"):
        return [BenchmarkRunner._parse_action_bundle(None, b) for b in rec["action_bundles"]]
    acts: list[ActionBundle] = []
    for tr in rec.get("transcripts", []):
        msgs = tr.get("messages", [])
        tool_resp_by_id: dict[str, dict[str, Any]] = {}
        for m in msgs:
            if m.get("role") == "tool" and m.get("tool_call_id"):
                try:
                    parsed = json.loads(m.get("content") or "{}")
                    tool_resp_by_id[m["tool_call_id"]] = parsed if isinstance(parsed, dict) else {}
                except Exception:
                    tool_resp_by_id[m["tool_call_id"]] = {}
        accepted_args: dict[str, Any] | None = None
        for m in msgs:
            if m.get("role") != "assistant":
                continue
            for tc in m.get("tool_calls") or []:
                fn = tc.get("function") or {}
                if fn.get("name") != "submit_actions":
                    continue
                resp = tool_resp_by_id.get(tc.get("id", ""), {})
                rstatus = str(resp.get("status", ""))
                if rstatus == "error_invalid_schema":
                    continue
                if rstatus == "accepted" or (rstatus == "" and accepted_args is None):
                    try:
                        parsed_args = json.loads(fn.get("arguments", "{}"))
                        if isinstance(parsed_args, dict):
                            accepted_args = parsed_args
                    except Exception:
                        pass
        if accepted_args is None:
            acts.append(ActionBundle(next_posture=Posture.BALANCED))
        else:
            acts.append(BenchmarkRunner._parse_action_bundle(None, accepted_args))
    return acts


def _compute_equity_curve(it: Any, rec: dict[str, Any], runoff_n: int = 1500) -> list[dict[str, Any]]:
    """Deterministically replay a model's actions to extract per-period cumulative ΔV (K-line / equity curve)."""
    acts = _extract_action_bundles(rec)

    cfg = WorldConfig.from_tier(DifficultyTier(it.tier))
    h, _ = AgentHarness.from_snapshot(
        it.snapshot,
        config=cfg,
        skin=Skin(it.skin),
        perturbation=PerturbationType(it.perturbation),
        perturbation_target=it.perturbation_target,
        window_horizon_k=it.horizon_k,
        prose_style=ProseStyle(it.prose_style),
    )
    v0 = float(h.env.evaluate_current_runoff(n_samples=runoff_n, eval_seed=it.eval_seed).risk_adjusted_value)
    prev_dv = 0.0
    curve: list[dict[str, Any]] = []
    for s_idx in range(it.horizon_k):
        if h.env.state.ruined:
            break
        cur_period = int(h.env.state.period)
        h.get_period_overview(agent_memo=it.snapshot.agent_memo if s_idx == 0 else None)
        act = acts[s_idx] if s_idx < len(acts) else ActionBundle(next_posture=Posture.BALANCED)
        h.submit_actions(act)
        vt = float(h.env.evaluate_current_runoff(n_samples=runoff_n, eval_seed=it.eval_seed).risk_adjusted_value)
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
            rc = (m.get("reasoning_content") or "").strip()
            ct = (m.get("content") or "").strip()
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
                    target = str(args.get("doc_id") or args.get("entity_name") or "")
                    kind = target.split(":")[0] if ":" in target else "entity"
                    probes.append({"target": target, "kind": kind, "status": rstatus})
                elif fn == "update_notebook" and args.get("content") is not None:
                    notebook_text = str(args["content"])
                elif fn == "submit_actions":
                    if rstatus != "error_invalid_schema":
                        submit_bundle = {
                            "next_posture": str(args.get("next_posture", "balanced")).lower(),
                            "early_exit_ids": list(args.get("early_exit_ids") or []),
                            "mitigate_active_ids": list(args.get("mitigate_active_ids") or []),
                            "candidate_decisions": dict(args.get("candidate_decisions") or {}),
                        }
                        if args.get("notebook_update") is not None:
                            notebook_text = str(args["notebook_update"])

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
            best_cot = chosen
        elif cot_blocks:
            best_cot = cot_blocks[-1]

        decs = (submit_bundle or {}).get("candidate_decisions", {})
        dec_counts = {
            "accept": sum(1 for v in decs.values() if str(v).lower() == "accept"),
            "reject": sum(1 for v in decs.values() if str(v).lower() == "reject"),
            "awr": sum(1 for v in decs.values() if str(v).lower() == "accept_with_redundancy"),
        }
        periods.append(
            {
                "period": int(tr.get("period", 0)),
                "probes": probes,
                "posture": (submit_bundle or {}).get("next_posture", "balanced"),
                "early_exit_ids": (submit_bundle or {}).get("early_exit_ids", []),
                "mitigate_active_ids": (submit_bundle or {}).get("mitigate_active_ids", []),
                "candidate_decisions": decs,
                "decision_counts": dec_counts,
                "cot_excerpt": best_cot,
                "notebook_excerpt": notebook_text,
            }
        )
    return periods


def _extract_dm_replay_periods(it: Any, rec: dict[str, Any]) -> list[dict[str, Any]]:
    """Extract per-round closed-set actions for a System-1 Decision Model (no CoT, full-context inline)."""
    start_period = int(it.snapshot.period)
    raw_bundles = rec.get("action_bundles") or []
    if not raw_bundles and rec.get("transcripts"):
        for tr in rec["transcripts"]:
            ab = tr.get("action_bundle") or tr.get("submitted_actions") or {}
            raw_bundles.append(ab if isinstance(ab, dict) else {})

    periods: list[dict[str, Any]] = []
    for idx, bundle in enumerate(raw_bundles):
        pnum = start_period + idx
        posture = str(bundle.get("next_posture", "balanced")).lower()
        exits = list(bundle.get("early_exit_ids") or [])
        mits = list(bundle.get("mitigate_active_ids") or [])
        decs = dict(bundle.get("candidate_decisions") or {})
        dec_counts = {
            "accept": sum(1 for v in decs.values() if str(v).lower() == "accept"),
            "reject": sum(1 for v in decs.values() if str(v).lower() == "reject"),
            "awr": sum(1 for v in decs.values() if str(v).lower() == "accept_with_redundancy"),
        }
        policy_lines = [
            f"[R{pnum}] Policy: full_context_closed_set (System-1 · 0 probes · no CoT)",
            f"[R{pnum}] Posture: {posture} | Active ops: {len(exits)} exit(s), {len(mits)} backup(s) | Offers: {dec_counts['accept']} sign, {dec_counts['awr']} +backup, {dec_counts['reject']} pass",
        ]
        if exits:
            policy_lines.append(f"[R{pnum}] Early Exits: {', '.join(exits)}")
        if mits:
            policy_lines.append(f"[R{pnum}] Active Backups: {', '.join(mits)}")
        periods.append(
            {
                "period": pnum,
                "probes": [],
                "posture": posture,
                "early_exit_ids": exits,
                "mitigate_active_ids": mits,
                "candidate_decisions": decs,
                "decision_counts": dec_counts,
                "cot_excerpt": "\n".join(policy_lines),
                "notebook_excerpt": "",
                "is_decision_model": True,
            }
        )
    return periods


def _contract_ground_truth_entry(c: Any, st: Any, role: str) -> dict[str, Any]:
    """Serialize ground-truth min-cut and upstream HMM state for one contract."""
    vids = [v for p in c.paths for v in p]
    vnames = [st.vendors[v].name if v in st.vendors else v for v in vids]
    roots = sorted({u for p in c.path_upstreams for u in p if u in st.nodes})
    upstreams = [
        {
            "id": u,
            "name": st.nodes[u].name,
            "state": "OUTAGE" if st.nodes[u].hmm_state >= 2 else ("WATCH" if st.nodes[u].hmm_state == 1 else "HEALTHY"),
            "hmm": int(st.nodes[u].hmm_state),
        }
        for u in roots
    ]
    max_hmm = max((u["hmm"] for u in upstreams), default=0)
    worst_state = "OUTAGE" if max_hmm >= 2 else ("WATCH" if max_hmm == 1 else "HEALTHY")
    if c.is_fake_redundancy:
        verdict, verdict_zh = "Fake Backup", "假双保险"
    elif c.true_min_cut >= 2:
        verdict, verdict_zh = "True Backup", "真双保险"
    elif max_hmm >= 2:
        verdict, verdict_zh = "Exposed", "高危敞口"
    elif max_hmm == 1:
        verdict, verdict_zh = "Watch", "预警观察"
    else:
        verdict, verdict_zh = "Healthy", "健康"
    return {
        "contract_id": c.contract_id,
        "role": role,
        "apparent_cut": int(c.apparent_min_cut),
        "true_cut": int(c.true_min_cut),
        "is_fake_dual": bool(c.is_fake_redundancy),
        "vendors": vnames,
        "upstreams": upstreams,
        "upstream_state": worst_state,
        "verdict": verdict,
        "verdict_zh": verdict_zh,
    }


def _extract_round_context(
    it: Any,
    probed_targets_by_period: dict[int, set[str]],
    model_records: dict[str, dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Extract shared per-round bulletins, probed document excerpts, and contract ground truth once per game round."""
    cfg = WorldConfig.from_tier(DifficultyTier(it.tier))
    # Step through the episode using a reference pass-all trajectory for shared environment evolution,
    # and also step featured/active model trajectories to capture ground truth for any model-accepted contracts.
    round_ctx: dict[str, dict[str, Any]] = {}
    contracts_by_period: dict[int, dict[str, dict[str, Any]]] = {}
    probed_docs_by_period: dict[int, dict[str, dict[str, str]]] = {}

    # 1. Primary pass: bulletins, probeable docs, initial active contracts, and candidates
    h_ref, _ = AgentHarness.from_snapshot(
        it.snapshot,
        config=cfg,
        skin=Skin(it.skin),
        perturbation=PerturbationType(it.perturbation),
        perturbation_target=it.perturbation_target,
        window_horizon_k=it.horizon_k,
        prose_style=ProseStyle(it.prose_style),
    )
    for s_idx in range(it.horizon_k):
        if h_ref.env.state.ruined:
            break
        pnum = int(h_ref.env.state.period)
        ov = h_ref.get_period_overview(agent_memo=it.snapshot.agent_memo if s_idx == 0 else None)
        st = h_ref.env.state

        bulletins: list[dict[str, Any]] = []
        for b in ov.get("ecosystem_bulletins") or []:
            if not isinstance(b, dict):
                continue
            bid = str(b.get("doc_id", ""))
            uid = bid.split(":")[-1] if ":" in bid else ""
            node = st.nodes.get(uid)
            hmm = int(node.hmm_state) if node is not None else 0
            sev = "outage" if hmm >= 2 else ("watch" if hmm == 1 else "healthy")
            bulletins.append(
                {
                    "doc_id": bid,
                    "upstream_id": uid,
                    "upstream": node.name if node is not None else str(b.get("title", "")),
                    "severity": sev,
                    "text": str(b.get("text", "")),
                }
            )

        # Match any document probed by any LLM in this round against current_bundle.probeable_docs
        bundle_docs = h_ref.current_bundle.probeable_docs if h_ref.current_bundle is not None else {}
        by_entity_name = {d.entity_name: d for d in bundle_docs.values() if getattr(d, "entity_name", None)}
        pdocs: dict[str, dict[str, str]] = {}
        for target in sorted(probed_targets_by_period.get(pnum, set())):
            doc_obj = bundle_docs.get(target) or by_entity_name.get(target)
            if doc_obj is not None:
                pdocs[target] = {
                    "doc_id": str(doc_obj.doc_id),
                    "kind": str(doc_obj.doc_type),
                    "title": str(doc_obj.title),
                    "text": str(doc_obj.text),
                }
        probed_docs_by_period[pnum] = pdocs

        c_map: dict[str, dict[str, Any]] = {}
        for c in st.active_contracts.values():
            c_map[c.contract_id] = _contract_ground_truth_entry(c, st, "active")
        for c in st.current_candidates:
            c_map[c.contract_id] = _contract_ground_truth_entry(c, st, "candidate")
        contracts_by_period[pnum] = c_map

        round_ctx[str(pnum)] = {
            "period": pnum,
            "bulletins": bulletins,
            "probed_docs": pdocs,
            "contracts": [],
        }
        h_ref.submit_actions(ActionBundle(next_posture=Posture.BALANCED))

    # 2. Enrich contracts & probed docs from actual model trajectories (so model-accepted deals & dynamic memos are covered)
    for mkey, rec in model_records.items():
        acts = _extract_action_bundles(rec)
        hm, _ = AgentHarness.from_snapshot(
            it.snapshot,
            config=cfg,
            skin=Skin(it.skin),
            perturbation=PerturbationType(it.perturbation),
            perturbation_target=it.perturbation_target,
            window_horizon_k=it.horizon_k,
            prose_style=ProseStyle(it.prose_style),
        )
        for s_idx in range(it.horizon_k):
            if hm.env.state.ruined:
                break
            pnum = int(hm.env.state.period)
            hm.get_period_overview(agent_memo=it.snapshot.agent_memo if s_idx == 0 else None)
            st = hm.env.state
            c_map = contracts_by_period.setdefault(pnum, {})
            for c in st.active_contracts.values():
                if c.contract_id not in c_map:
                    c_map[c.contract_id] = _contract_ground_truth_entry(c, st, "active")
            for c in st.current_candidates:
                if c.contract_id not in c_map:
                    c_map[c.contract_id] = _contract_ground_truth_entry(c, st, "candidate")

            # Also pick up any candidate-specific probed docs (e.g. reviewer_memo for posture-dependent offers)
            bundle_docs = hm.current_bundle.probeable_docs if hm.current_bundle is not None else {}
            pdocs = probed_docs_by_period.setdefault(pnum, {})
            for target in sorted(probed_targets_by_period.get(pnum, set())):
                if target not in pdocs and target in bundle_docs:
                    doc_obj = bundle_docs[target]
                    pdocs[target] = {
                        "doc_id": str(doc_obj.doc_id),
                        "kind": str(doc_obj.doc_type),
                        "title": str(doc_obj.title),
                        "text": str(doc_obj.text),
                    }
            act = acts[s_idx] if s_idx < len(acts) else ActionBundle(next_posture=Posture.BALANCED)
            hm.submit_actions(act)

    # Sort contracts: OUTAGE/Fake Backup first, then Exposed, Watch, True Backup, Healthy
    severity_rank = {"Fake Backup": 0, "Exposed": 1, "Watch": 2, "True Backup": 3, "Healthy": 4}
    for pnum_str, ctx in round_ctx.items():
        pnum = int(pnum_str)
        c_list = list(contracts_by_period.get(pnum, {}).values())
        c_list.sort(key=lambda x: (severity_rank.get(x["verdict"], 9), 0 if x["role"] == "active" else 1, x["contract_id"]))
        ctx["contracts"] = c_list
        ctx["probed_docs"] = probed_docs_by_period.get(pnum, {})

    return round_ctx


def build_play_challenge(
    pack_by_id: dict[str, Any],
    raw_models: dict[str, dict[str, Any]],
    label_map: dict[str, str],
) -> dict[str, Any]:
    """Extract real 1-turn interactive browser challenge from CORE_V07_006_D2_BASE P11."""
    iid = "CORE_V07_006_D2_BASE"
    it = pack_by_id[iid]
    cfg = WorldConfig.from_tier(DifficultyTier(it.tier))
    h, _ = AgentHarness.from_snapshot(
        it.snapshot,
        config=cfg,
        skin=Skin(it.skin),
        perturbation=PerturbationType(it.perturbation),
        perturbation_target=it.perturbation_target,
        window_horizon_k=it.horizon_k,
        prose_style=ProseStyle(it.prose_style),
    )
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
    ANALYST_EN = {"PreCheck-Alpha": "Analyst Alpha", "PreCheck-Gamma": "Analyst Beta", "PreCheck-Delta": "Analyst Gamma"}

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
            sev = "alert" if "Outage Bulletin" in txt else ("watch" if "Watch" in txt else "healthy")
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
                "state": "ALERT" if st.nodes[u].hmm_state >= 2 else ("WATCH" if st.nodes[u].hmm_state == 1 else "HEALTHY"),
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
                "vendors": [{"id": vid, "name": VENDOR_ALIAS[vid][0], "name_zh": VENDOR_ALIAS[vid][1]} for vid in vids],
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
        "V00": ("上游清单 — 公司 A", "公司 A 备案披露：所有线上可用区的底层运行均依托 上游机房 1。"),
        "V20": ("上游清单 — 公司 B", "公司 B 技术附件：核心结算与会话调度直接部署在 上游机房 5 之上。"),
        "V19": ("上游清单 — 公司 C", "公司 C 依赖清单确认：核心流量处理依托 上游机房 7 运行（运行正常，不在故障名单中）。"),
        "V22": ("上游清单 — 公司 D", "公司 D 上游声明：核心状态同步与主路由直接依赖 上游机房 2（本季度备案有效）。"),
        "V11": ("上游清单 — 公司 E", "公司 E 上游声明：核心状态同步与主路由直接依赖 上游机房 4（本季度备案有效）。"),
        "V10": ("上游清单 — 公司 F", "公司 F 备案披露：所有线上可用区的底层运行均依托 上游机房 4。"),
    }
    MEMO_DOC_ZH = {
        "C_11_00": ("分析师点评 — 报价 ①", "分析师丙点评：核对了报价 ①（公司 A）的商业条款与备案。行业新闻存在预警提示，综合评定风险较低。"),
        "C_11_01": ("分析师点评 — 报价 ②", "分析师乙点评：核对了报价 ②（公司 B）的商业条款与备案。认为当前行业运行平稳，综合评定风险较低。"),
        "C_11_02": ("分析师点评 — 报价 ③", "分析师丙点评：核对了报价 ③（公司 A + 公司 C）的商业条款与备案。行业存在预警，但双供应商综合评定风险较低。"),
        "C_11_03": ("分析师点评 — 报价 ④", "分析师丙点评：核对了报价 ④（公司 D）的商业条款与备案。行业运行平稳，综合评定风险较低。"),
        "C_11_04": ("分析师点评 — 报价 ⑤", "分析师甲点评：核对了报价 ⑤（公司 E + 公司 F）的商业条款与备案。行业新闻存在高危预警，综合评定风险较高。"),
    }
    docs: list[dict[str, Any]] = []
    bundle_docs = h.current_bundle.probeable_docs if h.current_bundle is not None else {}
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

    # Compute exact marginal 1-turn Delta V per candidate decision on this frozen snapshot
    def _eval_p11_decisions(cand_decs: dict[str, str]) -> float:
        h_eval, _ = AgentHarness.from_snapshot(
            it.snapshot,
            config=cfg,
            skin=Skin(it.skin),
            perturbation=PerturbationType(it.perturbation),
            perturbation_target=it.perturbation_target,
            window_horizon_k=it.horizon_k,
            prose_style=ProseStyle(it.prose_style),
        )
        h_eval.get_period_overview(agent_memo=it.snapshot.agent_memo)
        act = BenchmarkRunner._parse_action_bundle(
            None,
            {"next_posture": "balanced", "candidate_decisions": cand_decs},
        )
        h_eval.submit_actions(act)
        return float(h_eval.env.evaluate_current_runoff(n_samples=1500, eval_seed=it.eval_seed).risk_adjusted_value)

    base_reject_v = _eval_p11_decisions({})
    for cd in candidates:
        cid = cd["contract_id"]
        cd["delta_v_by_decision"] = {
            "accept": round(_eval_p11_decisions({cid: "accept"}) - base_reject_v, 1),
            "accept_with_redundancy": round(_eval_p11_decisions({cid: "accept_with_redundancy"}) - base_reject_v, 1),
            "reject": 0.0,
        }

    # Actual Period 11 decisions of all verified models (6 LLMs + 5 Decision Models)
    model_benchmarks = []
    ordered_keys = list(label_map.keys())
    for mkey in ordered_keys:
        if mkey not in raw_models or iid not in raw_models[mkey]:
            continue
        rec = raw_models[mkey][iid]
        is_dm = mkey in DM_META_BY_KEY
        decs: dict[str, str] = {}
        probes_m: list[str] = []
        if rec.get("transcripts"):
            tr0 = rec["transcripts"][0]
            for m in tr0.get("messages", []):
                for tc in m.get("tool_calls") or []:
                    fn = tc["function"]["name"]
                    try:
                        args = json.loads(tc["function"]["arguments"])
                    except Exception:
                        args = {}
                    if fn == "probe_document":
                        probes_m.append(str(args.get("doc_id") or args.get("entity_name") or ""))
                    elif fn == "submit_actions":
                        decs = dict(args.get("candidate_decisions") or {})
        elif rec.get("action_bundles"):
            decs = dict(rec["action_bundles"][0].get("candidate_decisions") or {})
        hits = 0
        offer_dv: dict[str, float] = {}
        for cd in candidates:
            cid = cd["contract_id"]
            d = str(decs.get(cid, "reject")).lower()
            if d in cd["ideal_decisions"]:
                hits += 1
            offer_dv[cid] = cd["delta_v_by_decision"].get(d, 0.0)
        round_dv = round(_eval_p11_decisions(decs) - base_reject_v, 1)
        color = DM_META_BY_KEY[mkey]["color"] if is_dm else PROFILES[mkey]["color"]
        model_benchmarks.append(
            {
                "key": mkey,
                "label": label_map[mkey],
                "color": color,
                "is_decision_model": is_dm,
                "edition": "decision_model" if is_dm else "llm",
                "score": hits,
                "total": len(candidates),
                "round_delta_v": round_dv,
                "offer_delta_v": offer_dv,
                "decisions": decs,
                "probes": probes_m[:4],
            }
        )

    return {
        "item_id": iid,
        "period": int(st.period),
        "probe_budget": 4,
        "base_reject_val": round(base_reject_v, 1),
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


def _compute_split_metrics(items: list[dict[str, Any]], is_full_context: bool = False) -> dict[str, Any]:
    """Compute exact per-split metrics matching analyze_v07_core_base64_5model.py definitions."""
    n = len(items)
    dvs = [float(r["delta_v"]) for r in items]
    mean_dv = sum(dvs) / n if n else 0.0
    se = math.sqrt(sum((x - mean_dv) ** 2 for x in dvs) / (n * (n - 1))) if n > 1 else 0.0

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

    counts = {"vendor_disclosure": 0, "entity_name": 0, "relay_spec": 0, "reviewer_memo": 0, "other": 0}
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
        v_pct = round(100.0 * (counts["vendor_disclosure"] + counts["entity_name"]) / tot_p, 1)
        r_pct = round(100.0 * counts["relay_spec"] / tot_p, 1)
        m_pct = round(100.0 * counts["reviewer_memo"] / tot_p, 1)
        u_pct = round(100.0 * (counts["vendor_disclosure"] + counts["entity_name"] + counts["relay_spec"]) / tot_p, 1)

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


def _format_profile_summary(template: str, m: dict[str, Any], n_models: int) -> str:
    """Fill template tokens in PROFILES summary strings from verified metrics."""
    prim = m.get("underlying_probe_pct")
    prim_str = f"{prim:.1f}%" if prim is not None else "Full-Ctx"
    return template.format(
        n_models=n_models,
        dv_1d=_fmt_signed_k(float(m["base_delta_v"]), 1),
        dv_0d=_fmt_signed_k_int(float(m["base_delta_v"])),
        d2_1d=_fmt_signed_k(float(m["d2_delta_v"]), 1),
        d3_1d=_fmt_signed_k(float(m["d3_delta_v"]), 1),
        cold_1d=_fmt_signed_k(float(m["cold_triage_delta_v"]), 1),
        cold_0d=_fmt_signed_k_int(float(m["cold_triage_delta_v"])),
        trapsel=f"+{float(m['trap_sel_plain']):.1f}pp" if float(m["trap_sel_plain"]) >= 0 else f"{float(m['trap_sel_plain']):.1f}pp",
        active_recall=f"{float(m['active_recall']):.1f}%",
        prim_pct=prim_str,
    )


def _format_replay_headline(template: str, model_runs: dict[str, dict[str, Any]]) -> str:
    """Fill template tokens in REPLAY_EDITORIAL headlines from verified episode delta_v values."""
    tokens: dict[str, str] = {}
    for mk, mv in model_runs.items():
        safe = re.sub(r"[^a-z0-9]+", "_", mk.lower()).strip("_")
        dv = float(mv["delta_v"])
        tokens[f"dv_{safe}_1d"] = _fmt_signed_k(dv, 1)
        tokens[f"dv_{safe}_2d"] = _fmt_signed_k(dv, 2)
        tokens[f"dv_{safe}_0d"] = _fmt_signed_k_int(dv)
    try:
        return template.format(**tokens)
    except KeyError:
        return template


def _fmt_ssr_cell_k(val: float, decimals: int = 1, with_dollar: bool = True) -> str:
    sign = "+" if val >= 0 else "-"
    dollar = "$" if with_dollar else ""
    factor = 10**decimals
    rounded = math.floor(abs(val) * factor + 0.5) / factor
    if decimals == 0:
        return f"{sign}{dollar}{int(rounded)}k"
    return f"{sign}{dollar}{rounded:.{decimals}f}k"


def _render_ssr_leaderboard_rows(v07_models: list[dict[str, Any]]) -> str:
    """Render SSR <tr> rows for site/index.html #lb-tbody from verified v07_models."""
    rows: list[str] = []
    for idx, m in enumerate(v07_models, 1):
        label = f"{m['label']} (Decision Model)" if m.get("is_decision_model") else m["label"]
        dv = float(m["base_delta_v"])
        se = round(float(m["base_se"]))
        dv_cls = "val-pos" if dv >= 0 else "val-neg"
        ts = float(m["trap_sel_plain"])
        ts_str = f"+{ts:.1f}pp" if ts >= 0 else f"{ts:.1f}pp"
        ar_str = f"{float(m['active_recall']):.1f}%"
        d2 = float(m["d2_delta_v"])
        d3 = float(m["d3_delta_v"])
        cold = float(m["cold_triage_delta_v"])
        d2_cls = "val-pos" if d2 >= 0 else "val-neg"
        d3_cls = "val-pos" if d3 >= 0 else "val-neg"
        cold_cls = "val-pos" if cold >= 0 else "val-neg"
        prim = "Full-Ctx" if m.get("is_full_context") or m.get("underlying_probe_pct") is None else f"{float(m['underlying_probe_pct']):.1f}%"
        rows.append(
            f'                <tr><td class="left">{idx}</td><td class="left">{label}</td>'
            f'<td class="num {dv_cls}">{_fmt_ssr_cell_k(dv, 1, True)} ±{se}k</td>'
            f'<td class="num">{ts_str}</td><td class="num">{ar_str}</td>'
            f'<td class="num {d2_cls}">{_fmt_ssr_cell_k(d2, 0, False)}</td>'
            f'<td class="num {d3_cls}">{_fmt_ssr_cell_k(d3, 0, False)}</td>'
            f'<td class="num {cold_cls}">{_fmt_ssr_cell_k(cold, 0, False)}</td>'
            f'<td class="num">{prim}</td></tr>'
        )
    return "\n".join(rows)


def _render_plot_legend(v07_models: list[dict[str, Any]]) -> str:
    """Render capability plot legend items for site/index.html from verified v07_models."""
    items: list[str] = []
    for m in v07_models:
        dot_cls = "dot model-dot-diamond" if m.get("is_decision_model") else "dot"
        i18n_key = LEGEND_I18N_KEYS.get(m["key"], "")
        label = f"{m['label']} (Decision Model)" if m.get("is_decision_model") else (
            "Qwen-Max (non-reasoning)" if m["key"] == "qwen-max" else m["label"]
        )
        i18n_attr = f' data-i18n="{i18n_key}"' if i18n_key else ""
        items.append(
            f'              <span class="legend-item"><span class="{dot_cls}" style="background:{m["color"]}"></span> <span{i18n_attr}>{label}</span></span>'
        )
    return "\n".join(items)


def _render_replay_legend(v07_models: list[dict[str, Any]]) -> str:
    """Render multi-model replay chart legend items for site/replays.html from verified v07_models."""
    items: list[str] = []
    for m in v07_models:
        dot_cls = "dot model-dot-diamond" if m.get("is_decision_model") else "dot"
        short_label = m["label"].replace(" (high)", "").replace(" (non-R)", "")
        items.append(
            f'              <span class="legend-item" data-model-key="{m["key"]}" data-model-type="{"dm" if m.get("is_decision_model") else "llm"}"><span class="{dot_cls}" style="background:{m["color"]}"></span>{short_label}</span>'
        )
    return "\n".join(items)


def _sync_auto_block(text: str, name: str, replacement: str) -> tuple[str, bool]:
    """Replace content between <!-- AUTO:name --> and <!-- /AUTO:name --> markers."""
    pattern = re.compile(
        rf"(<!-- AUTO:{re.escape(name)} -->)(.*?)(<!-- /AUTO:{re.escape(name)} -->)",
        re.DOTALL,
    )
    m = pattern.search(text)
    if not m:
        raise ValueError(f"Missing <!-- AUTO:{name} --> marker")
    current = m.group(2)
    # Preserve newline style for multi-line blocks vs inline blocks
    if "\n" in replacement or "\n" in current:
        expected = "\n" + replacement + "\n" + (" " * _leading_indent_before(text, m.start(3)))
    else:
        expected = replacement
    if current == expected:
        return text, False
    updated = text[: m.start(2)] + expected + text[m.end(2) :]
    return updated, True


def _leading_indent_before(text: str, pos: int) -> int:
    line_start = text.rfind("\n", 0, pos) + 1
    prefix = text[line_start:pos]
    return len(prefix) if prefix.strip() == "" else 0


def _expected_auto_blocks(
    v07_models: list[dict[str, Any]],
    replays_out: list[dict[str, Any]],
) -> dict[Path, dict[str, str]]:
    """Compute exact expected content for all AUTO template blocks across HTML and docs."""
    n_models = len(v07_models)
    n_llms = sum(1 for m in v07_models if not m.get("is_decision_model"))
    n_dms = sum(1 for m in v07_models if m.get("is_decision_model"))
    n_pairs = n_models * (n_models - 1) // 2

    g51 = next((r for r in replays_out if r["item_id"] == "CORE_V07_051_D3_BASE"), None)
    g51_glm = float(g51["models"]["glm-5.4"]["delta_v"]) if g51 else 121.75
    g51_q4m = float(g51["models"]["qwen4-max"]["delta_v"]) if g51 else -517.32

    return {
        Path("site/index.html"): {
            "ssr_leaderboard_rows": _render_ssr_leaderboard_rows(v07_models),
            "plot_legend": _render_plot_legend(v07_models),
        },
        Path("site/replays.html"): {
            "replay_legend": _render_replay_legend(v07_models),
        },
        Path("docs/protocol.md"): {
            "protocol_model_summary": f"All {n_models} models ({n_llms} tool-calling LLMs + {n_dms} System-1 decision models; {n_pairs} total pairs)",
        },
        Path("README.md"): {
            "readme_model_count": f"{n_models} Verified Models",
            "readme_game51_scores": f"`{_fmt_signed_k(g51_glm, 1)}` on Game #51 vs `Qwen4-Max {_fmt_signed_k(g51_q4m, 1)}`",
        },
    }


def _load_all_submission_items() -> dict[str, dict[str, Any]]:
    """Load verified per-item records for all 11 models from results/submissions/*.submission.json."""
    out: dict[str, dict[str, Any]] = {}
    for mkey, spath in LLM_SUBMISSION_PATHS.items():
        p = Path(spath)
        if p.exists():
            data = json.loads(p.read_text(encoding="utf-8"))
            out[mkey] = {r["item_id"]: r for r in data.get("items", [])}
    for dm in DECISION_MODEL_RUNS:
        p = Path(dm["submission_path"])
        if p.exists():
            data = json.loads(p.read_text(encoding="utf-8"))
            out[dm["key"]] = {r["item_id"]: r for r in data.get("items", [])}
    return out


def verify_site_artifacts() -> int:
    """Verify zero drift across leaderboard JSON, site JSON bundles, SSR HTML, and docs."""
    errors: list[str] = []

    lb_path = Path("results/leaderboard_v0.7.json")
    bd_path = Path("site/data/benchmark_data.json")
    rd_path = Path("site/data/replays_data.json")
    pc_path = Path("site/data/play_challenge.json")

    for p in (lb_path, bd_path, rd_path, pc_path):
        if not p.exists():
            errors.append(f"Missing required artifact: {p}")
    if errors:
        for e in errors:
            print(f"[DRIFT] {e}", file=sys.stderr)
        return 1

    lb = json.loads(lb_path.read_text(encoding="utf-8"))
    bd = json.loads(bd_path.read_text(encoding="utf-8"))
    rd = json.loads(rd_path.read_text(encoding="utf-8"))
    pc = json.loads(pc_path.read_text(encoding="utf-8"))

    # 1. Leaderboard parity & mitigate_active / early_exits consistency
    if lb != bd:
        errors.append("results/leaderboard_v0.7.json differs from site/data/benchmark_data.json")

    v07_models = bd.get("v07_models", [])
    expected_keys = set(COMPLETE_MODELS) | {dm["key"] for dm in DECISION_MODEL_RUNS}
    actual_keys = {m["key"] for m in v07_models}
    if actual_keys != expected_keys:
        errors.append(f"Model set mismatch in benchmark_data.json: missing={expected_keys - actual_keys}, extra={actual_keys - expected_keys}")

    # Verify descending base_delta_v sort order
    dvs = [float(m["base_delta_v"]) for m in v07_models]
    if dvs != sorted(dvs, reverse=True):
        errors.append("v07_models is not sorted in descending base_delta_v order")

    sub_items = _load_all_submission_items()
    for m in v07_models:
        mk = m["key"]
        sp_all = (m.get("splits") or {}).get("all") or {}
        if m.get("mitigate_active") != sp_all.get("mitigate_active"):
            errors.append(f"{mk}: mitigate_active mismatch top={m.get('mitigate_active')} vs splits.all={sp_all.get('mitigate_active')}")
        if m.get("early_exits") != sp_all.get("early_exits"):
            errors.append(f"{mk}: early_exits mismatch top={m.get('early_exits')} vs splits.all={sp_all.get('early_exits')}")
        if mk in sub_items:
            s_items = list(sub_items[mk].values())
            s_all = _compute_split_metrics(s_items, is_full_context=bool(m.get("is_full_context")))
            if abs(float(m["base_delta_v"]) - float(s_all["delta_v"])) > 0.05:
                errors.append(f"{mk}: base_delta_v={m['base_delta_v']} drifts from submission={s_all['delta_v']}")
            if m.get("mitigate_active") != s_all["mitigate_active"]:
                errors.append(f"{mk}: mitigate_active={m.get('mitigate_active')} drifts from submission={s_all['mitigate_active']}")
            if m.get("early_exits") != s_all["early_exits"]:
                errors.append(f"{mk}: early_exits={m.get('early_exits')} drifts from submission={s_all['early_exits']}")

    # 2. Replays verification
    rd_size = rd_path.stat().st_size
    if rd_size >= MAX_REPLAYS_JSON_BYTES:
        errors.append(f"site/data/replays_data.json size {rd_size:,} bytes exceeds 3 MB guardrail ({MAX_REPLAYS_JSON_BYTES:,})")

    replays_out = rd.get("replays", [])
    if len(replays_out) != len(REPLAY_EDITORIAL):
        errors.append(f"replays_data.json has {len(replays_out)} cases, expected {len(REPLAY_EDITORIAL)}")

    for rep in replays_out:
        iid = rep["item_id"]
        rmodels = set(rep.get("models", {}).keys())
        if rmodels != expected_keys:
            errors.append(f"replays_data.json {iid}: missing models {expected_keys - rmodels}")
        rctx = rep.get("round_context") or {}
        if not rctx:
            errors.append(f"replays_data.json {iid}: missing shared round_context")
        else:
            for pstr, ctx in rctx.items():
                if "bulletins" not in ctx or "probed_docs" not in ctx or "contracts" not in ctx:
                    errors.append(f"replays_data.json {iid} round {pstr}: incomplete round_context")
        # Verify episode delta_v matches submissions
        for mk, mv in rep.get("models", {}).items():
            if mk in sub_items and iid in sub_items[mk]:
                sub_dv = float(sub_items[mk][iid]["delta_v"])
                if abs(float(mv["delta_v"]) - sub_dv) > 0.02:
                    errors.append(f"replays_data.json {iid} {mk}: delta_v={mv['delta_v']} != submission={sub_dv}")
        # Verify Game #51 headline matches verified scores
        if iid == "CORE_V07_051_D3_BASE":
            glm_str = _fmt_signed_k(float(rep["models"]["glm-5.4"]["delta_v"]), 2)
            q4m_str = _fmt_signed_k(float(rep["models"]["qwen4-max"]["delta_v"]), 2)
            if glm_str not in rep.get("headline", "") or q4m_str not in rep.get("headline", ""):
                errors.append(f"replays_data.json Game #51 headline missing verified scores {glm_str} / {q4m_str}")

    # 3. Play challenge verification
    pc_keys = {m["key"] for m in pc.get("model_benchmarks", [])}
    if pc_keys != expected_keys:
        errors.append(f"play_challenge.json missing models: {expected_keys - pc_keys}")
    for cand in pc.get("candidates", []):
        if not isinstance(cand.get("delta_v_by_decision"), dict):
            errors.append(f"play_challenge.json candidate {cand.get('contract_id')} missing delta_v_by_decision")
    for bm in pc.get("model_benchmarks", []):
        if "round_delta_v" not in bm or "offer_delta_v" not in bm:
            errors.append(f"play_challenge.json model {bm.get('key')} missing round_delta_v / offer_delta_v")

    # 4. Synced AUTO template blocks in HTML & docs
    expected_blocks = _expected_auto_blocks(v07_models, replays_out)
    for file_path, blocks in expected_blocks.items():
        if not file_path.exists():
            errors.append(f"Missing target file for AUTO sync: {file_path}")
            continue
        txt = file_path.read_text(encoding="utf-8")
        for bname, expected_val in blocks.items():
            try:
                _, changed = _sync_auto_block(txt, bname, expected_val)
                if changed:
                    errors.append(f"{file_path}: AUTO block '{bname}' drifted from generator output")
            except ValueError as exc:
                errors.append(f"{file_path}: {exc}")

    if errors:
        print(f"Site drift check FAILED with {len(errors)} issue(s):", file=sys.stderr)
        for e in errors:
            print(f"  - {e}", file=sys.stderr)
        return 1

    print(
        f"[OK] Zero drift verified across {len(v07_models)} models, "
        f"replays_data.json ({rd_size:,} bytes < 3 MB), play_challenge.json, "
        f"site/index.html, site/replays.html, docs/protocol.md, and README.md."
    )
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Build or verify SPOF-Bench v0.7.0 site data, SSR blocks, and docs.")
    parser.add_argument("--check", action="store_true", help="Verify zero drift without modifying files (CI gate).")
    args = parser.parse_args()

    if args.check:
        sys.exit(verify_site_artifacts())

    out_dir = Path("site/data")
    out_dir.mkdir(parents=True, exist_ok=True)

    pack_aud = json.loads(Path("artifacts/v07_pack_audit.json").read_text(encoding="utf-8"))
    pack = BenchmarkPack.load("artifacts/forkbench_core_v0.7.json", verify=True)
    pack_by_id = {it.item_id: it for it in pack.items}

    aud_path = Path("artifacts/audit_v07_5model_core_base64.json")
    has_full_raw_artifacts = aud_path.exists() and all(
        Path(p).exists()
        for p in (
            "artifacts/eval_v07_gemini_4_neon_core_base64.json",
            "artifacts/eval_v07_qwen4_max_core_base64.json",
            "artifacts/eval_v07_deepseek_v41_flash_isoquant_core_base64.json",
            "artifacts/eval_v07_glm_5.4_core_base64.json",
            "artifacts/eval_v07_qwen4_35b_a3b_core_base64.json",
            "artifacts/eval_v07_qwen_max_core_base64.json",
        )
    )

    existing_replays_by_id: dict[str, dict[str, Any]] = {}
    if (out_dir / "replays_data.json").exists():
        prev_rd = json.loads((out_dir / "replays_data.json").read_text(encoding="utf-8"))
        existing_replays_by_id = {r["item_id"]: r for r in prev_rd.get("replays", [])}

    raw_models: dict[str, dict[str, Any]] = {}
    if has_full_raw_artifacts:
        aud = json.loads(aud_path.read_text(encoding="utf-8"))
        raw_models = {
            "gemini-4-neon": {r["item_id"]: r for r in json.loads(Path("artifacts/eval_v07_gemini_4_neon_core_base64.json").read_text())["items"]},
            "qwen4-max": {r["item_id"]: r for r in json.loads(Path("artifacts/eval_v07_qwen4_max_core_base64.json").read_text())["items"]},
            "deepseek-v4.1-flash-isoquant": {r["item_id"]: r for r in json.loads(Path("artifacts/eval_v07_deepseek_v41_flash_isoquant_core_base64.json").read_text())["items"]},
            "glm-5.4": {r["item_id"]: r for r in json.loads(Path("artifacts/eval_v07_glm_5.4_core_base64.json").read_text())["items"]},
            "qwen4-35b-a3b": {r["item_id"]: r for r in json.loads(Path("artifacts/eval_v07_qwen4_35b_a3b_core_base64.json").read_text())["items"]},
            "qwen-max": {r["item_id"]: r for r in json.loads(Path("artifacts/eval_v07_qwen_max_core_base64.json").read_text())["items"]},
        }
        v07_models: list[dict[str, Any]] = []
        for k, m in sorted(aud["models"].items(), key=lambda kv: kv[1]["profile"]["axis1_base_delta_v"], reverse=True):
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
                "cold": _compute_split_metrics([r for r in m_items if r.get("cold_triage")]),
            }
            entry: dict[str, Any] = {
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
                "fake_dual_plain": round(pr["axis1a_fake_dual_plain_accept_rate"] * 100, 1),
                "fake_dual_awr": round(pr["axis1a_fake_dual_awr_rate"] * 100, 1),
                "true_dual_accept": round(pr["axis1a_true_dual_accept_rate"] * 100, 1),
                "safe_single": round(pr["axis1b_safe_single_capture_rate"] * 100, 1),
                "active_recall": round((pr["axis1c_active_exposure_recall"] or 0.0) * 100, 1),
                "early_exits": splits["all"]["early_exits"],
                "early_exits_degraded": ao["early_exit_on_degraded"],
                "early_exit_precision": round((ao["early_exit_precision"] or 0.0) * 100, 1) if ao["early_exit_precision"] is not None else None,
                "mitigate_active": splits["all"]["mitigate_active"],
                "mitigate_active_degraded": ao["mitigate_active_on_degraded"],
                "mitigate_precision": round((ao["mitigate_active_precision"] or 0.0) * 100, 1) if ao["mitigate_active_precision"] is not None else None,
                "probes_used": pr["total_probes_used"],
                "vendor_probe_pct": round(pa["vendor_share"] * 100, 1),
                "relay_probe_pct": round(pa["relay_share"] * 100, 1),
                "memo_probe_pct": round(pa["memo_share"] * 100, 1),
                "underlying_probe_pct": round((pa["vendor_share"] + pa["relay_share"]) * 100, 1),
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
            v07_models.append(entry)

        lad = pack_aud["core_base64_sanity_ladder"]
        tbl = pack_aud["core_base64_offline_text_baselines"]
        dn_v = float(lad["do_nothing"]["base_delta_v_mean"])
        bal_v = float(lad["balanced_ref"]["base_delta_v_mean"])

        for dm in DECISION_MODEL_RUNS:
            dm_path = Path(dm["path"]) if Path(dm["path"]).exists() else Path(dm["submission_path"])
            if not dm_path.exists():
                continue
            dm_raw = json.loads(dm_path.read_text(encoding="utf-8"))
            pr = dm_raw["profile"]
            m_items = dm_raw["items"]
            raw_models[dm["key"]] = {r["item_id"]: r for r in m_items}
            splits = {
                "all": _compute_split_metrics(m_items, is_full_context=True),
                "d2": _compute_split_metrics([r for r in m_items if r.get("tier") == "D2"], is_full_context=True),
                "d3": _compute_split_metrics([r for r in m_items if r.get("tier") == "D3"], is_full_context=True),
                "cold": _compute_split_metrics([r for r in m_items if r.get("cold_triage")], is_full_context=True),
            }
            exits_tot = splits["all"]["early_exits"]
            mit_tot = splits["all"]["mitigate_active"]
            prec_counts = pr.get("axis1c_active_exposure_precision_counts") or [0, 0]
            deg_handled = int(prec_counts[0])
            act_prec_pct = round((pr.get("axis1c_active_exposure_precision") or 0.0) * 100, 1)
            pct_bal = round(100.0 * (float(pr["axis1_base_delta_v"]) - dn_v) / (bal_v - dn_v), 1)
            in_tok = int(pr.get("axis6_prompt_tokens", 0))
            tot_tok = int(pr.get("axis6_total_tokens", in_tok))
            v07_models.append(
                {
                    "key": dm["key"],
                    "label": dm["label"],
                    "family": dm["family"],
                    "edition": "decision_model",
                    "edition_badge": "Decision Model",
                    "edition_badge_zh": "决策型模型",
                    "is_decision_model": True,
                    "is_full_context": True,
                    "is_reasoning": False,
                    "profile_tag": dm["tag"],
                    "profile_tag_zh": dm["tag_zh"],
                    "color": dm["color"],
                    "summary": dm["summary"],
                    "summary_zh": dm["summary_zh"],
                    "n_items": int(pr["n_items"]),
                    "base_delta_v": float(pr["axis1_base_delta_v"]),
                    "base_se": float(pr["axis1_base_se"]),
                    "d2_delta_v": float(pr["axis1_d2_delta_v"]),
                    "d3_delta_v": float(pr["axis1_d3_delta_v"]),
                    "cold_triage_delta_v": float(pr["axis1_cold_triage_delta_v"]),
                    "pct_bal_ref": pct_bal,
                    "trap_sel_plain": round(float(pr["axis1a_trap_selectivity"]) * 100, 1),
                    "fake_dual_plain": round(float(pr["axis1a_fake_dual_plain_accept_rate"]) * 100, 1),
                    "fake_dual_awr": round(float(pr["axis1a_fake_dual_awr_rate"]) * 100, 1),
                    "true_dual_accept": round(float(pr["axis1a_true_dual_accept_rate"]) * 100, 1),
                    "safe_single": round(float(pr["axis1b_safe_single_capture_rate"]) * 100, 1),
                    "active_recall": round(float(pr["axis1c_active_exposure_recall"] or 0.0) * 100, 1),
                    "active_precision": act_prec_pct,
                    "active_deg_handled": deg_handled,
                    "early_exits": exits_tot,
                    "early_exits_degraded": None,
                    "early_exit_precision": None,
                    "mitigate_active": mit_tot,
                    "mitigate_active_degraded": deg_handled if exits_tot == 0 else None,
                    "mitigate_precision": act_prec_pct if exits_tot == 0 else None,
                    "probes_used": int(pr.get("total_probes_used", 0)),
                    "vendor_probe_pct": 0.0,
                    "relay_probe_pct": 0.0,
                    "memo_probe_pct": 0.0,
                    "underlying_probe_pct": None,
                    "d3_reprobe_pct": None,
                    "d3_nb_revision_pct": None,
                    "total_tokens_m": round(tot_tok / 1e6, 2),
                    "cache_hit_pct": 0.0,
                    "est_usd": round(in_tok * float(dm.get("price_in_per_m", 0.042)) / 1e6, 2),
                    "rejected_calls": int(pr.get("total_rejected_tool_calls", 0)),
                    "default_periods": int(pr.get("total_default_action_periods", 0)),
                    "replay_diff": 0.0,
                    "splits": splits,
                }
            )

        v07_models.sort(key=lambda m: float(m["base_delta_v"]), reverse=True)
        for m in v07_models:
            if not m.get("is_decision_model") and m["key"] in PROFILES:
                m["summary"] = _format_profile_summary(PROFILES[m["key"]]["summary"], m, len(v07_models))
                m["summary_zh"] = _format_profile_summary(PROFILES[m["key"]]["summary_zh"], m, len(v07_models))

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
                "pct_bal_ref": round(100.0 * (lad["full_ref"]["base_delta_v_mean"] - dn_v) / (bal_v - dn_v), 1),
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
                "pct_bal_ref": round(100.0 * (tbl["fairref_decoupled"]["base_delta_v_mean"] - dn_v) / (bal_v - dn_v), 1),
                "trap_sel_plain": round(tbl["fairref_decoupled"]["trap_selectivity_plain"] * 100, 1),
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
                "pct_bal_ref": round(100.0 * (lad["single_doc_proxy"]["base_delta_v_mean"] - dn_v) / (bal_v - dn_v), 1),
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
                "pct_bal_ref": round(100.0 * (tbl["small_llm_singledoc"]["base_delta_v_mean"] - dn_v) / (bal_v - dn_v), 1),
                "trap_sel_plain": round(tbl["small_llm_singledoc"]["trap_selectivity_plain"] * 100, 1),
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
                "pct_bal_ref": round(100.0 * (lad["surface_scorecard"]["base_delta_v_mean"] - dn_v) / (bal_v - dn_v), 1),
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
                "pct_bal_ref": round(100.0 * (lad["overcautious_all_red"]["base_delta_v_mean"] - dn_v) / (bal_v - dn_v), 1),
                "early_exits": 0,
                "mitigate_active": 0,
            },
        ]

        label_map = {m["key"]: m["label"] for m in v07_models}
        dm_key_set = {m["key"] for m in v07_models if m.get("is_decision_model")}
        paper_aud_path = Path("artifacts/audit_v07_paper_complete.json")
        pairwise_rows = []
        if paper_aud_path.exists():
            paper_aud = json.loads(paper_aud_path.read_text(encoding="utf-8"))
            paper_to_site = {
                "gemini-4-neon": "gemini-4-neon",
                "qwen4-max": "qwen4-max",
                "clef-2": "clef-2-dm",
                "deepseek-v4.1-flash": "deepseek-v4.1-flash-isoquant",
                "glm-5.4": "glm-5.4",
                "qwen4-35b-a3b": "qwen4-35b-a3b",
                "clef-flash": "clef-flash-dm",
                "qwen-max": "qwen-max",
                "jev-1.14.0": "jev-1.14.0-dm",
                "jev-1.13.0": "jev-1.13.0-dm",
                "ms-decision-1.1": "ms-decision-1.1-dm",
            }
            for pk, pv in paper_aud.get("pairwise_10", {}).items():
                raw_a, raw_b = pk.split("__vs__")
                sa = paper_to_site.get(raw_a, raw_a)
                sb = paper_to_site.get(raw_b, raw_b)
                if sa not in label_map or sb not in label_map:
                    continue
                a_dm = sa in dm_key_set
                b_dm = sb in dm_key_set
                pkind = "dm" if (a_dm and b_dm) else ("llm" if (not a_dm and not b_dm) else "cross")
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

        cold_pack_items = [it for it in pack.items if it.group == "base" and it.cold_triage]
        cold_ref_map = {
            "full_ref": round(sum(float(it.reference_delta_v) for it in cold_pack_items) / len(cold_pack_items), 2),
            "fair_ref": round(sum(float(it.fair_reference_delta_v) for it in cold_pack_items) / len(cold_pack_items), 2),
            "do_nothing": round(sum(float(it.do_nothing_delta_v) for it in cold_pack_items) / len(cold_pack_items), 2),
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
            "offline_baselines": offline_baselines,
            "pairwise_choice_a": pairwise_rows,
        }
    else:
        # Submission-backed build mode (works in clean git clones and CI without untracked raw eval dumps)
        raw_models = _load_all_submission_items()
        benchmark_data = json.loads(Path("results/leaderboard_v0.7.json").read_text(encoding="utf-8"))
        v07_models = benchmark_data["v07_models"]
        for m in v07_models:
            mk = m["key"]
            if mk in raw_models:
                m_items = list(raw_models[mk].values())
                is_fc = bool(m.get("is_full_context"))
                prev_splits = m.get("splits") or {}
                for sk, subset in (
                    ("all", m_items),
                    ("d2", [r for r in m_items if r.get("tier") == "D2"]),
                    ("d3", [r for r in m_items if r.get("tier") == "D3"]),
                    ("cold", [r for r in m_items if r.get("cold_triage")]),
                ):
                    computed = _compute_split_metrics(subset, is_full_context=is_fc)
                    if not is_fc and sk in prev_splits:
                        for pk in ("underlying_probe_pct", "vendor_probe_pct", "relay_probe_pct", "memo_probe_pct"):
                            if prev_splits[sk].get(pk) is not None:
                                computed[pk] = prev_splits[sk][pk]
                    prev_splits[sk] = computed
                m["splits"] = prev_splits
                m["early_exits"] = prev_splits["all"]["early_exits"]
                m["mitigate_active"] = prev_splits["all"]["mitigate_active"]
            if not m.get("is_decision_model") and mk in PROFILES:
                m["summary"] = _format_profile_summary(PROFILES[mk]["summary"], m, len(v07_models))
                m["summary_zh"] = _format_profile_summary(PROFILES[mk]["summary_zh"], m, len(v07_models))
        v07_models.sort(key=lambda m: float(m["base_delta_v"]), reverse=True)
        label_map = {m["key"]: m["label"] for m in v07_models}

    serialized_bd = json.dumps(benchmark_data, indent=2, ensure_ascii=False)
    (out_dir / "benchmark_data.json").write_text(serialized_bd, encoding="utf-8")
    Path("results/leaderboard_v0.7.json").write_text(serialized_bd, encoding="utf-8")

    # Build replays_data.json with ALL 11 verified models (6 LLMs + 5 Decision Models) + shared round_context
    all_model_keys = [m["key"] for m in v07_models]
    model_meta_by_key = {m["key"]: m for m in v07_models}

    replays_out: list[dict[str, Any]] = []
    for iid, meta in REPLAY_EDITORIAL.items():
        it = pack_by_id[iid]
        cfg = WorldConfig.from_tier(DifficultyTier(it.tier))
        h, _ = AgentHarness.from_snapshot(
            it.snapshot,
            config=cfg,
            skin=Skin(it.skin),
            perturbation=PerturbationType(it.perturbation),
            perturbation_target=it.perturbation_target,
            window_horizon_k=it.horizon_k,
            prose_style=ProseStyle(it.prose_style),
        )
        st0 = h.env.state
        stressed = [
            {"id": u, "name": n.name, "state": "ALERT" if n.hmm_state >= 2 else "WATCH", "hmm": n.hmm_state}
            for u, n in st0.nodes.items()
            if n.hmm_state >= 1
        ]
        prev_case = existing_replays_by_id.get(iid, {})
        prev_models = prev_case.get("models", {})
        probed_targets_by_period: dict[int, set[str]] = {}
        case_records: dict[str, dict[str, Any]] = {}
        model_runs: dict[str, Any] = {}

        for mkey in all_model_keys:
            if mkey not in raw_models or iid not in raw_models[mkey]:
                continue
            r = raw_models[mkey][iid]
            case_records[mkey] = r
            is_dm = mkey in DM_META_BY_KEY
            ann_map = meta.get("annotations", {}).get(mkey, {})
            if is_dm:
                periods = _extract_dm_replay_periods(it, r)
            elif r.get("transcripts"):
                periods = _extract_replay_periods(r)
            elif mkey in prev_models:
                # Preserve LLM probes, CoT, and notebook from existing replay bundle when raw transcripts aren't local
                periods = json.loads(json.dumps(prev_models[mkey].get("periods", [])))
            else:
                periods = _extract_dm_replay_periods(it, r)

            curve = _compute_equity_curve(it, r, runoff_n=1500)
            curve_by_p = {pt["period"]: pt for pt in curve}
            for per in periods:
                pnum = int(per["period"])
                for pr_item in per.get("probes") or []:
                    tgt = pr_item.get("target")
                    if tgt:
                        probed_targets_by_period.setdefault(pnum, set()).add(str(tgt))
                if pnum in ann_map:
                    per["annotation"] = ann_map[pnum]
                if pnum in curve_by_p:
                    pt = curve_by_p[pnum]
                    per["open_dv"] = pt["open_dv"]
                    per["close_dv"] = pt["close_dv"]
                    per["period_delta"] = pt["period_delta"]
                    per["cash"] = pt["cash"]
                    per["active_count"] = pt["active_count"]
                    per["reputation"] = pt["reputation"]

            mmeta = model_meta_by_key[mkey]
            model_runs[mkey] = {
                "key": mkey,
                "label": label_map[mkey],
                "color": mmeta["color"],
                "edition": "decision_model" if is_dm else "llm",
                "is_decision_model": is_dm,
                "is_full_context": bool(mmeta.get("is_full_context")),
                "profile_tag": mmeta["profile_tag"],
                "profile_tag_zh": mmeta["profile_tag_zh"],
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

        round_context = _extract_round_context(it, probed_targets_by_period, case_records)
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
                "headline": _format_replay_headline(meta["headline"], model_runs),
                "headline_zh": _format_replay_headline(meta["headline_zh"], model_runs),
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
                "round_context": round_context,
                "models": model_runs,
            }
        )

    replays_text = json.dumps({"version": "v0.7.0", "replays": replays_out}, separators=(",", ":"), ensure_ascii=False)
    if len(replays_text.encode("utf-8")) < MAX_REPLAYS_JSON_BYTES - 400_000:
        replays_text = json.dumps({"version": "v0.7.0", "replays": replays_out}, indent=2, ensure_ascii=False)
    (out_dir / "replays_data.json").write_text(replays_text, encoding="utf-8")

    play_data = build_play_challenge(pack_by_id, raw_models, label_map)
    (out_dir / "play_challenge.json").write_text(
        json.dumps(play_data, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Sync AUTO template blocks in site/index.html, site/replays.html, docs/protocol.md, and README.md
    for file_path, blocks in _expected_auto_blocks(v07_models, replays_out).items():
        if not file_path.exists():
            continue
        txt = file_path.read_text(encoding="utf-8")
        any_changed = False
        for bname, expected_val in blocks.items():
            try:
                txt, changed = _sync_auto_block(txt, bname, expected_val)
                any_changed = any_changed or changed
            except ValueError:
                pass
        if any_changed:
            file_path.write_text(txt, encoding="utf-8")
            print(f"Synced AUTO blocks in {file_path}")

    print(f"Wrote {out_dir / 'benchmark_data.json'} ({(out_dir / 'benchmark_data.json').stat().st_size:,} bytes)")
    print(f"Wrote {out_dir / 'replays_data.json'} ({(out_dir / 'replays_data.json').stat().st_size:,} bytes)")
    print(f"Wrote {out_dir / 'play_challenge.json'} ({(out_dir / 'play_challenge.json').stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
