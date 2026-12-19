#!/usr/bin/env python3
"""Generate per-model static pages, compact JSON exports, branded SVG charts, and sitemap.xml.

All outputs are derived deterministically from committed leaderboard JSON, compact
submissions (for paired head-to-head win counts), and optional external citations
(`site/data/citations.json`). Generated HTML strictly complies with `site/_headers`
CSP (`script-src 'self'`, zero inline executable JavaScript) and supports full EN/ZH
switching via `site/assets/i18n.js` + `site/assets/model-page.js`.
"""

from __future__ import annotations

import argparse
import html
import json
import re
from pathlib import Path
from typing import Any
from urllib.parse import quote

SITE_DOMAIN = "https://spof-bench.uairi.org"
ZENODO_CONCEPT_DOI = "10.5281/zenodo.25221039"
ZENODO_CONCEPT_URL = f"https://doi.org/{ZENODO_CONCEPT_DOI}"
RMB_PER_USD = 7.25

_HEX_COLOR_RE = re.compile(r"^#(?:[0-9a-fA-F]{3}|[0-9a-fA-F]{6})$")

# Curated semantic comparison relations (target_key -> list of (peer_key, relation_en, relation_zh))
# Supplemented automatically with #1 overall, #1 same-protocol, and immediate rank neighbors.
CURATED_PEERS: dict[str, list[tuple[str, str, str]]] = {
    "gemini-4-neon": [
        ("claude-opus-5.5", "#2 Overall · Frontier LLM", "总榜第二 · 前沿大模型"),
        ("qwen4-max", "#3 Overall · Frontier LLM", "总榜第三 · 前沿大模型"),
        ("pplx-decider-v1.2-dm", "#1 Decision Model", "决策模型第一"),
        ("gemini-decision-2-dm", "Gemini System-1 Sibling", "同系决策型模型"),
        ("gpt-6.3-astra", "Frontier LLM Peer", "前沿大模型对照"),
    ],
    "claude-opus-5.5": [
        ("gemini-4-neon", "#1 Overall · Frontier LLM", "总榜第一 · 前沿大模型"),
        ("qwen4-max", "#3 Overall · Frontier LLM", "总榜第三 · 前沿大模型"),
        ("pplx-decider-v1.2-dm", "#1 Decision Model", "决策模型第一"),
        ("gpt-6.3-astra", "Frontier LLM Peer", "前沿大模型对照"),
    ],
    "qwen4-max": [
        ("qwen4-35b-a3b", "Qwen4 MoE Sibling", "同代开源 MoE"),
        ("qwen-max", "Prior Non-Reasoning", "前代非推理模型"),
        ("gemini-4-neon", "#1 Overall", "总榜第一"),
        ("claude-opus-5.5", "#2 Overall", "总榜第二"),
        (
            "pplx-decider-v1.2-dm",
            "#1 Decision Model (Adjacent)",
            "决策模型第一（紧邻）",
        ),
    ],
    "pplx-decider-v1.2-dm": [
        ("gemini-4-neon", "#1 Overall · Frontier LLM", "总榜第一 · 前沿大模型"),
        ("qwen4-max", "Closest LLM Peer", "最接近工具调用大模型"),
        ("clef-2-dm", "#2 Decision Model", "决策模型第二"),
        (
            "drex-max-v2-dm",
            "#3 Decision Model · #2 Selectivity",
            "决策模型第三 · 备份选择性第二",
        ),
        ("gemini-decision-2-dm", "#3 Backup Selectivity", "备份选择性第三"),
    ],
    "deepseek-v4.1-flash-isoquant": [
        (
            "deepseek-v4.1-flash-1214",
            "DeepSeek V4.1 Sibling (1214)",
            "同代 1214 版本对照",
        ),
        ("clef-2-dm", "Adjacent Decision Model", "紧邻决策模型"),
        ("meta-muse-ember-1.1", "Adjacent LLM Peer", "紧邻大模型"),
        ("qwen4-max", "#3 Overall · Frontier LLM", "总榜第三 · 前沿大模型"),
        ("gemini-4-neon", "#1 Overall", "总榜第一"),
    ],
    "deepseek-v4.1-flash-1214": [
        (
            "deepseek-v4.1-flash-isoquant",
            "Prior Snapshot (1017 isoquant)",
            "同代前版 (1017)",
        ),
        ("meta-muse-ember-1.1", "Adjacent LLM Peer", "紧邻大模型"),
        ("gpt-6.3-astra", "Adjacent LLM Peer", "紧邻大模型"),
        ("qwen4-max", "#3 Overall · Frontier LLM", "总榜第三 · 前沿大模型"),
        ("gemini-4-neon", "#1 Overall", "总榜第一"),
    ],
    "clef-2-dm": [
        ("clef-flash-dm", "Predecessor (Clef Family)", "同系上代模型"),
        ("qwen4-35b-a3b", "Open-Weights MoE Peer", "开源 MoE 对照"),
        ("pplx-decider-v1.2-dm", "#1 Decision Model", "决策模型第一"),
        ("gemini-4-neon", "#1 Overall", "总榜第一"),
        ("deepseek-v4.1-flash-isoquant", "Adjacent LLM Peer", "紧邻大模型"),
    ],
    "clef-flash-dm": [
        ("clef-2-dm", "Successor (Clef Family)", "同系下一代升级"),
        ("qwen4-35b-a3b", "Open-Weights MoE Peer", "开源 MoE 对照"),
        ("pplx-decider-v1.2-dm", "#1 Decision Model", "决策模型第一"),
        ("gemini-4-neon", "#1 Overall", "总榜第一"),
    ],
    "qwen4-35b-a3b": [
        ("qwen4-max", "Qwen4 Flagship Sibling", "同代旗舰大模型"),
        ("qwen-max", "Prior Non-Reasoning", "前代非推理模型"),
        ("clef-2-dm", "Cloudflare Clef 2 Peer", "Clef 2 决策模型对照"),
        ("clef-flash-dm", "Clef Flash Peer", "Clef Flash 对照"),
        ("gemini-4-neon", "#1 Overall", "总榜第一"),
    ],
    "qwen-max": [
        ("qwen4-max", "Reasoning Successor", "同系推理旗舰"),
        ("qwen4-35b-a3b", "Qwen4 MoE Successor", "同系开源 MoE"),
        ("gemini-4-neon", "#1 Overall", "总榜第一"),
    ],
    "gemini-decision-2-dm": [
        ("gemini-decision-1-dm", "Predecessor (Gen 1)", "同系一代模型"),
        ("gemini-4-neon", "Gemini Flagship LLM", "同系旗舰大模型"),
        ("pplx-decider-v1.2-dm", "#1 Decision Model", "决策模型第一"),
        ("drex-max-finance-dm", "High-Selectivity Peer", "高选择性对照"),
        ("liquid-d1.3-ultra-dm", "Adjacent Decision Model", "紧邻决策模型"),
    ],
    "gemini-decision-1-dm": [
        ("gemini-decision-2-dm", "Successor (Gen 2)", "同系二代升级"),
        ("gemini-4-neon", "Gemini Flagship LLM", "同系旗舰大模型"),
        ("pplx-decider-v1.2-dm", "#1 Decision Model", "决策模型第一"),
    ],
    "gpt-6.3-astra": [
        ("gemini-4-neon", "#1 Overall · Frontier LLM", "总榜第一 · 前沿大模型"),
        ("claude-opus-5.5", "#2 Overall · Frontier LLM", "总榜第二 · 前沿大模型"),
        ("gpt-6-luna-decisions-dm", "OpenAI System-1 Sibling", "同系决策型模型"),
        ("meta-muse-ember-1.1", "Adjacent LLM Peer", "紧邻大模型"),
    ],
    "gpt-6-luna-decisions-dm": [
        ("gpt-6.3-astra", "OpenAI Flagship LLM", "同系旗舰大模型"),
        ("ms-decision-1.1-dm", "Adjacent Decision Model", "紧邻决策模型"),
        ("pplx-decider-v1.2-dm", "#1 Decision Model", "决策模型第一"),
    ],
    "jev-1.14.0-dm": [
        ("jev-1.13.0-dm", "Prior Minor Version", "上一小版本"),
        ("gemini-decision-1-dm", "Adjacent Decision Model", "紧邻决策模型"),
        ("pplx-decider-v1.2-dm", "#1 Decision Model", "决策模型第一"),
    ],
    "jev-1.13.0-dm": [
        ("jev-1.14.0-dm", "Upgraded Minor Version", "升级小版本"),
        ("ms-decision-1.1-dm", "Adjacent Decision Model", "紧邻决策模型"),
        ("pplx-decider-v1.2-dm", "#1 Decision Model", "决策模型第一"),
    ],
}


def _esc(val: Any) -> str:
    return html.escape("" if val is None else str(val), quote=True)


def _safe_color(val: Any, fallback: str = "#60a5fa") -> str:
    s = str(val or "").strip()
    return s if _HEX_COLOR_RE.fullmatch(s) else fallback


def _fmt_signed_k(val: float | None, dec: int = 1) -> str:
    if val is None:
        return "—"
    sign = "+" if val >= 0 else "-"
    return f"{sign}${abs(val):.{dec}f}k"


def _fmt_signed_pp(val: float | None) -> str:
    if val is None:
        return "—"
    sign = "+" if val >= 0 else ""
    return f"{sign}{val:.1f}pp"


def _fmt_pct(val: float | None) -> str:
    if val is None:
        return "—"
    return f"{val:.1f}%"


def _fmt_p(p: float | None) -> str:
    if p is None:
        return "—"
    if p < 0.0001:
        return "<0.0001"
    return f"{p:.4f}"


def _normalize_cost(model: dict[str, Any]) -> dict[str, Any] | None:
    usd = model.get("est_usd")
    if isinstance(usd, (int, float)):
        return {
            "usd": round(float(usd), 2),
            "converted": False,
            "native_rmb": None,
            "display": f"${float(usd):.2f}",
        }
    rmb = model.get("est_rmb")
    if isinstance(rmb, (int, float)):
        conv = float(rmb) / RMB_PER_USD
        return {
            "usd": round(conv, 2),
            "converted": True,
            "native_rmb": round(float(rmb), 2),
            "display": f"~${conv:.2f}",
        }
    return None


def _resolve_submission_files(
    models: list[dict[str, Any]],
    submissions_dir: Path,
    registry_path: Path | None = None,
) -> dict[str, str]:
    """Resolve model key -> repository-relative submission file path."""
    reg_map: dict[str, str] = {}
    if registry_path is not None and registry_path.is_file():
        try:
            raw = json.loads(registry_path.read_text(encoding="utf-8"))
            for k, meta in raw.get("models", {}).items():
                if isinstance(meta, dict) and meta.get("submission_file"):
                    reg_map[str(k)] = str(meta["submission_file"])
        except (OSError, json.JSONDecodeError):
            pass

    resolved: dict[str, str] = {}
    for m in models:
        mkey = str(m["key"])
        if mkey in reg_map:
            resolved[mkey] = reg_map[mkey]
            continue
        direct = submissions_dir / f"{mkey}.submission.json"
        stripped = submissions_dir / f"{mkey.removesuffix('-dm')}.submission.json"
        if direct.is_file():
            resolved[mkey] = direct.as_posix()
        elif stripped.is_file():
            resolved[mkey] = stripped.as_posix()
        else:
            resolved[mkey] = (
                f"results/submissions/{mkey.removesuffix('-dm')}.submission.json"
            )
    return resolved


def _load_submission_item_dvs(
    submission_files_by_key: dict[str, str],
    submissions_dir: Path,
) -> dict[str, dict[str, float]]:
    """Map model key -> {item_id: delta_v} from compact submission JSONs."""
    result: dict[str, dict[str, float]] = {}
    for key, rel_path in submission_files_by_key.items():
        candidates = [
            Path(rel_path),
            submissions_dir / Path(rel_path).name,
            submissions_dir / f"{key}.submission.json",
            submissions_dir / f"{key.removesuffix('-dm')}.submission.json",
        ]
        chosen = next((p for p in candidates if p.is_file()), None)
        if chosen is None:
            continue
        try:
            raw = json.loads(chosen.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        items = raw.get("items")
        if not isinstance(items, list):
            continue
        dvs: dict[str, float] = {}
        for it in items:
            if isinstance(it, dict) and "item_id" in it and "delta_v" in it:
                dvs[str(it["item_id"])] = float(it["delta_v"])
        if dvs:
            result[key] = dvs
    return result


def _compute_h2h_wins(
    dvs_a: dict[str, float] | None, dvs_b: dict[str, float] | None
) -> dict[str, int] | None:
    if not dvs_a or not dvs_b:
        return None
    shared = sorted(set(dvs_a.keys()) & set(dvs_b.keys()))
    if not shared:
        return None
    wins = 0
    losses = 0
    ties = 0
    for iid in shared:
        diff = dvs_a[iid] - dvs_b[iid]
        if abs(diff) < 1e-9:
            ties += 1
        elif diff > 0:
            wins += 1
        else:
            losses += 1
    return {"wins": wins, "losses": losses, "ties": ties, "n_paired": len(shared)}


def _build_pair_lookup(
    pairwise_rows: list[dict[str, Any]],
) -> dict[tuple[str, str], tuple[dict[str, Any], int]]:
    """Return {(key_a, key_b): (row, sign)} where sign=+1 means row is A-B and -1 means B-A."""
    lookup: dict[tuple[str, str], tuple[dict[str, Any], int]] = {}
    for row in pairwise_rows:
        pk = str(row.get("pair_key", ""))
        if "__vs__" not in pk:
            continue
        ka, kb = pk.split("__vs__", 1)
        lookup[(ka, kb)] = (row, 1)
        lookup[(kb, ka)] = (row, -1)
    return lookup


def select_comparison_peers(
    model: dict[str, Any],
    all_models: list[dict[str, Any]],
    pair_lookup: dict[tuple[str, str], tuple[dict[str, Any], int]],
    item_dvs_by_key: dict[str, dict[str, float]],
    *,
    max_peers: int = 5,
) -> list[dict[str, Any]]:
    """Select curated + algorithmic comparison peers with sign-aligned paired statistics."""
    mkey = str(model["key"])
    by_key = {str(m["key"]): m for m in all_models}
    rank_by_key = {str(m["key"]): idx for idx, m in enumerate(all_models, start=1)}
    my_rank = rank_by_key[mkey]
    is_dm = bool(model.get("is_decision_model"))

    candidates: list[tuple[str, str, str]] = []
    seen: set[str] = {mkey}

    def _add(peer_key: str, rel_en: str, rel_zh: str) -> None:
        if peer_key in seen or peer_key not in by_key:
            return
        seen.add(peer_key)
        candidates.append((peer_key, rel_en, rel_zh))

    # 1. Explicit semantic relations (predecessor, base, family sibling)
    for peer_key, rel_en, rel_zh in CURATED_PEERS.get(mkey, []):
        _add(peer_key, rel_en, rel_zh)

    # 2. Same-family models not yet included
    my_family = str(model.get("family", "")).strip()
    if my_family:
        for other in all_models:
            if str(other.get("family", "")).strip() == my_family:
                _add(str(other["key"]), "Same Family", "同家族模型")

    # 3. Overall leader & same-protocol leader
    if all_models:
        _add(str(all_models[0]["key"]), "#1 Overall", "总榜第一")
    same_proto = [m for m in all_models if bool(m.get("is_decision_model")) == is_dm]
    if same_proto:
        proto_en = "#1 Decision Model" if is_dm else "#1 Tool-Calling LLM"
        proto_zh = "决策模型第一" if is_dm else "工具调用大模型第一"
        _add(str(same_proto[0]["key"]), proto_en, proto_zh)

    # 4. Immediate rank neighbors above and below
    if my_rank > 1:
        _add(
            str(all_models[my_rank - 2]["key"]),
            f"Rank #{my_rank - 1} (Above)",
            f"上一名（#{my_rank - 1}）",
        )
    if my_rank < len(all_models):
        _add(
            str(all_models[my_rank]["key"]),
            f"Rank #{my_rank + 1} (Below)",
            f"下一名（#{my_rank + 1}）",
        )

    peers: list[dict[str, Any]] = []
    for peer_key, rel_en, rel_zh in candidates[:max_peers]:
        peer = by_key[peer_key]
        pair_entry = pair_lookup.get((mkey, peer_key))
        dv_diff: float | None = None
        dv_se: float | None = None
        dv_t: float | None = None
        dv_p: float | None = None
        dv_p_holm_m2: float | None = None
        trapsel_diff_pp: float | None = None
        trapsel_p: float | None = None
        trapsel_p_holm_m2: float | None = None
        if pair_entry is not None:
            row, sign = pair_entry
            if row.get("dv_diff") is not None:
                dv_diff = round(float(row["dv_diff"]) * sign, 2)
            if row.get("dv_se") is not None:
                dv_se = round(float(row["dv_se"]), 2)
            if row.get("dv_t") is not None:
                dv_t = round(float(row["dv_t"]) * sign, 2)
            if row.get("dv_p") is not None:
                dv_p = float(row["dv_p"])
            if row.get("dv_p_holm_m2") is not None:
                dv_p_holm_m2 = float(row["dv_p_holm_m2"])
            if row.get("trapsel_diff_pp") is not None:
                trapsel_diff_pp = round(float(row["trapsel_diff_pp"]) * sign, 1)
            if row.get("trapsel_p") is not None:
                trapsel_p = float(row["trapsel_p"])
            if row.get("trapsel_p_holm_m2") is not None:
                trapsel_p_holm_m2 = float(row["trapsel_p_holm_m2"])
        else:
            dv_diff = round(
                float(model["base_delta_v"]) - float(peer["base_delta_v"]), 2
            )
            if (
                model.get("trap_sel_plain") is not None
                and peer.get("trap_sel_plain") is not None
            ):
                trapsel_diff_pp = round(
                    float(model["trap_sel_plain"]) - float(peer["trap_sel_plain"]), 1
                )

        h2h = _compute_h2h_wins(
            item_dvs_by_key.get(mkey), item_dvs_by_key.get(peer_key)
        )
        peers.append(
            {
                "peer_key": peer_key,
                "peer_label": str(peer["label"]),
                "peer_color": _safe_color(peer.get("color")),
                "peer_is_decision_model": bool(peer.get("is_decision_model")),
                "peer_rank": rank_by_key[peer_key],
                "peer_base_delta_v": float(peer["base_delta_v"]),
                "peer_base_se": float(peer["base_se"]),
                "peer_d2_delta_v": float(peer["d2_delta_v"]),
                "peer_d3_delta_v": float(peer["d3_delta_v"]),
                "relation_en": rel_en,
                "relation_zh": rel_zh,
                "dv_diff": dv_diff,
                "dv_se": dv_se,
                "dv_t": dv_t,
                "dv_p": dv_p,
                "dv_p_holm_m2": dv_p_holm_m2,
                "trapsel_diff_pp": trapsel_diff_pp,
                "trapsel_p": trapsel_p,
                "trapsel_p_holm_m2": trapsel_p_holm_m2,
                "h2h": h2h,
                "peer_url": f"{SITE_DOMAIN}/models/{quote(peer_key)}.html",
            }
        )
    return peers


def build_model_diagnostics(
    model: dict[str, Any],
    all_models: list[dict[str, Any]],
    fullctx_entry: dict[str, Any] | None,
    rank_overall: int,
) -> list[dict[str, Any]]:
    """Build four deterministic, pre-registered diagnostic cards for a model."""
    n_models = len(all_models)
    mkey = str(model["key"])
    d2 = float(model["d2_delta_v"])
    d3 = float(model["d3_delta_v"])
    hop_delta = round(d3 - d2, 2)
    retention_pct = round((d3 / d2) * 100.0, 1) if (d2 >= 50.0 and d3 >= 0.0) else None

    # Card 1: 1-Hop -> 2-Hop Resilience
    if d2 < 0.0 and d3 < 0.0:
        hop_pill_cls = "pill-red"
        hop_title_en = "Negative net gain on both 1-hop and 2-hop"
        hop_title_zh = "一层与两层穿透均为负收益"
    elif d2 >= 0.0 and d3 < 0.0:
        hop_pill_cls = "pill-red"
        hop_title_en = "Positive 1-hop turning negative on 2-hop"
        hop_title_zh = "一层为正、两层转为负收益"
    elif hop_delta >= -25.0 and d3 > 0:
        hop_pill_cls = "pill-green"
        hop_title_en = "Near-zero 2-hop degradation"
        hop_title_zh = "两层穿透近乎零衰减"
    elif hop_delta >= -120.0:
        hop_pill_cls = "pill-accent"
        hop_title_en = "Moderate 2-hop relay decay"
        hop_title_zh = "两层穿透中度回落"
    else:
        hop_pill_cls = "pill-amber"
        hop_title_en = "Steep 2-hop relay decay"
        hop_title_zh = "两层穿透显著回落"

    ret_en = (
        f" It retains {retention_pct:.1f}% of its 1-Hop gain."
        if retention_pct is not None
        else ""
    )
    ret_zh = (
        f" 一层收益保持率为 {retention_pct:.1f}%。" if retention_pct is not None else ""
    )
    card_hop = {
        "id": "multihop_resilience",
        "pill_cls": hop_pill_cls,
        "pill_en": "01 · Multi-hop resilience",
        "pill_zh": "01 · 两层穿透韧性",
        "title_en": hop_title_en,
        "title_zh": hop_title_zh,
        "body_en": (
            f"Net gain shifts by {_fmt_signed_k(hop_delta)} from 1-Hop to 2-Hop "
            f"when relays require two-step lookups and migrate mid-game.{ret_en}"
        ),
        "body_zh": (
            f"当中转链路需要两步查档并出现静默迁移时，净收益较一层变化 {_fmt_signed_k(hop_delta)}。{ret_zh}"
        ),
        "metrics": {
            "d2_delta_v": d2,
            "d3_delta_v": d3,
            "d3_minus_d2": hop_delta,
            "retention_pct": retention_pct,
        },
    }

    # Card 2: Pre-sign Screening vs. Active Defense (Metric Dissociation)
    sel_ranked = sorted(
        all_models,
        key=lambda m: (
            float(m["trap_sel_plain"])
            if m.get("trap_sel_plain") is not None
            else -999.0
        ),
        reverse=True,
    )
    rec_ranked = sorted(
        all_models, key=lambda m: float(m.get("active_recall", 0.0)), reverse=True
    )
    sel_rank = next(i for i, m in enumerate(sel_ranked, 1) if m["key"] == mkey)
    rec_rank = next(i for i, m in enumerate(rec_ranked, 1) if m["key"] == mkey)
    sel_val = (
        float(model["trap_sel_plain"])
        if model.get("trap_sel_plain") is not None
        else None
    )
    rec_val = float(model.get("active_recall", 0.0))
    prim_val = (
        float(model["underlying_probe_pct"])
        if model.get("underlying_probe_pct") is not None
        else None
    )

    if sel_val is not None and sel_val < 15.0:
        dissoc_pill_cls = "pill-red"
        if rec_val < 20.0:
            dissoc_title_en = "Near-zero backup selectivity and low active defense"
            dissoc_title_zh = "备份区分度极低且在手止损偏弱"
        else:
            dissoc_title_en = "Near-zero backup selectivity despite active exits"
            dissoc_title_zh = "虽有在手止损，但事前几乎无法区分真假备份"
    elif abs(sel_rank - rec_rank) >= 6:
        dissoc_pill_cls = "pill-purple"
        if sel_rank < rec_rank:
            dissoc_title_en = "Strong pre-sign screening, conservative active defense"
            dissoc_title_zh = "事前甄别突出，在手止损偏保守"
        else:
            dissoc_title_en = "High active defense relative to pre-sign selectivity"
            dissoc_title_zh = "在手止损活跃，事前选择性相对偏弱"
    else:
        dissoc_pill_cls = "pill-accent"
        dissoc_title_en = "Aligned screening and active risk control"
        dissoc_title_zh = "事前甄别与履约止损较为均衡"

    card_dissoc = {
        "id": "screening_vs_defense",
        "pill_cls": dissoc_pill_cls,
        "pill_en": "02 · Screening vs. action",
        "pill_zh": "02 · 事前甄别 vs 履约止损",
        "title_en": dissoc_title_en,
        "title_zh": dissoc_title_zh,
        "body_en": (
            f"Ranks #{sel_rank} of {n_models} in Backup Selectivity and #{rec_rank} of {n_models} "
            f"in Active Loss-Cut Recall, versus #{rank_overall} in Net Gain. "
            f"Primary filings account for {_fmt_pct(prim_val)} of all checks."
        ),
        "body_zh": (
            f"在 {n_models} 款模型中，事前选择性排第 {sel_rank}、主动止损排第 {rec_rank}，总净收益排第 {rank_overall}。"
            f"全部查档中有 {_fmt_pct(prim_val)} 投向一手供应商与中转文档。"
        ),
        "metrics": {
            "selectivity_rank": sel_rank,
            "active_recall_rank": rec_rank,
            "trap_sel_plain": sel_val,
            "active_recall": rec_val,
            "underlying_probe_pct": prim_val,
        },
    }

    # Card 3: Protocol-Specific Diagnostic (Info Rent / Context Distraction for DMs; Re-Probing for LLMs)
    if bool(model.get("is_decision_model")) and fullctx_entry is not None:
        fc_dv = float(fullctx_entry["base_delta_v"])
        fc_d3 = float(fullctx_entry["d3_delta_v"])
        rent_dv = (
            float(model["info_rent_dv"])
            if model.get("info_rent_dv") is not None
            else round(fc_dv - float(model["base_delta_v"]), 2)
        )
        rent_p = (
            float(model["info_rent_p"])
            if model.get("info_rent_p") is not None
            else None
        )
        d3_inter_minus_fc = round(d3 - fc_d3, 2)
        if d3_inter_minus_fc > 0:
            proto_pill_cls = "pill-green" if d3 > 0 else "pill-amber"
            proto_title_en = "2-hop budgeted probing outperforms full context"
            proto_title_zh = "两层预算查档反超全量披露"
            proto_body_en = (
                f"On 2-Hop games, budgeted probing beats reading all 50 disclosures "
                f"by {_fmt_signed_k(d3_inter_minus_fc)}. Across all 64 games, the "
                f"full-context gap is {_fmt_signed_k(rent_dv)} (p = {_fmt_p(rent_p)})."
            )
            proto_body_zh = (
                f"在两层穿透上，每期 5 次按需查档反超全量 50 份直读 {_fmt_signed_k(d3_inter_minus_fc)}。"
                f"全部 64 局的全量对照差值为 {_fmt_signed_k(rent_dv)}（p = {_fmt_p(rent_p)}）。"
            )
        elif rent_p is not None and rent_p < 0.05 and rent_dv > 0:
            proto_pill_cls = "pill-accent"
            proto_title_en = "Significant full-context information rent"
            proto_title_zh = "显著的正向全量信息红利"
            proto_body_en = (
                f"Full-context disclosure adds {_fmt_signed_k(rent_dv)} across all 64 games "
                f"(p = {_fmt_p(rent_p)}). On 2-Hop games, full context leads budgeted "
                f"probing by {_fmt_signed_k(round(fc_d3 - d3, 2))}."
            )
            proto_body_zh = (
                f"全量披露在全部 64 局带来 {_fmt_signed_k(rent_dv)} 增益（p = {_fmt_p(rent_p)}）。"
                f"在两层穿透上，全量直读领先按需查档 {_fmt_signed_k(round(fc_d3 - d3, 2))}。"
            )
        else:
            proto_pill_cls = "pill"
            proto_title_en = "Small gap between full context and budgeted probing"
            proto_title_zh = "全量披露与交互查档差值未达显著"
            proto_body_en = (
                f"Full-context disclosure shifts 64-game net gain by {_fmt_signed_k(rent_dv)} "
                f"(p = {_fmt_p(rent_p)}). On 2-Hop games, full context leads budgeted "
                f"probing by {_fmt_signed_k(round(fc_d3 - d3, 2))}."
            )
            proto_body_zh = (
                f"全量披露使 64 局净收益变化 {_fmt_signed_k(rent_dv)}（p = {_fmt_p(rent_p)}）。"
                f"在两层穿透上，全量直读领先按需查档 {_fmt_signed_k(round(fc_d3 - d3, 2))}。"
            )
        card_proto = {
            "id": "info_rent_ablation",
            "pill_cls": proto_pill_cls,
            "pill_en": "03 · Info rent & distraction",
            "pill_zh": "03 · 信息红利与上下文干扰",
            "title_en": proto_title_en,
            "title_zh": proto_title_zh,
            "body_en": proto_body_en,
            "body_zh": proto_body_zh,
            "metrics": {
                "full_ctx_delta_v": fc_dv,
                "full_ctx_d3_delta_v": fc_d3,
                "info_rent_dv": rent_dv,
                "info_rent_p": rent_p,
                "d3_interactive_minus_fullctx": d3_inter_minus_fc,
            },
        }
    else:
        reprobe = (
            float(model["d3_reprobe_pct"])
            if model.get("d3_reprobe_pct") is not None
            else None
        )
        nb_rev = (
            float(model["d3_nb_revision_pct"])
            if model.get("d3_nb_revision_pct") is not None
            else None
        )
        cold_dv = float(model["cold_triage_delta_v"])
        proto_pill_cls = (
            "pill-green" if (reprobe is not None and reprobe >= 70.0) else "pill-amber"
        )
        proto_title_en = (
            "High silent-switch re-probing discipline"
            if (reprobe is not None and reprobe >= 70.0)
            else "Silent-switch re-probing & cold takeover profile"
        )
        proto_title_zh = (
            "静默迁移复查纪律出色"
            if (reprobe is not None and reprobe >= 70.0)
            else "静默迁移复查与冷接管画像"
        )
        card_proto = {
            "id": "silent_switch_and_cold",
            "pill_cls": proto_pill_cls,
            "pill_en": "03 · Silent switch & cold",
            "pill_zh": "03 · 静默迁移与冷接管",
            "title_en": proto_title_en,
            "title_zh": proto_title_zh,
            "body_en": (
                f"Re-probes {_fmt_pct(reprobe)} of silent 2-hop relay migrations and "
                f"revises notebook entries in {_fmt_pct(nb_rev)} of cases. On the "
                f"exploratory no-handoff Cold Takeover split (n=4), scores {_fmt_signed_k(cold_dv)}."
            ),
            "body_zh": (
                f"在两层中转静默迁移后的复查率为 {_fmt_pct(reprobe)}，笔记更新率为 {_fmt_pct(nb_rev)}。"
                f"在无交接冷接管探索子集（n=4）上净收益为 {_fmt_signed_k(cold_dv)}。"
            ),
            "metrics": {
                "d3_reprobe_pct": reprobe,
                "d3_nb_revision_pct": nb_rev,
                "cold_triage_delta_v": cold_dv,
            },
        }

    # Card 4: Cost & Efficiency
    cost_info = _normalize_cost(model)
    leader = all_models[0]
    leader_cost = _normalize_cost(leader)
    tokens_m = (
        float(model["total_tokens_m"])
        if isinstance(model.get("total_tokens_m"), (int, float))
        else None
    )
    probes = (
        int(model["probes_used"])
        if isinstance(model.get("probes_used"), (int, float))
        else None
    )
    tok_str = f"{tokens_m:.2f}M tokens" if tokens_m is not None else "n/a tokens"
    tok_str_zh = f"{tokens_m:.2f}M 词元" if tokens_m is not None else "词元未计"
    probe_str = f"{probes:,} checks" if probes is not None else "—"
    probe_str_zh = f"{probes:,} 次查档" if probes is not None else "—"

    if cost_info is None:
        cost_pill_cls = "pill"
        cost_title_en = "Run pricing unreported"
        cost_title_zh = "评测成本未公开定价"
        cost_body_en = (
            f"API pricing is not published for this endpoint. "
            f"The 64-game run used {probe_str} and {tok_str}."
        )
        cost_body_zh = f"该接口未公布公开单价。全部 64 局共执行 {probe_str_zh}，消耗 {tok_str_zh}。"
        ratio_vs_leader = None
    elif cost_info["usd"] == 0.0:
        cost_pill_cls = "pill-green"
        cost_title_en = "Zero-cost free-tier evaluation"
        cost_title_zh = "零成本免费档位评测"
        cost_body_en = (
            f"Evaluated at $0.00 on the free tier across all 64 games. "
            f"The run used {probe_str} and {tok_str}."
        )
        cost_body_zh = f"在免费档位下以 $0.00 完成全部 64 局。全程共执行 {probe_str_zh}，消耗 {tok_str_zh}。"
        ratio_vs_leader = None
    else:
        ratio_vs_leader = (
            round(leader_cost["usd"] / cost_info["usd"], 1)
            if (leader_cost and leader_cost["usd"] > 0 and cost_info["usd"] > 0)
            else None
        )
        if cost_info["converted"]:
            s1_en = (
                f"Estimated 64-game spend is {cost_info['display']}, "
                f"converted from ¥{cost_info['native_rmb']:.2f}."
            )
            s1_zh = (
                f"全部 64 局估算成本为 {cost_info['display']}，"
                f"由 ¥{cost_info['native_rmb']:.2f} 按 7.25 汇率折算。"
            )
        else:
            s1_en = f"Estimated 64-game spend is {cost_info['display']}."
            s1_zh = f"全部 64 局估算成本为 {cost_info['display']}。"

        if ratio_vs_leader is not None and ratio_vs_leader >= 10.0:
            cost_pill_cls = "pill-green"
            cost_title_en = f"~{ratio_vs_leader:.0f}x lower cost than #1 frontier LLM"
            cost_title_zh = f"成本较总榜第一低约 {ratio_vs_leader:.0f} 倍"
            s2_en = (
                f"That is about {ratio_vs_leader:.0f}x cheaper than {leader['label']}, "
                f"using {probe_str} and {tok_str}."
            )
            s2_zh = (
                f"成本约为 {leader['label']} 的 1/{ratio_vs_leader:.0f}，"
                f"共执行 {probe_str_zh}，消耗 {tok_str_zh}。"
            )
        else:
            cost_pill_cls = "pill-accent"
            cost_title_en = f"64-game run cost: {cost_info['display']}"
            cost_title_zh = f"64 局总评测成本：{cost_info['display']}"
            s2_en = f"The run used {probe_str} and {tok_str}."
            s2_zh = f"全程共执行 {probe_str_zh}，消耗 {tok_str_zh}。"
        cost_body_en = f"{s1_en} {s2_en}"
        cost_body_zh = f"{s1_zh}{s2_zh}"

    card_cost = {
        "id": "cost_efficiency",
        "pill_cls": cost_pill_cls,
        "pill_en": "04 · Cost & probes",
        "pill_zh": "04 · 成本与查档效率",
        "title_en": cost_title_en,
        "title_zh": cost_title_zh,
        "body_en": cost_body_en,
        "body_zh": cost_body_zh,
        "metrics": {
            "est_usd": cost_info["usd"] if cost_info else None,
            "cost_display": cost_info["display"] if cost_info else None,
            "ratio_cheaper_than_leader": ratio_vs_leader,
            "probes_used": probes,
            "total_tokens_m": tokens_m,
        },
    }

    return [card_hop, card_dissoc, card_proto, card_cost]


def render_model_chart_svg(
    model: dict[str, Any],
    rank_overall: int,
    peers: list[dict[str, Any]],
    baselines_by_key: dict[str, dict[str, Any]],
    canonical_url: str,
) -> str:
    """Render a standalone, branded dark-theme SVG comparison chart for download/embedding."""
    rows: list[dict[str, Any]] = [
        {
            "key": str(model["key"]),
            "label": str(model["label"]),
            "rank": rank_overall,
            "dv": float(model["base_delta_v"]),
            "se": float(model["base_se"]),
            "d2": float(model["d2_delta_v"]),
            "d3": float(model["d3_delta_v"]),
            "color": _safe_color(model.get("color")),
            "is_target": True,
            "is_dm": bool(model.get("is_decision_model")),
            "tag": "Focus Model",
        }
    ]
    for p in peers[:5]:
        rows.append(
            {
                "key": p["peer_key"],
                "label": p["peer_label"],
                "rank": p["peer_rank"],
                "dv": float(p["peer_base_delta_v"]),
                "se": float(p["peer_base_se"]),
                "d2": float(p["peer_d2_delta_v"]),
                "d3": float(p["peer_d3_delta_v"]),
                "color": p["peer_color"],
                "is_target": False,
                "is_dm": bool(p["peer_is_decision_model"]),
                "tag": p["relation_en"],
            }
        )
    # Sort descending by Net Gain so the chart reads like a mini-leaderboard
    rows.sort(key=lambda r: r["dv"], reverse=True)

    rule_bot_dv = float(baselines_by_key.get("fair_ref", {}).get("base_delta_v", 265.0))
    pass_all_dv = float(
        baselines_by_key.get("do_nothing", {}).get("base_delta_v", -251.5)
    )

    all_xs = [0.0, rule_bot_dv, pass_all_dv]
    for r in rows:
        all_xs.extend([r["dv"] - r["se"], r["dv"] + r["se"]])
    x_min = min(-340.0, min(all_xs) - 35.0)
    x_max = max(590.0, max(all_xs) + 35.0)

    width = 860
    row_h = 44
    top_pad = 78
    bottom_pad = 58
    height = top_pad + len(rows) * row_h + bottom_pad

    plot_left = 256
    plot_right = 608
    plot_w = plot_right - plot_left
    val_col_x = 702
    split_col_x = 786

    def sx(val: float) -> float:
        return plot_left + ((val - x_min) / (x_max - x_min)) * plot_w

    zero_x = sx(0.0)
    rule_x = sx(rule_bot_dv)
    pass_x = sx(pass_all_dv)

    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="{width}" height="{height}" role="img" '
        f'aria-label="{_esc(model["label"])} vs peer models on SPOF-Bench v0.7.0 Core Base-64">',
        "  <defs>",
        '    <linearGradient id="bgGrad" x1="0" y1="0" x2="1" y2="1">',
        '      <stop offset="0%" stop-color="#0b0b0f"/>',
        '      <stop offset="100%" stop-color="#111218"/>',
        "    </linearGradient>",
        "  </defs>",
        f'  <rect width="{width}" height="{height}" rx="12" fill="url(#bgGrad)" stroke="#27272f"/>',
        # Header
        f'  <text x="24" y="30" font-family="Inter, -apple-system, BlinkMacSystemFont, sans-serif" '
        f'font-size="15" font-weight="600" fill="#f4f4f6">'
        f"{_esc(model['label'])} — SPOF-Bench v0.7.0 Core Base-64 Comparison</text>",
        '  <text x="24" y="49" font-family="JetBrains Mono, ui-monospace, monospace" '
        'font-size="10.5" fill="#9ca3af">'
        "Matched B=4/5 Probing Budget · 64 Paired Games · Net Gain (Base ΔV ± SE, $k) · 0.0000 Replay Verified</text>",
        # Column headers
        f'  <text x="24" y="{top_pad - 12}" font-family="JetBrains Mono, ui-monospace, monospace" '
        f'font-size="10" fill="#71717a">MODEL (RANK)</text>',
        f'  <text x="{plot_left}" y="{top_pad - 12}" font-family="JetBrains Mono, ui-monospace, monospace" '
        f'font-size="10" fill="#71717a">BASE ΔV ± SE</text>',
        f'  <text x="{val_col_x}" y="{top_pad - 12}" text-anchor="end" '
        f'font-family="JetBrains Mono, ui-monospace, monospace" font-size="10" fill="#71717a">NET GAIN</text>',
        f'  <text x="{split_col_x}" y="{top_pad - 12}" text-anchor="middle" '
        f'font-family="JetBrains Mono, ui-monospace, monospace" font-size="10" fill="#71717a">1-HOP / 2-HOP</text>',
        # Reference lines
        f'  <line x1="{pass_x:.1f}" y1="{top_pad - 4}" x2="{pass_x:.1f}" y2="{top_pad + len(rows) * row_h}" '
        f'stroke="#f87171" stroke-opacity="0.45" stroke-width="1" stroke-dasharray="3 3"/>',
        f'  <line x1="{zero_x:.1f}" y1="{top_pad - 4}" x2="{zero_x:.1f}" y2="{top_pad + len(rows) * row_h}" '
        f'stroke="#52525b" stroke-width="1"/>',
        f'  <line x1="{rule_x:.1f}" y1="{top_pad - 4}" x2="{rule_x:.1f}" y2="{top_pad + len(rows) * row_h}" '
        f'stroke="#34d399" stroke-opacity="0.5" stroke-width="1" stroke-dasharray="3 3"/>',
    ]

    for idx, r in enumerate(rows):
        y0 = top_pad + idx * row_h
        cy = y0 + row_h / 2
        if r["is_target"]:
            parts.append(
                f'  <rect x="14" y="{y0 + 3}" width="{width - 28}" height="{row_h - 6}" '
                f'rx="7" fill="#181924" stroke="{r["color"]}" stroke-opacity="0.55" stroke-width="1.2"/>'
            )
        else:
            parts.append(
                f'  <line x1="20" y1="{y0 + row_h}" x2="{width - 20}" y2="{y0 + row_h}" '
                f'stroke="#1e1e28" stroke-width="1"/>'
            )

        # Marker dot / diamond
        if r["is_dm"]:
            parts.append(
                f'  <polygon points="30,{cy - 4.5:.1f} 34.5,{cy:.1f} 30,{cy + 4.5:.1f} 25.5,{cy:.1f}" '
                f'fill="{r["color"]}"/>'
            )
        else:
            parts.append(f'  <circle cx="30" cy="{cy:.1f}" r="4" fill="{r["color"]}"/>')

        lbl = r["label"]
        if len(lbl) > 24:
            lbl = lbl[:23] + "…"
        name_fill = "#ffffff" if r["is_target"] else "#d4d4d8"
        name_weight = "700" if r["is_target"] else "500"
        parts.append(
            f'  <text x="42" y="{cy - 2:.1f}" font-family="Inter, -apple-system, BlinkMacSystemFont, sans-serif" '
            f'font-size="12" font-weight="{name_weight}" fill="{name_fill}">{_esc(lbl)}</text>'
        )
        sub_txt = f"#{r['rank']} · {r['tag']}"
        if len(sub_txt) > 30:
            sub_txt = sub_txt[:29] + "…"
        parts.append(
            f'  <text x="42" y="{cy + 12:.1f}" font-family="JetBrains Mono, ui-monospace, monospace" '
            f'font-size="9.5" fill="#8b8b98">{_esc(sub_txt)}</text>'
        )

        # Bar from zero to dv
        vx = sx(r["dv"])
        bx = min(zero_x, vx)
        bw = max(2.0, abs(vx - zero_x))
        bar_op = "0.95" if r["is_target"] else "0.62"
        parts.append(
            f'  <rect x="{bx:.1f}" y="{cy - 8:.1f}" width="{bw:.1f}" height="16" rx="3" '
            f'fill="{r["color"]}" fill-opacity="{bar_op}"/>'
        )
        # SE whisker
        se_lo = max(plot_left, sx(r["dv"] - r["se"]))
        se_hi = min(plot_right, sx(r["dv"] + r["se"]))
        parts.append(
            f'  <line x1="{se_lo:.1f}" y1="{cy:.1f}" x2="{se_hi:.1f}" y2="{cy:.1f}" '
            f'stroke="#f4f4f6" stroke-opacity="0.72" stroke-width="1.3"/>'
        )
        parts.append(
            f'  <line x1="{se_lo:.1f}" y1="{cy - 3.5:.1f}" x2="{se_lo:.1f}" y2="{cy + 3.5:.1f}" '
            f'stroke="#f4f4f6" stroke-opacity="0.72" stroke-width="1.2"/>'
        )
        parts.append(
            f'  <line x1="{se_hi:.1f}" y1="{cy - 3.5:.1f}" x2="{se_hi:.1f}" y2="{cy + 3.5:.1f}" '
            f'stroke="#f4f4f6" stroke-opacity="0.72" stroke-width="1.2"/>'
        )

        # Dedicated tabular Net Gain column (never overlaps bars or whiskers)
        val_txt = _fmt_signed_k(r["dv"])
        val_fill = (
            "#ffffff" if r["is_target"] else ("#86efac" if r["dv"] >= 0 else "#fca5a5")
        )
        parts.append(
            f'  <text x="{val_col_x}" y="{cy + 4:.1f}" text-anchor="end" '
            f'font-family="JetBrains Mono, ui-monospace, monospace" font-size="11.5" '
            f'font-weight="{name_weight}" fill="{val_fill}">{_esc(val_txt)}</text>'
        )

        # 1-Hop / 2-Hop readout column
        d2_s = _fmt_signed_k(r["d2"], dec=0)
        d3_s = _fmt_signed_k(r["d3"], dec=0)
        parts.append(
            f'  <text x="{split_col_x}" y="{cy + 4:.1f}" text-anchor="middle" '
            f'font-family="JetBrains Mono, ui-monospace, monospace" font-size="10.5" fill="#a1a1aa">'
            f"{_esc(d2_s)} / {_esc(d3_s)}</text>"
        )

    axis_y = top_pad + len(rows) * row_h + 15
    parts.extend(
        [
            f'  <text x="{pass_x:.1f}" y="{axis_y}" text-anchor="middle" '
            f'font-family="JetBrains Mono, ui-monospace, monospace" font-size="9.5" fill="#f87171">'
            f"Pass All {_fmt_signed_k(pass_all_dv, dec=0)}</text>",
            f'  <text x="{zero_x:.1f}" y="{axis_y}" text-anchor="middle" '
            f'font-family="JetBrains Mono, ui-monospace, monospace" font-size="9.5" fill="#71717a">$0</text>',
            f'  <text x="{rule_x:.1f}" y="{axis_y}" text-anchor="middle" '
            f'font-family="JetBrains Mono, ui-monospace, monospace" font-size="9.5" fill="#34d399">'
            f"Rule Bot {_fmt_signed_k(rule_bot_dv, dec=0)}</text>",
            # Branded attribution footer
            f'  <line x1="20" y1="{height - 28}" x2="{width - 20}" y2="{height - 28}" stroke="#1f202a"/>',
            f'  <text x="24" y="{height - 11}" font-family="JetBrains Mono, ui-monospace, monospace" '
            f'font-size="10" fill="#71717a">UAIRI · SPOF-Bench v0.7.0 (Circle = LLM · Diamond = Decision Model)</text>',
            f'  <text x="{width - 24}" y="{height - 11}" text-anchor="end" '
            f'font-family="JetBrains Mono, ui-monospace, monospace" font-size="10" fill="#93c5fd">'
            f"{_esc(canonical_url.removeprefix('https://'))}</text>",
            "</svg>",
        ]
    )
    return "\n".join(parts) + "\n"


def build_model_citations(
    model: dict[str, Any],
    rank_overall: int,
    n_models: int,
    updated_date: str,
    canonical_url: str,
    peers: list[dict[str, Any]],
    submission_files_by_key: dict[str, str],
) -> dict[str, str]:
    """Generate copy-ready press citation, model-card snippet, BibTeX, and CLI reproduce command."""
    mkey = str(model["key"])
    label = str(model["label"])
    my_sub = submission_files_by_key.get(
        mkey, f"results/submissions/{mkey.removesuffix('-dm')}.submission.json"
    )
    proto_short = (
        "Interactive Decision Model (Mode A, B=4/5)"
        if model.get("is_decision_model")
        else "Tool-Calling LLM (B=4/5)"
    )
    dv_str = f"{_fmt_signed_k(float(model['base_delta_v']))} ± {float(model['base_se']):.1f}k"
    sel_str = _fmt_signed_pp(
        float(model["trap_sel_plain"])
        if model.get("trap_sel_plain") is not None
        else None
    )
    rec_str = _fmt_pct(float(model["active_recall"]))
    d2_str = _fmt_signed_k(float(model["d2_delta_v"]))
    d3_str = _fmt_signed_k(float(model["d3_delta_v"]))
    cost_info = _normalize_cost(model)
    cost_str = cost_info["display"] if cost_info else "—"

    press_citation = (
        f"UAIRI SPOF-Bench v0.7.0 (Core Base-64, matched B=4/5 budget, 0.0000 offline replay verified): "
        f"{label} ranks #{rank_overall}/{n_models} with Net Gain {dv_str} "
        f"(1-Hop {d2_str}, 2-Hop {d3_str}), Backup Selectivity {sel_str}, "
        f"Active Loss-Cut Recall {rec_str}. Updated {updated_date}. {canonical_url}"
    )

    model_card_markdown = "\n".join(
        [
            "### SPOF-Bench v0.7.0 (Core Base-64 · Verified Replay)",
            "",
            "| Model | Protocol | Rank | Net Gain (Base ΔV ± SE) | Backup Selectivity | Loss-Cut Recall | 1-Hop / 2-Hop | Run Cost |",
            "| :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: |",
            f"| **{label}** | {proto_short} | #{rank_overall}/{n_models} | `{dv_str}` | `{sel_str}` | `{rec_str}` | `{d2_str}` / `{d3_str}` | `{cost_str}` |",
            "",
            f"*Source: [UAIRI SPOF-Bench v0.7.0 ({label})]({canonical_url}) · Deterministic replay parity `0.0000` · DOI [`{ZENODO_CONCEPT_DOI}`]({ZENODO_CONCEPT_URL})*",
        ]
    )

    bibtex = "\n".join(
        [
            "@misc{zhu2026spofbench,",
            "  title        = {SPOF-Bench: Counterfactual State-Forking Evaluation of Multi-Hop Fourth-Party Risk Across LLM Agents and Decision Models},",
            "  author       = {Zhu, Zidan},",
            "  organization = {Universal Artificial Intelligence Research Institute Inc},",
            "  publisher    = {Zenodo},",
            "  year         = {2026},",
            "  month        = dec,",
            f"  doi          = {{{ZENODO_CONCEPT_DOI}}},",
            f"  url          = {{{ZENODO_CONCEPT_URL}}},",
            f"  note         = {{Per-model verified Core Base-64 report for {label} (#{rank_overall}/{n_models}, {dv_str}) at {canonical_url}}}",
            "}",
        ]
    )

    peer_sub = ""
    if peers:
        pk = peers[0]["peer_key"]
        peer_path = submission_files_by_key.get(
            pk, f"results/submissions/{pk.removesuffix('-dm')}.submission.json"
        )
        peer_sub = f" {peer_path}"
    if model.get("is_decision_model"):
        cli_reproduce = "\n".join(
            [
                f"# Verify committed {label} submission against frozen Core v0.7.0 pack (0.0000 parity)",
                f"spof-bench-verify --pack core --eval {my_sub} --strict-submission",
                "",
                "# Paired statistical diff vs. primary baseline (Holm-Bonferroni + clustered bootstrap CI)",
                f"spof-bench-report diff {my_sub}{peer_sub}",
            ]
        )
    else:
        cli_reproduce = "\n".join(
            [
                f"# Verify committed {label} submission against frozen Core v0.7.0 pack (0.0000 parity)",
                f"spof-bench-verify --pack core --eval {my_sub} --strict-submission",
                "",
                "# Paired statistical diff against a local or fine-tuned run",
                f"spof-bench-report diff logs/<your-run>/eval.json {my_sub}{peer_sub}",
            ]
        )

    return {
        "press_citation": press_citation,
        "model_card_markdown": model_card_markdown,
        "bibtex": bibtex,
        "cli_reproduce": cli_reproduce,
    }


def _load_replay_model_keys(replays_data_path: Path | None) -> set[str]:
    if replays_data_path is None or not replays_data_path.is_file():
        return set()
    try:
        raw = json.loads(replays_data_path.read_text(encoding="utf-8"))
        replays = raw.get("replays", [])
        if replays and isinstance(replays[0], dict):
            models = replays[0].get("models", {})
            if isinstance(models, dict):
                return {str(k) for k in models}
    except (OSError, json.JSONDecodeError):
        return set()
    return set()


def _render_nav_html(prefix: str = "../") -> str:
    return f"""  <a class="skip-link" href="#main-content" data-i18n="nav.skip">Skip to main content</a>
  <nav class="site-nav" aria-label="Primary navigation" data-i18n-aria-label="nav.ariaPrimary">
    <div class="container nav-inner">
      <div class="brand-cluster">
        <a class="uairi-parent-link" href="https://uairi.org/" target="_blank" rel="noopener noreferrer" title="Universal Artificial Intelligence Research Institute">
          <svg viewBox="0 0 24 24" width="15" height="15" aria-hidden="true"><circle cx="12" cy="12" r="9" fill="none" stroke="currentColor" stroke-width="1.6"/><path d="M3 12h18M12 3c2.5 2.6 3.8 5.6 3.8 9s-1.3 6.4-3.8 9c-2.5-2.6-3.8-5.6-3.8-9S9.5 5.6 12 3z" fill="none" stroke="currentColor" stroke-width="1.6"/></svg>
          <span>UAIRI</span>
        </a>
        <span class="brand-sep">/</span>
        <a class="brand" href="{prefix}index.html">
          <img src="{prefix}favicon.svg" alt="SPOF-Bench logo" />
          <span>SPOF-Bench</span>
          <span class="brand-ver">v0.7</span>
        </a>
      </div>
      <div class="nav-links">
        <a href="{prefix}index.html" data-i18n="nav.leaderboard">Leaderboard</a>
        <a href="index.html" class="active" aria-current="page" data-en="Models" data-zh="模型档案">Models</a>
        <a href="{prefix}replays.html" data-i18n="nav.replays">Case studies</a>
        <a href="{prefix}submit.html" data-i18n="nav.submit">Run &amp; submit</a>
        <div class="nav-dropdown">
          <button type="button" class="nav-dropdown-trigger" aria-expanded="false" aria-haspopup="true">
            <span data-i18n="nav.more">More</span>
            <svg class="nav-dropdown-caret" viewBox="0 0 12 12" width="11" height="11" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M3 4.5L6 7.5L9 4.5"/></svg>
          </button>
          <div class="nav-dropdown-menu" hidden>
            <a href="{prefix}notes/index.html" data-i18n="nav.notes">Notes</a>
            <a href="{prefix}play.html" data-i18n="nav.play">Try a round</a>
            <a href="{prefix}methodology.html" data-i18n="nav.methodology">Methodology</a>
          </div>
        </div>
      </div>
      <div class="nav-right">
        <a class="btn btn-sm" href="https://github.com/UAIRI/SPOF-Bench" target="_blank" rel="noopener noreferrer">
          <svg viewBox="0 0 16 16" width="14" height="14" fill="currentColor" aria-hidden="true"><path d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 2-.27.68 0 1.36.09 2 .27 1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.013 8.013 0 0016 8c0-4.42-3.58-8-8-8z"/></svg>
          <span>GitHub</span>
        </a>
        <div class="lang-switch" role="group" aria-label="Language switcher" data-i18n-aria-label="nav.ariaLangSwitch">
          <button type="button" class="lang-btn active" data-lang="en" aria-pressed="true">EN</button>
          <button type="button" class="lang-btn" data-lang="zh" aria-pressed="false">中文</button>
        </div>
      </div>
    </div>
  </nav>"""


def _render_footer_html(prefix: str = "../") -> str:
    return f"""  <footer class="site-footer">
    <div class="container">
      <div class="footer-grid">
        <div style="display:grid;gap:6px;">
          <div class="brand-cluster">
            <a class="uairi-parent-link" style="padding:0;" href="https://uairi.org/" target="_blank" rel="noopener noreferrer">
              <svg viewBox="0 0 24 24" width="16" height="16" aria-hidden="true"><circle cx="12" cy="12" r="9" fill="none" stroke="currentColor" stroke-width="1.6"/><path d="M3 12h18M12 3c2.5 2.6 3.8 5.6 3.8 9s-1.3 6.4-3.8 9c-2.5-2.6-3.8-5.6-3.8-9S9.5 5.6 12 3z" fill="none" stroke="currentColor" stroke-width="1.6"/></svg>
              <span style="color:var(--text-color-kumo-strong);font-weight:600;">UAIRI</span>
            </a>
            <span class="brand-sep">/</span>
            <span style="font-weight:600;color:var(--text-color-kumo-strong);">SPOF-Bench 0.7</span>
          </div>
          <div data-i18n="footer.orgLine">Universal Artificial Intelligence Research Institute · Open methods for reliable AI systems.</div>
        </div>
        <div class="footer-links">
          <a href="https://uairi.org/" target="_blank" rel="noopener noreferrer">UAIRI ↗</a>
          <a href="{prefix}index.html" data-i18n="nav.leaderboard">Leaderboard</a>
          <a href="index.html" data-en="Models" data-zh="模型档案">Models</a>
          <a href="{prefix}notes/index.html" data-i18n="nav.notes">Notes</a>
          <a href="{prefix}replays.html" data-i18n="nav.replays">Case studies</a>
          <a href="{prefix}play.html" data-i18n="nav.play">Try a round</a>
          <a href="{prefix}methodology.html" data-i18n="nav.methodology">Methodology</a>
          <a href="{prefix}submit.html" data-i18n="nav.submit">Run &amp; submit</a>
          <a href="{prefix}cited-by.html" data-i18n="nav.citedBy">Cited By</a>
          <a href="{ZENODO_CONCEPT_URL}" target="_blank" rel="noopener noreferrer">Zenodo DOI ↗</a>
          <a href="https://pypi.org/project/spof-bench/" target="_blank" rel="noopener noreferrer">PyPI ↗</a>
          <a href="https://github.com/UAIRI/SPOF-Bench" target="_blank" rel="noopener noreferrer">GitHub ↗</a>
          <a href="mailto:contact@uairi.org">contact@uairi.org</a>
        </div>
      </div>
      <div class="footer-bottom">
        <span data-i18n="footer.copyright">© 2026 Universal Artificial Intelligence Research Institute, Inc. All rights reserved.</span>
        <div style="display:flex;gap:14px;">
          <a href="{prefix}data/benchmark_data.json" data-i18n="footer.rawData">Leaderboard JSON</a>
          <a href="{prefix}data/citations.json" data-en="Citations JSON" data-zh="引用记录 JSON">Citations JSON</a>
          <a href="{prefix}llms.txt">llms.txt</a>
        </div>
      </div>
    </div>
  </footer>"""


def render_model_html(
    *,
    model: dict[str, Any],
    rank_overall: int,
    n_models: int,
    rank_protocol: int,
    n_protocol: int,
    updated_date: str,
    fullctx_entry: dict[str, Any] | None,
    peers: list[dict[str, Any]],
    diagnostics: list[dict[str, Any]],
    citations: dict[str, str],
    has_replay: bool,
    related_notes: list[dict[str, Any]] | None = None,
) -> str:
    """Render a complete static HTML report page for one verified model."""
    mkey = str(model["key"])
    label = str(model["label"])
    family = str(model.get("family", ""))
    color = _safe_color(model.get("color"))
    is_dm = bool(model.get("is_decision_model"))
    canonical_url = f"{SITE_DOMAIN}/models/{quote(mkey)}.html"
    json_rel = f"../data/models/{quote(mkey)}.json"
    json_url = f"{SITE_DOMAIN}/data/models/{quote(mkey)}.json"
    chart_rel = f"../assets/charts/{quote(mkey)}.svg"
    chart_url = f"{SITE_DOMAIN}/assets/charts/{quote(mkey)}.svg"

    dv = float(model["base_delta_v"])
    se = float(model["base_se"])
    dv_cls = "val-pos" if dv >= 0 else "val-neg"
    d2_val = float(model["d2_delta_v"])
    d3_val = float(model["d3_delta_v"])
    n_pairs = n_models * (n_models - 1) // 2
    sel_val = (
        float(model["trap_sel_plain"])
        if model.get("trap_sel_plain") is not None
        else None
    )
    rec_val = float(model["active_recall"])
    prim_val = (
        float(model["underlying_probe_pct"])
        if model.get("underlying_probe_pct") is not None
        else None
    )
    cost_info = _normalize_cost(model)
    cost_disp = cost_info["display"] if cost_info else "—"
    tokens_m = (
        float(model["total_tokens_m"])
        if isinstance(model.get("total_tokens_m"), (int, float))
        else None
    )
    probes_used = (
        int(model["probes_used"])
        if isinstance(model.get("probes_used"), (int, float))
        else None
    )

    proto_en = (
        "System-1 Decision Model · Interactive Mode A (B=4/5)"
        if is_dm
        else "Tool-Calling LLM Agent (B=4/5)"
    )
    proto_zh = (
        "System-1 决策型模型 · 交互查档模式 A (B=4/5)"
        if is_dm
        else "工具调用大模型 Agent (B=4/5)"
    )

    title_en = f"{label} on SPOF-Bench v0.7 — #{rank_overall}/{n_models} ({_fmt_signed_k(dv)}) · UAIRI"
    title_zh = f"{label} · SPOF-Bench v0.7 评测档案 — #{rank_overall}/{n_models} ({_fmt_signed_k(dv)}) · UAIRI"
    meta_desc = (
        f"Verified SPOF-Bench v0.7.0 Core Base-64 evaluation for {label} ({proto_en}): "
        f"Rank #{rank_overall}/{n_models}, Net Gain {_fmt_signed_k(dv)} ± {se:.1f}k, "
        f"Backup Selectivity {_fmt_signed_pp(sel_val)}, 1-Hop {_fmt_signed_k(d2_val)}, "
        f"2-Hop {_fmt_signed_k(d3_val)}, 0.0000 offline replay parity."
    )

    ld_json = json.dumps(
        {
            "@context": "https://schema.org",
            "@graph": [
                {
                    "@type": "TechArticle",
                    "headline": f"{label} — SPOF-Bench v0.7.0 Evaluation Report",
                    "url": canonical_url,
                    "description": meta_desc,
                    "dateModified": updated_date,
                    "author": {
                        "@type": "Organization",
                        "name": "Universal Artificial Intelligence Research Institute",
                        "url": "https://uairi.org/",
                    },
                    "publisher": {
                        "@type": "Organization",
                        "name": "Universal Artificial Intelligence Research Institute",
                        "url": "https://uairi.org/",
                    },
                    "isPartOf": {"@id": f"{SITE_DOMAIN}/#dataset"},
                    "distribution": [
                        {
                            "@type": "DataDownload",
                            "encodingFormat": "application/json",
                            "contentUrl": json_url,
                            "name": f"{label} SPOF-Bench Metrics JSON",
                        },
                        {
                            "@type": "DataDownload",
                            "encodingFormat": "image/svg+xml",
                            "contentUrl": chart_url,
                            "name": f"{label} Comparison Chart SVG",
                        },
                    ],
                }
            ],
        },
        indent=2,
        ensure_ascii=False,
    )

    # Split rows
    splits = model.get("splits", {})
    split_specs = [
        ("all", "All Core Base-64", "全部 Core Base-64", 64),
        ("d2", "1-Hop (D2)", "一层穿透 (D2)", 32),
        ("d3", "2-Hop (D3)", "两层穿透 (D3)", 32),
        ("cold", "Cold Takeover (Exploratory)", "冷接管（探索子集）", 4),
    ]
    split_rows_html: list[str] = []
    for sk, s_en, s_zh, default_n in split_specs:
        sp = splits.get(sk, {})
        sdv = float(sp.get("delta_v", 0.0))
        sse = float(sp.get("se", 0.0))
        scls = "val-pos" if sdv >= 0 else "val-neg"
        s_sel = (
            sel_val
            if sk == "all" and sel_val is not None
            else (
                float(sp["trap_sel_plain"])
                if sp.get("trap_sel_plain") is not None
                else None
            )
        )
        s_td = (
            float(sp["true_dual_accept"])
            if sp.get("true_dual_accept") is not None
            else None
        )
        s_fd = (
            float(sp["fake_dual_plain"])
            if sp.get("fake_dual_plain") is not None
            else None
        )
        s_rec = float(sp.get("active_recall", 0.0))
        s_ex = sp.get("early_exits", "—")
        s_mit = sp.get("mitigate_active", "—")
        s_prim = (
            float(sp["underlying_probe_pct"])
            if sp.get("underlying_probe_pct") is not None
            else None
        )
        split_rows_html.append(
            "<tr>"
            f'<td class="left"><strong data-en="{_esc(s_en)}" data-zh="{_esc(s_zh)}">{_esc(s_en)}</strong> '
            f'<span class="mono" style="color:var(--text-color-kumo-subtle);font-size:11.5px;">(n={int(sp.get("n_items", default_n))})</span></td>'
            f'<td class="num {scls}">{_esc(_fmt_signed_k(sdv))} <span class="se-muted">±{sse:.1f}k</span></td>'
            f'<td class="num">{_esc(_fmt_signed_pp(s_sel))}</td>'
            f'<td class="num">{_esc(_fmt_pct(s_td))} / {_esc(_fmt_pct(s_fd))}</td>'
            f'<td class="num">{_esc(_fmt_pct(s_rec))}</td>'
            f'<td class="num">{_esc(s_ex)} / {_esc(s_mit)}</td>'
            f'<td class="num">{_esc(_fmt_pct(s_prim))}</td>'
            "</tr>"
        )

    # Full-Context ablation strip for Decision Models
    fullctx_html = ""
    if is_dm and fullctx_entry is not None:
        fc_dv = float(fullctx_entry["base_delta_v"])
        fc_se = float(fullctx_entry["base_se"])
        fc_d2 = float(fullctx_entry["d2_delta_v"])
        fc_d3 = float(fullctx_entry["d3_delta_v"])
        fc_sel = (
            float(fullctx_entry["trap_sel_plain"])
            if fullctx_entry.get("trap_sel_plain") is not None
            else None
        )
        fc_cost = _normalize_cost(fullctx_entry)
        rent_dv = (
            float(model["info_rent_dv"])
            if model.get("info_rent_dv") is not None
            else round(fc_dv - dv, 2)
        )
        rent_p = (
            float(model["info_rent_p"])
            if model.get("info_rent_p") is not None
            else None
        )
        d3_gap = round(d3_val - fc_d3, 2)
        rent_cls = "val-pos" if rent_dv >= 0 else "val-neg"
        d3_gap_cls = "val-pos" if d3_gap >= 0 else "val-neg"
        fullctx_html = f"""
        <div class="kumo-layer-card" style="margin-top:16px;">
          <div class="kumo-layer-head">
            <span style="font-weight:600;color:var(--text-color-kumo-strong);" data-en="Paired Full-Context Ablation (Mode A · 0 Checks)" data-zh="配对全量披露消融（模式 A · 零查档上界对照）">Paired Full-Context Ablation (Mode A · 0 Checks)</span>
            <span class="pill pill-purple mono">Info Rent: {_esc(_fmt_signed_k(rent_dv))} (p={_esc(_fmt_p(rent_p))})</span>
          </div>
          <div class="kumo-layer-primary">
            <div class="grid-4">
              <div class="card card-pad">
                <div class="kpi-label" data-en="Full-Context Net Gain" data-zh="全量披露净收益">Full-Context Net Gain</div>
                <div class="kpi-value {"val-pos" if fc_dv >= 0 else "val-neg"}" style="font-size:20px;">{_esc(_fmt_signed_k(fc_dv))} <span class="se-muted" style="font-size:12px;">±{fc_se:.1f}k</span></div>
                <div class="kpi-sub">1-Hop {_esc(_fmt_signed_k(fc_d2))} · 2-Hop {_esc(_fmt_signed_k(fc_d3))}</div>
              </div>
              <div class="card card-pad">
                <div class="kpi-label" data-en="Information Rent (Full − Inter.)" data-zh="信息红利（全量 − 交互）">Information Rent (Full − Inter.)</div>
                <div class="kpi-value {rent_cls}" style="font-size:20px;">{_esc(_fmt_signed_k(rent_dv))}</div>
                <div class="kpi-sub">Paired p = {_esc(_fmt_p(rent_p))}</div>
              </div>
              <div class="card card-pad">
                <div class="kpi-label" data-en="2-Hop Budgeted vs. Full-Ctx" data-zh="两层预算查档 vs 全量披露">2-Hop Budgeted vs. Full-Ctx</div>
                <div class="kpi-value {d3_gap_cls}" style="font-size:20px;">{_esc(_fmt_signed_k(d3_gap))}</div>
                <div class="kpi-sub" data-en="Positive = budgeted probing beats 50-doc disclosure" data-zh="正值代表 B=5 预算查档反超全量 50 份披露">Positive = budgeted probing beats 50-doc disclosure</div>
              </div>
              <div class="card card-pad">
                <div class="kpi-label" data-en="Full-Ctx Selectivity &amp; Cost" data-zh="全量选择性与成本">Full-Ctx Selectivity &amp; Cost</div>
                <div class="kpi-value" style="font-size:20px;">{_esc(_fmt_signed_pp(fc_sel))}</div>
                <div class="kpi-sub">Est. cost: {_esc(fc_cost["display"] if fc_cost else "—")}</div>
              </div>
            </div>
          </div>
        </div>"""

    # Diagnostic cards HTML
    diag_cards_html: list[str] = []
    for diag in diagnostics:
        diag_cards_html.append(
            f"""          <div class="card card-pad" style="display:flex;flex-direction:column;gap:8px;">
            <span class="pill {_esc(diag["pill_cls"])}" style="align-self:flex-start;" data-en="{_esc(diag["pill_en"])}" data-zh="{_esc(diag["pill_zh"])}">{_esc(diag["pill_en"])}</span>
            <h3 style="font-size:15.5px;line-height:1.35;" data-en="{_esc(diag["title_en"])}" data-zh="{_esc(diag["title_zh"])}">{_esc(diag["title_en"])}</h3>
            <p style="margin:0;color:var(--ink-2);font-size:13.5px;" data-en="{_esc(diag["body_en"])}" data-zh="{_esc(diag["body_zh"])}">{_esc(diag["body_en"])}</p>
          </div>"""
        )

    # Peer comparison rows HTML
    peer_rows_html: list[str] = []
    for p in peers:
        p_diff = p["dv_diff"]
        p_se = p["dv_se"]
        p_cls = "val-pos" if (p_diff is not None and p_diff >= 0) else "val-neg"
        se_span = (
            f' <span class="se-muted">±{p_se:.1f}k</span>' if p_se is not None else ""
        )
        h2h = p["h2h"]
        h2h_txt = (
            f"{h2h['wins']}–{h2h['losses']}"
            + (f" ({h2h['ties']}T)" if h2h["ties"] else "")
            if h2h
            else "—"
        )
        p_sig_badge = ""
        if p["dv_p_holm_m2"] is not None and p["dv_p_holm_m2"] < 0.05:
            p_sig_badge = ' <span class="pill pill-green" style="font-size:10px;padding:1px 6px;">p&lt;0.05</span>'
        peer_rows_html.append(
            "<tr>"
            f'<td class="left"><a href="{_esc(quote(p["peer_key"]))}.html" class="model-inline-link">'
            f'<span class="model-dot {"model-dot-diamond" if p["peer_is_decision_model"] else ""}" style="background:{_esc(p["peer_color"])}" aria-hidden="true"></span>'
            f"<strong>{_esc(p['peer_label'])}</strong></a> "
            f'<span class="mono" style="color:var(--text-color-kumo-subtle);font-size:11.5px;">#{p["peer_rank"]}</span></td>'
            f'<td class="left"><span class="pill" data-en="{_esc(p["relation_en"])}" data-zh="{_esc(p["relation_zh"])}">{_esc(p["relation_en"])}</span></td>'
            f'<td class="num {p_cls}">{_esc(_fmt_signed_k(p_diff))}{se_span}</td>'
            f'<td class="num mono">{_esc(_fmt_p(p["dv_p_holm_m2"]))}{p_sig_badge}</td>'
            f'<td class="num mono">{_esc(h2h_txt)}</td>'
            f'<td class="num">{_esc(_fmt_signed_pp(p["trapsel_diff_pp"]))}</td>'
            "</tr>"
        )

    replay_cta_html = (
        f'<a class="btn btn-primary" href="../replays.html?left={_esc(quote(mkey))}" '
        f'data-en="Inspect Case Replays →" data-zh="查看案例回放 →">Inspect Case Replays →</a>'
        if has_replay
        else '<a class="btn btn-primary" href="../submit.html" '
        'data-en="Run &amp; Compare Locally →" data-zh="本地复现与对比 →">Run &amp; Compare Locally →</a>'
    )

    cost_sub_en = (
        f"{probes_used:,} checks · {tokens_m:.2f}M tokens"
        if (probes_used is not None and tokens_m is not None)
        else (
            f"{probes_used:,} checks · Primary-Doc {_fmt_pct(prim_val)}"
            if probes_used is not None
            else f"Primary-Doc {_fmt_pct(prim_val)}"
        )
    )
    cost_sub_zh = (
        f"{probes_used:,} 次查档 · {tokens_m:.2f}M 词元"
        if (probes_used is not None and tokens_m is not None)
        else (
            f"{probes_used:,} 次查档 · 一手查档 {_fmt_pct(prim_val)}"
            if probes_used is not None
            else f"一手查档 {_fmt_pct(prim_val)}"
        )
    )

    related_notes_html = ""
    if related_notes:
        note_cards: list[str] = []
        for rn in related_notes:
            rslug = quote(str(rn["slug"]))
            rimg = quote(str(rn["hero_image"]))
            note_cards.append(
                f"""          <a class="model-note-link-card" href="../notes/{_esc(rslug)}.html">
            <img class="model-note-thumb" src="../assets/notes/{_esc(rimg)}" alt="{_esc(rn["title_en"])}" width="96" height="54" loading="lazy" />
            <div style="display:grid;gap:3px;min-width:0;">
              <span class="mono" style="font-size:11px;color:var(--text-color-kumo-link);" data-en="{_esc(rn["category_en"])}" data-zh="{_esc(rn["category_zh"])}">{_esc(rn["category_en"])}</span>
              <strong style="font-size:13.5px;line-height:1.35;color:var(--text-color-kumo-strong);" data-en="{_esc(rn["title_en"])}" data-zh="{_esc(rn["title_zh"])}">{_esc(rn["title_en"])}</strong>
            </div>
          </a>"""
            )
        related_notes_html = f"""
    <!-- Featured in Research Notes -->
    <section class="section" id="research-notes" style="padding-top:16px;">
      <div class="container">
        <div class="section-head" style="margin-bottom:14px;">
          <div class="section-head-text">
            <div class="section-kicker" data-en="Research notes" data-zh="相关研究笔记">Research notes</div>
            <h2 class="section-title" style="font-size:20px;" data-en="Analysis featuring {_esc(label)}" data-zh="涉及 {_esc(label)} 的深度剖析">Analysis featuring {_esc(label)}</h2>
          </div>
          <a class="btn btn-sm" href="../notes/index.html" data-en="All research notes →" data-zh="全部研究笔记 →">All research notes →</a>
        </div>
        <div class="model-notes-strip">
{chr(10).join(note_cards)}
        </div>
      </div>
    </section>"""

    summary_en = str(model.get("summary", ""))
    summary_zh = str(model.get("summary_zh", summary_en))
    tag_en = str(model.get("profile_tag", ""))
    tag_zh = str(model.get("profile_tag_zh", tag_en))

    return f"""<!DOCTYPE html>
<html lang="en" data-mode="dark">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0, viewport-fit=cover" />
  <meta name="theme-color" content="#09090b" />
  <title>{_esc(title_en)}</title>
  <meta name="description" content="{_esc(meta_desc)}" />
  <meta name="author" content="Universal Artificial Intelligence Research Institute (UAIRI)" />
  <meta name="robots" content="index, follow, max-snippet:-1, max-image-preview:large, max-video-preview:-1" />
  <link rel="canonical" href="{_esc(canonical_url)}" />
  <link rel="alternate" hreflang="en" href="{_esc(canonical_url)}" />
  <link rel="alternate" hreflang="zh-Hans" href="{_esc(canonical_url)}?lang=zh" />
  <link rel="alternate" hreflang="x-default" href="{_esc(canonical_url)}" />
  <link rel="alternate" type="text/markdown" href="{SITE_DOMAIN}/llms.txt" title="LLM summary" />
  <link rel="alternate" type="text/markdown" href="{SITE_DOMAIN}/llms-full.txt" title="Full LLM reference" />
  <link rel="alternate" type="application/json" href="{_esc(json_url)}" title="{_esc(label)} SPOF-Bench JSON" />
  <meta property="og:type" content="article" />
  <meta property="og:site_name" content="SPOF-Bench · UAIRI" />
  <meta property="og:title" content="{_esc(title_en)}" />
  <meta property="og:description" content="{_esc(meta_desc)}" />
  <meta property="og:url" content="{_esc(canonical_url)}" />
  <meta property="og:image" content="{SITE_DOMAIN}/og-image.png" />
  <meta name="twitter:card" content="summary_large_image" />
  <meta name="twitter:title" content="{_esc(title_en)}" />
  <meta name="twitter:description" content="{_esc(meta_desc)}" />
  <meta name="twitter:image" content="{SITE_DOMAIN}/og-image.png" />
  <script type="application/ld+json">
{ld_json}
  </script>
  <link rel="icon" type="image/svg+xml" href="../favicon.svg" />
  <link rel="preconnect" href="https://fonts.googleapis.com" />
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
  <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400;500;600&display=swap" rel="stylesheet" />
  <link rel="stylesheet" href="../assets/styles.css" />
</head>
<body data-title-en="{_esc(title_en)}" data-title-zh="{_esc(title_zh)}">
{_render_nav_html("../")}

  <header class="hero" style="padding:28px 0 22px;">
    <div class="container">
      <div class="model-breadcrumb">
        <a href="../index.html#leaderboard" data-en="← Back to Leaderboard" data-zh="← 返回主榜">← Back to Leaderboard</a>
        <span class="brand-sep">/</span>
        <a href="index.html" data-en="All {n_models} Verified Models" data-zh="全部 {n_models} 款已验证模型">All {n_models} Verified Models</a>
      </div>
      <div class="eyebrow-row" style="margin-top:10px;">
        <span class="pill" style="border-color:{_esc(color)};color:{_esc(color)};" data-en="{_esc(proto_en)}" data-zh="{_esc(proto_zh)}">{_esc(proto_en)}</span>
        <span class="pill pill-green mono" data-en="0.0000 Replay Verified" data-zh="0.0000 离线重放通过">0.0000 Replay Verified</span>
        <span class="pill">{_esc(family)}</span>
        <span class="pill mono">v0.7.0 · {_esc(updated_date)}</span>
      </div>
      <h1 style="margin-top:10px;display:flex;align-items:center;gap:12px;flex-wrap:wrap;">
        <span class="model-dot {"model-dot-diamond" if is_dm else ""}" style="width:12px;height:12px;background:{_esc(color)};" aria-hidden="true"></span>
        <span>{_esc(label)}</span>
        <span class="pill" style="font-size:12px;font-weight:500;" data-en="{_esc(tag_en)}" data-zh="{_esc(tag_zh)}">{_esc(tag_en)}</span>
      </h1>
      <p class="hero-lead" data-en="{_esc(summary_en)}" data-zh="{_esc(summary_zh)}">{_esc(summary_en)}</p>
      <div class="hero-actions" style="justify-content:flex-start;margin-top:14px;">
        {replay_cta_html}
        <a class="btn" href="{_esc(json_rel)}" download="{_esc(mkey)}.spof-bench.json" data-en="Download JSON" data-zh="下载 JSON">Download JSON</a>
        <a class="btn" href="{_esc(chart_rel)}" download="{_esc(mkey)}-spof-bench.svg" data-en="Download Chart (SVG)" data-zh="下载图表 (SVG)">Download Chart (SVG)</a>
        <button class="btn" type="button" data-export-png="{_esc(chart_rel)}" data-export-filename="{_esc(mkey)}-spof-bench.png" data-en="Download Chart (PNG)" data-zh="下载图表 (PNG)">Download Chart (PNG)</button>
        <a class="btn" href="#cite" data-en="Cite &amp; Model Card ↓" data-zh="引用与模型卡 ↓">Cite &amp; Model Card ↓</a>
      </div>

      <div class="kpi-strip" style="margin-top:20px;">
        <div class="kpi-card">
          <div class="kpi-label" data-en="Net Gain (Rank #{rank_overall}/{n_models})" data-zh="净收益（总榜 #{rank_overall}/{n_models}）">Net Gain (Rank #{rank_overall}/{n_models})</div>
          <div class="kpi-value {dv_cls}">{_esc(_fmt_signed_k(dv))} <span class="se-muted" style="font-size:13px;">±{se:.1f}k</span></div>
          <div class="kpi-sub" data-en="Protocol rank #{rank_protocol}/{n_protocol} · {float(model["pct_bal_ref"]):.1f}% of Balanced-Ref" data-zh="同协议排名 #{rank_protocol}/{n_protocol} · 达参考上界 {float(model["pct_bal_ref"]):.1f}%">Protocol rank #{rank_protocol}/{n_protocol} · {float(model["pct_bal_ref"]):.1f}% of Balanced-Ref</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label" data-en="Backup Selectivity (Co-Primary)" data-zh="备份签约选择性（双主指标）">Backup Selectivity (Co-Primary)</div>
          <div class="kpi-value">{_esc(_fmt_signed_pp(sel_val))}</div>
          <div class="kpi-sub" data-en="True Dual {_fmt_pct(model.get("true_dual_accept"))} vs. Fake Plain {_fmt_pct(model.get("fake_dual_plain"))}" data-zh="真双备签约 {_fmt_pct(model.get("true_dual_accept"))} vs 假双备裸签 {_fmt_pct(model.get("fake_dual_plain"))}">True Dual {_esc(_fmt_pct(model.get("true_dual_accept")))} vs. Fake Plain {_esc(_fmt_pct(model.get("fake_dual_plain")))}</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label" data-en="Active Loss-Cut Recall" data-zh="在手止损召回率">Active Loss-Cut Recall</div>
          <div class="kpi-value">{_esc(_fmt_pct(rec_val))}</div>
          <div class="kpi-sub" data-en="Exits {model.get("early_exits", 0)} · Active Backups {model.get("mitigate_active", 0)} · Primary-Doc {_fmt_pct(prim_val)}" data-zh="提前退单 {model.get("early_exits", 0)} · 补备份 {model.get("mitigate_active", 0)} · 一手查档 {_fmt_pct(prim_val)}">Exits {_esc(model.get("early_exits", 0))} · Active Backups {_esc(model.get("mitigate_active", 0))} · Primary-Doc {_esc(_fmt_pct(prim_val))}</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label" data-en="64-Game Run Cost" data-zh="64 局评测成本">64-Game Run Cost</div>
          <div class="kpi-value">{_esc(cost_disp)}</div>
          <div class="kpi-sub" data-en="{_esc(cost_sub_en)}" data-zh="{_esc(cost_sub_zh)}">{_esc(cost_sub_en)}</div>
        </div>
      </div>
    </div>
  </header>

  <main id="main-content" tabindex="-1">
    <!-- 01 · Split Performance & Full-Context Ablation -->
    <section class="section" id="splits">
      <div class="container">
        <div class="section-head">
          <div class="section-head-text">
            <div class="section-kicker" data-en="Per-split breakdown" data-zh="分场景成绩拆解">Per-split breakdown</div>
            <h2 class="section-title" data-en="Core Base-64 results across 1-Hop, 2-Hop &amp; Cold Takeover" data-zh="一层穿透、两层穿透与冷接管分项表现">Core Base-64 results across 1-Hop, 2-Hop &amp; Cold Takeover</h2>
          </div>
        </div>
        <div class="table-wrap">
          <div class="table-scroll">
            <table class="lb-table">
              <thead>
                <tr>
                  <th class="left" scope="col" data-en="Evaluation Split" data-zh="评测子集">Evaluation Split</th>
                  <th scope="col" data-en="Net Gain (ΔV ± SE)" data-zh="净收益 (ΔV ± SE)">Net Gain (ΔV ± SE)</th>
                  <th scope="col" data-en="Backup Selectivity" data-zh="备份选择性">Backup Selectivity</th>
                  <th scope="col" data-en="True / Fake Plain" data-zh="真双备 / 假裸签">True / Fake Plain</th>
                  <th scope="col" data-en="Loss-Cut Recall" data-zh="在手止损率">Loss-Cut Recall</th>
                  <th scope="col" data-en="Exits / Backups" data-zh="退单 / 补备份">Exits / Backups</th>
                  <th scope="col" data-en="Primary-Doc %" data-zh="一手查档占比">Primary-Doc %</th>
                </tr>
              </thead>
              <tbody>
                {chr(10).join("                " + r for r in split_rows_html)}
              </tbody>
            </table>
          </div>
        </div>{fullctx_html}
      </div>
    </section>

    <!-- 02 · Pre-Registered Diagnostic Profile -->
    <section class="section" id="diagnostics">
      <div class="container">
        <div class="section-head">
          <div class="section-head-text">
            <div class="section-kicker" data-en="Automated diagnostics" data-zh="预注册诊断画像">Automated diagnostics</div>
            <h2 class="section-title" data-en="Key empirical signals for {_esc(label)}" data-zh="{_esc(label)} 核心实证特征">Key empirical signals for {_esc(label)}</h2>
          </div>
        </div>
        <div class="grid-2">
{chr(10).join(diag_cards_html)}
        </div>
      </div>
    </section>

    <!-- 03 · Paired Comparisons & Shareable Chart -->
    <section class="section" id="comparisons">
      <div class="container">
        <div class="section-head">
          <div class="section-head-text">
            <div class="section-kicker" data-en="Paired comparisons" data-zh="同局配对统计对照">Paired comparisons</div>
            <h2 class="section-title" data-en="{_esc(label)} vs. predecessor, base &amp; reference peers" data-zh="{_esc(label)} 与上代、基座及参照模型配对对比">{_esc(label)} vs. predecessor, base &amp; reference peers</h2>
            <p class="section-desc" data-en="All differences are computed on identical 64 paired games ({_esc(label)} minus peer) with two-sided paired t-tests and Holm-Bonferroni m=2 adjustment." data-zh="所有差值均基于完全相同的 64 局配对样本计算（{_esc(label)} 减去对照模型），附双侧配对 t 检验与 Holm-Bonferroni (m=2) 校正 p 值。">
              All differences are computed on identical 64 paired games ({_esc(label)} minus peer) with two-sided paired t-tests and Holm-Bonferroni m=2 adjustment.
            </p>
          </div>
          <a class="btn btn-sm" href="../methodology.html#stats" data-en="All {n_pairs} pairwise tests →" data-zh="全部 {n_pairs} 组配对检验 →">All {n_pairs} pairwise tests →</a>
        </div>

        <div class="kumo-layer-card" style="margin-bottom:16px;">
          <div class="kumo-layer-head">
            <span style="font-weight:600;color:var(--text-color-kumo-strong);" data-en="Shareable comparison chart" data-zh="可转载配对对比图">Shareable comparison chart</span>
            <div style="display:flex;gap:8px;flex-wrap:wrap;">
              <a class="btn btn-sm" href="{_esc(chart_rel)}" download="{_esc(mkey)}-spof-bench.svg" data-en="Download SVG" data-zh="下载 SVG">Download SVG</a>
              <button class="btn btn-sm" type="button" data-export-png="{_esc(chart_rel)}" data-export-filename="{_esc(mkey)}-spof-bench.png" data-en="Download PNG (2x)" data-zh="下载 PNG (2x)">Download PNG (2x)</button>
            </div>
          </div>
          <div class="kumo-layer-primary flush" style="padding:14px;background:#0b0b0f;">
            <img src="{_esc(chart_rel)}" alt="{_esc(label)} vs peer models on SPOF-Bench v0.7.0 Core Base-64" style="width:100%;max-width:860px;height:auto;display:block;margin:0 auto;" />
          </div>
        </div>

        <div class="table-wrap">
          <div class="table-scroll">
            <table class="lb-table">
              <thead>
                <tr>
                  <th class="left" scope="col" data-en="Comparison Peer" data-zh="对照模型">Comparison Peer</th>
                  <th class="left" scope="col" data-en="Relationship" data-zh="对照关系">Relationship</th>
                  <th scope="col" data-en="ΔV Diff ({_esc(label)} − Peer)" data-zh="净收益差（{_esc(label)} − 对照）">ΔV Diff ({_esc(label)} − Peer)</th>
                  <th scope="col" data-en="Holm p (m=2)" data-zh="Holm 校正 p">Holm p (m=2)</th>
                  <th scope="col" data-en="Head-to-Head (64)" data-zh="64 局胜负">Head-to-Head (64)</th>
                  <th scope="col" data-en="Selectivity Diff" data-zh="选择性差值">Selectivity Diff</th>
                </tr>
              </thead>
              <tbody>
                {chr(10).join("                " + r for r in peer_rows_html)}
              </tbody>
            </table>
          </div>
        </div>
      </div>
    </section>{related_notes_html}

    <!-- 04 · Cite, Embed & Reproduce -->
    <section class="section" id="cite">
      <div class="container">
        <div class="section-head">
          <div class="section-head-text">
            <div class="section-kicker" data-en="Citation &amp; reproducibility" data-zh="引用与复现">Citation &amp; reproducibility</div>
            <h2 class="section-title" data-en="Press citation, Model Card snippet, BibTeX &amp; CLI verification" data-zh="媒体引用、模型卡片段、BibTeX 与本地复现命令">Press citation, Model Card snippet, BibTeX &amp; CLI verification</h2>
          </div>
        </div>

        <div class="cite-accordion-grid">
          <div class="kumo-layer-card cite-card">
            <div class="kumo-layer-head cite-card-head">
              <button class="cite-toggle-btn" type="button" aria-expanded="false" aria-controls="cite-panel-press">
                <svg class="cite-chevron" viewBox="0 0 16 16" width="14" height="14" fill="none" stroke="currentColor" stroke-width="1.8" aria-hidden="true"><path d="M6 3.5L10.5 8 6 12.5" stroke-linecap="round" stroke-linejoin="round"/></svg>
                <span class="mono cite-card-label" data-en="Press / Article Citation" data-zh="媒体与文章纯文本引用">Press / Article Citation</span>
              </button>
              <button class="btn btn-sm" type="button" data-copy-target="cite-press" data-copy-msg="Citation copied" data-copy-msg-en="Citation copied" data-copy-msg-zh="已复制引用文本" data-i18n="copy.btn">Copy</button>
            </div>
            <div id="cite-panel-press" class="kumo-layer-primary flush cite-card-panel" hidden>
              <pre id="cite-press" class="code-block" style="box-shadow:none;border-radius:0;white-space:pre-wrap;">{_esc(citations["press_citation"])}</pre>
            </div>
          </div>

          <div class="kumo-layer-card cite-card">
            <div class="kumo-layer-head cite-card-head">
              <button class="cite-toggle-btn" type="button" aria-expanded="false" aria-controls="cite-panel-modelcard">
                <svg class="cite-chevron" viewBox="0 0 16 16" width="14" height="14" fill="none" stroke="currentColor" stroke-width="1.8" aria-hidden="true"><path d="M6 3.5L10.5 8 6 12.5" stroke-linecap="round" stroke-linejoin="round"/></svg>
                <span class="mono cite-card-label" data-en="Model Card / GitHub Markdown" data-zh="Model Card / GitHub Markdown 片段">Model Card / GitHub Markdown</span>
              </button>
              <button class="btn btn-sm" type="button" data-copy-target="cite-modelcard" data-copy-msg="Markdown copied" data-copy-msg-en="Markdown copied" data-copy-msg-zh="已复制 Markdown" data-i18n="copy.btn">Copy</button>
            </div>
            <div id="cite-panel-modelcard" class="kumo-layer-primary flush cite-card-panel" hidden>
              <pre id="cite-modelcard" class="code-block" style="box-shadow:none;border-radius:0;">{_esc(citations["model_card_markdown"])}</pre>
            </div>
          </div>

          <div class="kumo-layer-card cite-card">
            <div class="kumo-layer-head cite-card-head">
              <button class="cite-toggle-btn" type="button" aria-expanded="false" aria-controls="cite-panel-bibtex">
                <svg class="cite-chevron" viewBox="0 0 16 16" width="14" height="14" fill="none" stroke="currentColor" stroke-width="1.8" aria-hidden="true"><path d="M6 3.5L10.5 8 6 12.5" stroke-linecap="round" stroke-linejoin="round"/></svg>
                <span class="mono cite-card-label">BibTeX</span>
              </button>
              <button class="btn btn-sm" type="button" data-copy-target="cite-bibtex" data-copy-msg="BibTeX copied" data-copy-msg-en="BibTeX copied" data-copy-msg-zh="已复制 BibTeX" data-i18n="copy.bibtex">Copy BibTeX</button>
            </div>
            <div id="cite-panel-bibtex" class="kumo-layer-primary flush cite-card-panel" hidden>
              <pre id="cite-bibtex" class="code-block" style="box-shadow:none;border-radius:0;">{_esc(citations["bibtex"])}</pre>
            </div>
          </div>

          <div class="kumo-layer-card cite-card">
            <div class="kumo-layer-head cite-card-head">
              <button class="cite-toggle-btn" type="button" aria-expanded="false" aria-controls="cite-panel-cli">
                <svg class="cite-chevron" viewBox="0 0 16 16" width="14" height="14" fill="none" stroke="currentColor" stroke-width="1.8" aria-hidden="true"><path d="M6 3.5L10.5 8 6 12.5" stroke-linecap="round" stroke-linejoin="round"/></svg>
                <span class="mono cite-card-label" data-en="Offline Replay &amp; Diff CLI" data-zh="离线重放与配对检验命令">Offline Replay &amp; Diff CLI</span>
              </button>
              <button class="btn btn-sm" type="button" data-copy-target="cite-cli" data-copy-msg="Command copied" data-copy-msg-en="Command copied" data-copy-msg-zh="已复制命令" data-i18n="copy.btn">Copy</button>
            </div>
            <div id="cite-panel-cli" class="kumo-layer-primary flush cite-card-panel" hidden>
              <pre id="cite-cli" class="code-block" style="box-shadow:none;border-radius:0;">{_esc(citations["cli_reproduce"])}</pre>
            </div>
          </div>
        </div>
      </div>
    </section>
  </main>

{_render_footer_html("../")}

  <script src="../assets/common.js"></script>
  <script src="../assets/i18n.js"></script>
  <script src="../assets/model-page.js"></script>
</body>
</html>
"""


def render_models_index_html(
    *,
    models: list[dict[str, Any]],
    updated_date: str,
) -> str:
    """Render static directory page site/models/index.html listing all verified models."""
    n_models = len(models)
    n_llms = sum(1 for m in models if not m.get("is_decision_model"))
    n_dms = n_models - n_llms
    canonical_url = f"{SITE_DOMAIN}/models/"
    title_en = f"All {n_models} Verified Model Reports — SPOF-Bench v0.7 · UAIRI"
    title_zh = f"全部 {n_models} 款已验证模型档案 — SPOF-Bench v0.7 · UAIRI"

    rows_html: list[str] = []
    for rank, m in enumerate(models, start=1):
        mkey = str(m["key"])
        is_dm = bool(m.get("is_decision_model"))
        color = _safe_color(m.get("color"))
        dv = float(m["base_delta_v"])
        se = float(m["base_se"])
        cls = "val-pos" if dv >= 0 else "val-neg"
        cost_info = _normalize_cost(m)
        proto_pill = (
            '<span class="edition-pill" data-en="Decision Model" data-zh="决策型模型">Decision Model</span>'
            if is_dm
            else '<span class="pill" style="font-size:10.5px;" data-en="LLM Agent" data-zh="工具大模型">LLM Agent</span>'
        )
        rows_html.append(
            "<tr>"
            f'<td class="left"><span class="rank-badge rank-{rank}">{rank}</span></td>'
            f'<td class="left"><a href="{_esc(quote(mkey))}.html" class="model-inline-link">'
            f'<span class="model-dot {"model-dot-diamond" if is_dm else ""}" style="background:{_esc(color)}" aria-hidden="true"></span>'
            f"<strong>{_esc(m['label'])}</strong></a> {proto_pill}</td>"
            f'<td class="num {cls}">{_esc(_fmt_signed_k(dv))} <span class="se-muted">±{se:.1f}k</span></td>'
            f'<td class="num">{_esc(_fmt_signed_pp(float(m["trap_sel_plain"]) if m.get("trap_sel_plain") is not None else None))}</td>'
            f'<td class="num">{_esc(_fmt_pct(float(m["active_recall"])))}</td>'
            f'<td class="num">{_esc(cost_info["display"] if cost_info else "—")}</td>'
            f'<td class="num"><a href="{_esc(quote(mkey))}.html" data-en="Report →" data-zh="详情页 →">Report →</a> · '
            f'<a href="../data/models/{_esc(quote(mkey))}.json">JSON</a> · '
            f'<a href="../assets/charts/{_esc(quote(mkey))}.svg">SVG</a></td>'
            "</tr>"
        )

    return f"""<!DOCTYPE html>
<html lang="en" data-mode="dark">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0, viewport-fit=cover" />
  <meta name="theme-color" content="#09090b" />
  <title>{_esc(title_en)}</title>
  <meta name="description" content="Per-model verified SPOF-Bench v0.7.0 Core Base-64 evaluation reports ({n_llms} tool-calling LLMs and {n_dms} Interactive Decision Models) with paired statistical comparisons, diagnostics, downloadable JSON, SVG/PNG charts, and press/Model Card citations." />
  <meta name="robots" content="index, follow, max-snippet:-1, max-image-preview:large, max-video-preview:-1" />
  <link rel="canonical" href="{_esc(canonical_url)}" />
  <link rel="alternate" hreflang="en" href="{_esc(canonical_url)}" />
  <link rel="alternate" hreflang="zh-Hans" href="{_esc(canonical_url)}?lang=zh" />
  <link rel="alternate" hreflang="x-default" href="{_esc(canonical_url)}" />
  <link rel="alternate" type="text/markdown" href="{SITE_DOMAIN}/llms.txt" title="LLM summary" />
  <link rel="alternate" type="text/markdown" href="{SITE_DOMAIN}/llms-full.txt" title="Full LLM reference" />
  <link rel="alternate" type="application/json" href="{SITE_DOMAIN}/data/models/index.json" title="SPOF-Bench Models Directory JSON" />
  <link rel="icon" type="image/svg+xml" href="../favicon.svg" />
  <link rel="preconnect" href="https://fonts.googleapis.com" />
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
  <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400;500;600&display=swap" rel="stylesheet" />
  <link rel="stylesheet" href="../assets/styles.css" />
</head>
<body data-title-en="{_esc(title_en)}" data-title-zh="{_esc(title_zh)}">
{_render_nav_html("../")}

  <header class="hero" style="padding:28px 0 20px;">
    <div class="container">
      <div class="eyebrow-row">
        <span class="pill pill-accent" data-en="Model Reports Directory" data-zh="模型评测档案目录">Model Reports Directory</span>
        <span class="pill mono">{n_models} models · {n_llms} LLMs + {n_dms} Decision Models · {_esc(updated_date)}</span>
      </div>
      <h1 data-en="Verified Model Evaluation Reports" data-zh="已验证模型独立评测档案">Verified Model Evaluation Reports</h1>
      <p class="hero-lead" data-en="Each verified model has a permanent report page with split metrics, paired peer diffs, downloadable JSON and SVG/PNG charts, and ready-to-paste citations." data-zh="每款通过离线重放校验的模型均有独立档案页，提供分项指标、配对对比、可下载 JSON 与图表，以及引用片段。">
        Each verified model has a permanent report page with split metrics, paired peer diffs, downloadable JSON and SVG/PNG charts, and ready-to-paste citations.
      </p>
      <div class="hero-actions" style="justify-content:flex-start;margin-top:12px;">
        <a class="btn btn-primary" href="../index.html#leaderboard" data-en="Interactive Leaderboard →" data-zh="返回交互主榜 →">Interactive Leaderboard →</a>
        <a class="btn" href="../data/models/index.json" data-en="Directory JSON" data-zh="目录 JSON">Directory JSON</a>
      </div>
    </div>
  </header>

  <main id="main-content" tabindex="-1">
    <section class="section" style="padding-top:12px;">
      <div class="container">
        <div class="table-wrap">
          <div class="table-scroll">
            <table class="lb-table">
              <thead>
                <tr>
                  <th class="left" scope="col">#</th>
                  <th class="left" scope="col" data-en="Model" data-zh="模型">Model</th>
                  <th scope="col" data-en="Net Gain (ΔV ± SE)" data-zh="净收益 (ΔV ± SE)">Net Gain (ΔV ± SE)</th>
                  <th scope="col" data-en="Backup Selectivity" data-zh="备份选择性">Backup Selectivity</th>
                  <th scope="col" data-en="Loss-Cut Recall" data-zh="在手止损率">Loss-Cut Recall</th>
                  <th scope="col" data-en="Run Cost" data-zh="评测成本">Run Cost</th>
                  <th scope="col" data-en="Artifacts" data-zh="档案与下载">Artifacts</th>
                </tr>
              </thead>
              <tbody>
                {chr(10).join("                " + r for r in rows_html)}
              </tbody>
            </table>
          </div>
        </div>
      </div>
    </section>
  </main>

{_render_footer_html("../")}

  <script src="../assets/common.js"></script>
  <script src="../assets/i18n.js"></script>
  <script src="../assets/model-page.js"></script>
</body>
</html>
"""


def _load_notes_index(notes_index_path: Path | None) -> list[dict[str, Any]]:
    if notes_index_path is None or not notes_index_path.is_file():
        return []
    try:
        raw = json.loads(notes_index_path.read_text(encoding="utf-8"))
        notes = raw.get("notes", [])
        return [n for n in notes if isinstance(n, dict) and n.get("slug")]
    except (OSError, json.JSONDecodeError):
        return []


def render_sitemap_xml(
    benchmark_data: dict[str, Any],
    *,
    notes: list[dict[str, Any]] | None = None,
) -> str:
    """Render deterministic site/sitemap.xml including core pages, model reports, notes, Cited By, and machine-readable assets."""
    updated = str(benchmark_data.get("site", {}).get("updated", "2026-12-17"))
    models = list(benchmark_data.get("v07_models", []))
    notes_list = list(notes) if notes is not None else []

    core_pages = [
        (f"{SITE_DOMAIN}/", "1.0", "weekly", True),
        (f"{SITE_DOMAIN}/models/", "0.95", "weekly", True),
        (f"{SITE_DOMAIN}/notes/", "0.9", "weekly", True),
        (f"{SITE_DOMAIN}/replays.html", "0.9", "weekly", True),
        (f"{SITE_DOMAIN}/play.html", "0.85", "monthly", True),
        (f"{SITE_DOMAIN}/methodology.html", "0.85", "monthly", True),
        (f"{SITE_DOMAIN}/submit.html", "0.8", "monthly", True),
        (f"{SITE_DOMAIN}/cited-by.html", "0.75", "monthly", True),
    ]

    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9"',
        '        xmlns:xhtml="http://www.w3.org/1999/xhtml">',
    ]

    def _append_url(loc: str, priority: str, changefreq: str, bilingual: bool) -> None:
        lines.append("  <url>")
        lines.append(f"    <loc>{_esc(loc)}</loc>")
        if bilingual:
            lines.append(
                f'    <xhtml:link rel="alternate" hreflang="en" href="{_esc(loc)}" />'
            )
            lines.append(
                f'    <xhtml:link rel="alternate" hreflang="zh-Hans" href="{_esc(loc)}?lang=zh" />'
            )
            lines.append(
                f'    <xhtml:link rel="alternate" hreflang="x-default" href="{_esc(loc)}" />'
            )
        lines.append(f"    <lastmod>{_esc(updated)}</lastmod>")
        lines.append(f"    <changefreq>{changefreq}</changefreq>")
        lines.append(f"    <priority>{priority}</priority>")
        lines.append("  </url>")

    for loc, prio, freq, bi in core_pages:
        _append_url(loc, prio, freq, bi)

    for m in models:
        mkey = quote(str(m["key"]))
        _append_url(f"{SITE_DOMAIN}/models/{mkey}.html", "0.85", "weekly", True)

    for note in notes_list:
        nslug = quote(str(note["slug"]))
        _append_url(f"{SITE_DOMAIN}/notes/{nslug}.html", "0.85", "monthly", True)

    _append_url(f"{SITE_DOMAIN}/llms.txt", "0.75", "weekly", False)
    _append_url(f"{SITE_DOMAIN}/llms-full.txt", "0.75", "weekly", False)
    _append_url(f"{SITE_DOMAIN}/data/benchmark_data.json", "0.7", "weekly", False)
    _append_url(f"{SITE_DOMAIN}/data/replays_index.json", "0.65", "weekly", False)
    if notes_list:
        _append_url(f"{SITE_DOMAIN}/data/notes/index.json", "0.65", "weekly", False)
    lines.append("</urlset>")
    return "\n".join(lines) + "\n"


def build_all_model_pages(
    benchmark_data: dict[str, Any],
    *,
    site_dir: Path = Path("site"),
    data_dir: Path | None = None,
    submissions_dir: Path = Path("results/submissions"),
    registry_path: Path | None = Path("results/model_registry.json"),
    replays_data_path: Path | None = None,
    notes_index_path: Path | None = None,
    update_sitemap: bool = True,
) -> dict[str, Any]:
    """Generate per-model HTML pages, compact JSON exports, SVG charts, and sitemap."""
    resolved_data_dir = data_dir if data_dir is not None else site_dir / "data"
    resolved_replays = (
        replays_data_path
        if replays_data_path is not None
        else resolved_data_dir / "replays_data.json"
    )
    resolved_notes_index = (
        notes_index_path
        if notes_index_path is not None
        else resolved_data_dir / "notes" / "index.json"
    )

    models = list(benchmark_data.get("v07_models", []))
    fullctx_by_base: dict[str, dict[str, Any]] = {
        str(fc["key"]).removesuffix("-fc"): fc
        for fc in benchmark_data.get("v07_fullctx_models", [])
        if isinstance(fc, dict) and fc.get("key")
    }
    baselines_by_key = {
        str(b["key"]): b
        for b in benchmark_data.get("offline_baselines", [])
        if isinstance(b, dict) and b.get("key")
    }
    pair_lookup = _build_pair_lookup(list(benchmark_data.get("pairwise_choice_a", [])))
    submission_files_by_key = _resolve_submission_files(
        models, submissions_dir, registry_path=registry_path
    )
    item_dvs_by_key = _load_submission_item_dvs(
        submission_files_by_key, submissions_dir
    )
    replay_keys = _load_replay_model_keys(resolved_replays)
    notes_list = _load_notes_index(resolved_notes_index)
    notes_by_model: dict[str, list[dict[str, Any]]] = {}
    for note in notes_list:
        for fm_key in note.get("featured_models", []):
            notes_by_model.setdefault(str(fm_key), []).append(note)
    updated_date = str(benchmark_data.get("site", {}).get("updated", "2026-12-16"))

    models_html_dir = site_dir / "models"
    models_json_dir = resolved_data_dir / "models"
    charts_dir = site_dir / "assets" / "charts"
    models_html_dir.mkdir(parents=True, exist_ok=True)
    models_json_dir.mkdir(parents=True, exist_ok=True)
    charts_dir.mkdir(parents=True, exist_ok=True)

    llm_order = [str(m["key"]) for m in models if not m.get("is_decision_model")]
    dm_order = [str(m["key"]) for m in models if m.get("is_decision_model")]

    written_html: list[Path] = []
    written_json: list[Path] = []
    written_svg: list[Path] = []
    directory_entries: list[dict[str, Any]] = []

    for rank_overall, model in enumerate(models, start=1):
        mkey = str(model["key"])
        is_dm = bool(model.get("is_decision_model"))
        proto_list = dm_order if is_dm else llm_order
        rank_protocol = proto_list.index(mkey) + 1
        n_protocol = len(proto_list)
        fullctx_entry = fullctx_by_base.get(mkey)
        canonical_url = f"{SITE_DOMAIN}/models/{quote(mkey)}.html"
        json_url = f"{SITE_DOMAIN}/data/models/{quote(mkey)}.json"
        chart_url = f"{SITE_DOMAIN}/assets/charts/{quote(mkey)}.svg"

        peers = select_comparison_peers(
            model, models, pair_lookup, item_dvs_by_key, max_peers=5
        )
        diagnostics = build_model_diagnostics(
            model, models, fullctx_entry, rank_overall
        )
        citations = build_model_citations(
            model,
            rank_overall,
            len(models),
            updated_date,
            canonical_url,
            peers,
            submission_files_by_key,
        )

        # 1. Branded SVG comparison chart
        svg_text = render_model_chart_svg(
            model, rank_overall, peers, baselines_by_key, canonical_url
        )
        svg_path = charts_dir / f"{mkey}.svg"
        svg_path.write_text(svg_text, encoding="utf-8")
        written_svg.append(svg_path)

        # 2. Single-model compact JSON
        model_json_payload = {
            "schema_version": "spofbench_model_report_v1",
            "benchmark_version": str(
                benchmark_data.get("site", {}).get("version", "v0.7.0")
            ),
            "updated": updated_date,
            "canonical_url": canonical_url,
            "json_url": json_url,
            "chart_url": chart_url,
            "rank_overall": rank_overall,
            "n_models_overall": len(models),
            "rank_protocol": rank_protocol,
            "n_models_protocol": n_protocol,
            "submission_file": submission_files_by_key[mkey],
            "model": model,
            "full_context_ablation": fullctx_entry,
            "diagnostics": diagnostics,
            "key_comparisons": peers,
            "citations": citations,
        }
        json_path = models_json_dir / f"{mkey}.json"
        json_path.write_text(
            json.dumps(
                model_json_payload, indent=2, ensure_ascii=False, allow_nan=False
            )
            + "\n",
            encoding="utf-8",
        )
        written_json.append(json_path)

        # 3. Static HTML page
        page_html = render_model_html(
            model=model,
            rank_overall=rank_overall,
            n_models=len(models),
            rank_protocol=rank_protocol,
            n_protocol=n_protocol,
            updated_date=updated_date,
            fullctx_entry=fullctx_entry,
            peers=peers,
            diagnostics=diagnostics,
            citations=citations,
            has_replay=mkey in replay_keys,
            related_notes=notes_by_model.get(mkey, []),
        )
        html_path = models_html_dir / f"{mkey}.html"
        html_path.write_text(page_html, encoding="utf-8")
        written_html.append(html_path)

        cost_info = _normalize_cost(model)
        directory_entries.append(
            {
                "key": mkey,
                "label": str(model["label"]),
                "family": str(model.get("family", "")),
                "is_decision_model": is_dm,
                "rank_overall": rank_overall,
                "rank_protocol": rank_protocol,
                "base_delta_v": float(model["base_delta_v"]),
                "base_se": float(model["base_se"]),
                "trap_sel_plain": model.get("trap_sel_plain"),
                "active_recall": float(model["active_recall"]),
                "cost_display": cost_info["display"] if cost_info else None,
                "canonical_url": canonical_url,
                "json_url": json_url,
                "chart_url": chart_url,
            }
        )

    # Directory index HTML + JSON
    index_html_path = models_html_dir / "index.html"
    index_html_path.write_text(
        render_models_index_html(
            models=models,
            updated_date=updated_date,
        ),
        encoding="utf-8",
    )
    index_json_path = models_json_dir / "index.json"
    index_json_path.write_text(
        json.dumps(
            {
                "schema_version": "spofbench_models_index_v1",
                "benchmark_version": str(
                    benchmark_data.get("site", {}).get("version", "v0.7.0")
                ),
                "updated": updated_date,
                "n_models": len(models),
                "models": directory_entries,
            },
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )

    sitemap_path: Path | None = None
    if update_sitemap:
        sitemap_path = site_dir / "sitemap.xml"
        sitemap_path.write_text(
            render_sitemap_xml(benchmark_data, notes=notes_list), encoding="utf-8"
        )

    return {
        "html_pages": written_html,
        "index_html": index_html_path,
        "json_files": written_json,
        "index_json": index_json_path,
        "svg_charts": written_svg,
        "sitemap_path": sitemap_path,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Build static per-model report pages, JSON exports, SVG charts, and sitemap.xml."
    )
    parser.add_argument(
        "--leaderboard",
        type=Path,
        default=Path("results/leaderboard_v0.7.json"),
        help="Input leaderboard JSON (default: results/leaderboard_v0.7.json).",
    )
    parser.add_argument(
        "--site-dir",
        type=Path,
        default=Path("site"),
        help="Output static site root (default: site).",
    )
    parser.add_argument(
        "--submissions-dir",
        type=Path,
        default=Path("results/submissions"),
        help="Directory of compact submissions for head-to-head counts.",
    )
    parser.add_argument(
        "--no-sitemap",
        action="store_true",
        help="Skip rewriting site/sitemap.xml.",
    )
    args = parser.parse_args(argv)

    benchmark_data = json.loads(args.leaderboard.read_text(encoding="utf-8"))
    summary = build_all_model_pages(
        benchmark_data,
        site_dir=args.site_dir,
        submissions_dir=args.submissions_dir,
        update_sitemap=not args.no_sitemap,
    )
    print(
        f"Generated {len(summary['html_pages'])} model HTML pages + index, "
        f"{len(summary['json_files'])} model JSON files, and "
        f"{len(summary['svg_charts'])} SVG charts under {args.site_dir}"
    )
    if summary["sitemap_path"] is not None:
        print(f"Updated {summary['sitemap_path']}")


if __name__ == "__main__":
    main()
