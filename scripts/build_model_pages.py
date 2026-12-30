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
import importlib.util
import json
import os
import re
import sys
import tempfile
from pathlib import Path
from typing import Any
from urllib.parse import quote

SITE_DOMAIN = "https://spof-bench.uairi.org"
ORG_JSONLD: dict[str, Any] = {
    "@context": "https://schema.org",
    "@type": "Organization",
    "@id": "https://uairi.org/#organization",
    "name": "Universal Artificial Intelligence Research Institute",
    "alternateName": "UAIRI",
    "url": "https://uairi.org/",
    "logo": f"{SITE_DOMAIN}/favicon.svg",
    "image": f"{SITE_DOMAIN}/og-image.png",
    "description": (
        "Universal Artificial Intelligence Research Institute (UAIRI), an open-source AI "
        "research institute creating SPOF-Bench and reliability evaluations for LLM agents "
        "and decision models."
    ),
    "email": "contact@uairi.org",
    "sameAs": [
        f"{SITE_DOMAIN}/",
        "https://github.com/UAIRI",
        "https://github.com/UAIRI/SPOF-Bench",
        "https://huggingface.co/UAIRI",
        "https://huggingface.co/datasets/UAIRI/SPOF-Bench",
        "https://pypi.org/project/spof-bench/",
        "https://arxiv.org/abs/2612.46406",
        "https://doi.org/10.5281/zenodo.25221039",
    ],
}
ARXIV_ID = "2612.46406"
ARXIV_URL = f"https://arxiv.org/abs/{ARXIV_ID}"
ARXIV_DOI = f"10.48550/arXiv.{ARXIV_ID}"
ARXIV_DOI_URL = f"https://doi.org/{ARXIV_DOI}"
ZENODO_CONCEPT_DOI = "10.5281/zenodo.25221039"
ZENODO_CONCEPT_URL = f"https://doi.org/{ZENODO_CONCEPT_DOI}"
RMB_PER_USD = 7.25
MODEL_DATE_PUBLISHED = "2026-12-15"

_HEX_COLOR_RE = re.compile(r"^#(?:[0-9a-fA-F]{3}|[0-9a-fA-F]{6})$")
_SAFE_SLUG_RE = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?$")
_CANONICAL_MODELS_CACHE: dict[str, tuple[str, str]] | None = None
_REPO_ROOT = Path(__file__).resolve().parents[1]
_NOTE_WEBP_WIDTHS: tuple[int, ...] = (192, 672, 1344)


def _note_webp_srcset(hero_image: str) -> str:
    """Build a responsive WebP srcset string for a committed note cover image."""
    stem = Path(hero_image).stem
    return ", ".join(
        f"/assets/notes/{quote(f'{stem}-{width}w.webp')} {width}w"
        for width in _NOTE_WEBP_WIDTHS
    )


# Fallback ZH strings for ARIA labels / note thumbnail alts in site/zh/index.html
# (matches site/assets/i18n.js DICT.zh contract so rebuilds stay deterministic).
_ZH_ARIA_FALLBACKS: dict[str, str] = {
    "aria.heroXrayTabs": "首屏视图模式",
    "aria.heroXraySvg": "SPOF-Bench 供应商依赖图：展示单点故障崩塌与隐蔽风险",
    "aria.protocolTabs": "评测协议",
    "aria.splitTabs": "基准切片",
    "aria.xaxisTabs": "图表横轴指标",
    "aria.paretoChart": "SPOF-Bench 二维帕累托图：对比各模型可靠性与净 ΔV",
    "aria.paretoScroll": "二维帕累托图（可左右滚动）",
    "aria.meth3dTabs": "3D 可视化模式",
    "aria.pairFilterTabs": "成对比较筛选",
    "aria.klineModeTabs": "轨迹图指标",
    "aria.klineChart": "双模型跨周期轨迹对比图",
    "aria.playStepper": "交互轮次进度",
    "aria.noteThumb1": "上下文干扰与光学对比示意图",
    "aria.noteThumb2": "快思考系统一与慢思考系统二路由对比示意图",
    "aria.noteThumb3": "诊断到行动的网络断裂示意图",
    "home.preprintTitle": "预印本 PDF 与归档数据包（Zenodo 概念 DOI：10.5281/zenodo.25221039）",
    "home.arxivTitle": "arXiv 预印本论文（arXiv:2612.46406，cs.CL / cs.AI）",
    "home.quickStart": "快速开始",
}


def _load_canonical_models() -> dict[str, tuple[str, str]]:
    """Cross-reference canonical model IDs & developers from scripts/export_eee_submission.py."""
    global _CANONICAL_MODELS_CACHE
    if _CANONICAL_MODELS_CACHE is not None:
        return _CANONICAL_MODELS_CACHE
    result: dict[str, tuple[str, str]] = {}
    eee_path = Path(__file__).resolve().parent / "export_eee_submission.py"
    if eee_path.is_file():
        try:
            spec = importlib.util.spec_from_file_location(
                "spof_export_eee_models", eee_path
            )
            if spec is not None and spec.loader is not None:
                mod = importlib.util.module_from_spec(spec)
                sys.modules[spec.name] = mod
                spec.loader.exec_module(mod)
                raw = getattr(mod, "CANONICAL_MODELS", {})
                if isinstance(raw, dict):
                    for k, meta in raw.items():
                        cid = getattr(meta, "canonical_id", None)
                        dev = getattr(meta, "developer", None)
                        if isinstance(cid, str) and isinstance(dev, str):
                            result[str(k)] = (cid, dev)
        except Exception:
            result = {}
    _CANONICAL_MODELS_CACHE = result
    return result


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


def _safe_jsonld_dumps(obj: Any) -> str:
    """Serialize JSON-LD safely for inline <script type='application/ld+json'> embedding."""
    raw = json.dumps(obj, indent=2, ensure_ascii=False)
    return raw.replace("&", "\\u0026").replace("<", "\\u003c").replace(">", "\\u003e")


def _validate_safe_slug(value: str, *, label: str) -> str:
    if not value or ".." in value or not _SAFE_SLUG_RE.fullmatch(value):
        raise ValueError(
            f"Unsafe {label} {value!r}: must match {_SAFE_SLUG_RE.pattern!r} without '..'"
        )
    return value


def _resolve_contained_path(
    base_dir: Path, raw_path: Path | str, *, label: str
) -> Path:
    base_resolved = base_dir.resolve()
    rel = Path(raw_path)
    if rel.is_absolute():
        raise ValueError(f"Unsafe {label} {raw_path!r}: absolute paths are not allowed")
    resolved = (base_resolved / rel).resolve()
    try:
        resolved.relative_to(base_resolved)
    except ValueError as exc:
        raise ValueError(
            f"Unsafe {label} {raw_path!r}: escapes base directory {base_resolved}"
        ) from exc
    return resolved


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


def _fmt_p_expr(p: float | None, *, compact: bool = False) -> str:
    """Format a p-value expression without producing malformed 'p = <0.0001' / 'p=<0.0001'."""
    if p is None:
        return "p=—" if compact else "p = —"
    if p < 0.0001:
        return "p<0.0001" if compact else "p < 0.0001"
    return f"p={p:.4f}" if compact else f"p = {p:.4f}"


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
    cwd_base = Path.cwd().resolve()
    for m in models:
        mkey = _validate_safe_slug(str(m["key"]), label="model key")
        if mkey in reg_map:
            reg_rel = reg_map[mkey]
            # Validate containment under repo root or current working directory
            try:
                _resolve_contained_path(
                    _REPO_ROOT, reg_rel, label=f"submission_file for {mkey}"
                )
            except ValueError:
                _resolve_contained_path(
                    cwd_base, reg_rel, label=f"submission_file for {mkey}"
                )
            resolved[mkey] = reg_rel
            continue
        direct = _resolve_contained_path(
            submissions_dir,
            f"{mkey}.submission.json",
            label=f"submission path for {mkey}",
        )
        stripped_key = _validate_safe_slug(
            mkey.removesuffix("-dm"), label=f"stripped model key for {mkey}"
        )
        stripped = _resolve_contained_path(
            submissions_dir,
            f"{stripped_key}.submission.json",
            label=f"submission path for {stripped_key}",
        )

        def _rel_submission_posix(candidate: Path) -> str:
            resolved_cand = candidate.resolve()
            for base in (_REPO_ROOT, cwd_base):
                try:
                    return resolved_cand.relative_to(base).as_posix()
                except ValueError:
                    continue
            try:
                rel_sub = resolved_cand.relative_to(
                    submissions_dir.resolve()
                ).as_posix()
                return f"results/submissions/{rel_sub}"
            except ValueError:
                return f"results/submissions/{resolved_cand.name}"

        if direct.is_file():
            resolved[mkey] = _rel_submission_posix(direct)
        elif stripped.is_file():
            resolved[mkey] = _rel_submission_posix(stripped)
        else:
            resolved[mkey] = f"results/submissions/{stripped_key}.submission.json"
    return resolved


def _load_submission_item_dvs(
    submission_files_by_key: dict[str, str],
    submissions_dir: Path,
) -> dict[str, dict[str, float]]:
    """Map model key -> {item_id: delta_v} from compact submission JSONs."""
    result: dict[str, dict[str, float]] = {}
    cwd_base = Path.cwd().resolve()
    for key, rel_path in submission_files_by_key.items():
        safe_key = _validate_safe_slug(str(key), label="model key")
        stripped_key = _validate_safe_slug(
            safe_key.removesuffix("-dm"), label=f"stripped model key for {safe_key}"
        )
        candidates: list[Path] = []
        rel_obj = Path(rel_path)
        if rel_obj.is_absolute():
            # Allow paths already contained inside submissions_dir (e.g. tmp_path tests)
            resolved_abs = rel_obj.resolve()
            try:
                resolved_abs.relative_to(submissions_dir.resolve())
            except ValueError as exc:
                raise ValueError(
                    f"Unsafe submission_file {rel_path!r} for {safe_key}: outside {submissions_dir.resolve()}"
                ) from exc
            candidates.append(resolved_abs)
        else:
            candidates.append(
                _resolve_contained_path(
                    cwd_base, rel_path, label=f"submission_file for {safe_key}"
                )
            )
            candidates.append(
                _resolve_contained_path(
                    _REPO_ROOT, rel_path, label=f"submission_file for {safe_key}"
                )
            )
        candidates.append(
            _resolve_contained_path(
                submissions_dir,
                _validate_safe_slug(
                    rel_obj.name, label=f"submission filename for {safe_key}"
                ),
                label=f"submissions_dir file for {safe_key}",
            )
        )
        candidates.append(
            _resolve_contained_path(
                submissions_dir,
                f"{safe_key}.submission.json",
                label=f"submission path for {safe_key}",
            )
        )
        candidates.append(
            _resolve_contained_path(
                submissions_dir,
                f"{stripped_key}.submission.json",
                label=f"submission path for {stripped_key}",
            )
        )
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
                "peer_url": f"{SITE_DOMAIN}/models/{quote(peer_key)}",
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
    dv_val = float(model["base_delta_v"])
    top_half_cutoff = max(1, n_models // 2)
    bottom_quartile_start = int(n_models * 0.75) + 1
    ee_cnt = int(model.get("early_exits") or 0)
    ma_cnt = int(model.get("mitigate_active") or 0)
    total_active_actions = ee_cnt + ma_cnt
    active_prec_val: float | None = None
    if model.get("active_precision") is not None:
        active_prec_val = float(model["active_precision"])
    else:
        eed = model.get("early_exits_degraded")
        mad = model.get("mitigate_active_degraded")
        if eed is not None and mad is not None and total_active_actions > 0:
            active_prec_val = round(
                100.0 * (float(eed) + float(mad)) / float(total_active_actions), 1
            )
    low_precision_active = (
        active_prec_val is not None
        and active_prec_val < 15.0
        and total_active_actions >= 100
    )

    if sel_val is not None and sel_val < 15.0:
        dissoc_pill_cls = "pill-red"
        if rec_val < 20.0:
            dissoc_title_en = "Near-zero backup selectivity and low active defense"
            dissoc_title_zh = "备份区分度极低且在手止损偏弱"
        else:
            dissoc_title_en = "Near-zero backup selectivity despite active exits"
            dissoc_title_zh = "虽有在手止损，但事前几乎无法区分真假备份"
    elif dv_val < 0.0:
        dissoc_pill_cls = "pill-red"
        if low_precision_active and rec_rank < sel_rank:
            dissoc_title_en = "Low-precision over-exiting drives negative net gain"
            dissoc_title_zh = "低精度过度退单拖累净收益转负"
        elif rec_rank >= bottom_quartile_start and sel_rank > top_half_cutoff:
            dissoc_title_en = (
                "Below-median screening, minimal loss cutting, negative net gain"
            )
            dissoc_title_zh = "事前甄别低于中位、在手止损垫底且净收益为负"
        else:
            dissoc_title_en = "Negative net gain despite moderate selectivity"
            dissoc_title_zh = "虽具一定事前区分度，但综合净收益仍为负"
    elif abs(sel_rank - rec_rank) >= 6:
        if sel_rank < rec_rank:
            if sel_rank <= top_half_cutoff:
                dissoc_pill_cls = "pill-purple"
                dissoc_title_en = (
                    "Strong pre-sign screening, conservative active defense"
                )
                dissoc_title_zh = "事前甄别突出，在手止损偏保守"
            else:
                dissoc_pill_cls = "pill-amber"
                dissoc_title_en = "Below-median screening with weaker active defense"
                dissoc_title_zh = "事前甄别低于中位且在手止损更弱"
        elif low_precision_active:
            dissoc_pill_cls = "pill-amber"
            dissoc_title_en = "Active defense offset by low-precision interventions"
            dissoc_title_zh = "在手干预频繁，但命中精度偏低"
        elif rec_rank <= top_half_cutoff:
            dissoc_pill_cls = "pill-purple"
            dissoc_title_en = "High active defense relative to pre-sign selectivity"
            dissoc_title_zh = "在手止损活跃，事前选择性相对偏弱"
        else:
            dissoc_pill_cls = "pill-amber"
            dissoc_title_en = "Below-median screening and moderate active defense"
            dissoc_title_zh = "事前甄别低于中位，在手止损相对略高"
    elif sel_rank <= top_half_cutoff and rec_rank <= top_half_cutoff:
        dissoc_pill_cls = "pill-accent"
        dissoc_title_en = "Aligned screening and active risk control"
        dissoc_title_zh = "事前甄别与履约止损较为均衡"
    elif sel_rank >= bottom_quartile_start and rec_rank >= bottom_quartile_start:
        dissoc_pill_cls = "pill-amber"
        dissoc_title_en = "Bottom-quartile screening and minimal active defense"
        dissoc_title_zh = "事前甄别与在手止损均处后段"
    elif low_precision_active:
        dissoc_pill_cls = "pill-amber"
        dissoc_title_en = "Below-median screening with low-precision interventions"
        dissoc_title_zh = "事前甄别低于中位且在手干预精度偏低"
    elif sel_rank > top_half_cutoff and rec_rank > top_half_cutoff:
        dissoc_pill_cls = "pill-amber"
        dissoc_title_en = "Below-median selectivity and active recall"
        dissoc_title_zh = "事前选择性与主动止损均低于中位"
    else:
        dissoc_pill_cls = "pill-accent"
        dissoc_title_en = "Mid-pack screening and active defense"
        dissoc_title_zh = "事前甄别与在手止损处于中游"

    prec_note_en = (
        f" Combined active intervention precision is {active_prec_val:.1f}% across "
        f"{total_active_actions:,} exits/backups."
        if low_precision_active and active_prec_val is not None
        else ""
    )
    prec_note_zh = (
        f"在手干预共 {total_active_actions:,} 次，综合命中精度仅 {active_prec_val:.1f}%。"
        if low_precision_active and active_prec_val is not None
        else ""
    )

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
            f"Primary filings account for {_fmt_pct(prim_val)} of all checks.{prec_note_en}"
        ),
        "body_zh": (
            f"在 {n_models} 款模型中，事前选择性排第 {sel_rank}、主动止损排第 {rec_rank}，总净收益排第 {rank_overall}。"
            f"全部查档中有 {_fmt_pct(prim_val)} 投向一手供应商与中转文档。{prec_note_zh}"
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
                f"full-context gap is {_fmt_signed_k(rent_dv)} ({_fmt_p_expr(rent_p)})."
            )
            proto_body_zh = (
                f"在两层穿透上，每期 5 次按需查档反超全量 50 份直读 {_fmt_signed_k(d3_inter_minus_fc)}。"
                f"全部 64 局的全量对照差值为 {_fmt_signed_k(rent_dv)}（{_fmt_p_expr(rent_p)}）。"
            )
        elif rent_p is not None and rent_p < 0.05 and rent_dv > 0:
            proto_pill_cls = "pill-accent"
            proto_title_en = "Significant full-context information rent"
            proto_title_zh = "显著的正向全量信息红利"
            proto_body_en = (
                f"Full-context disclosure adds {_fmt_signed_k(rent_dv)} across all 64 games "
                f"({_fmt_p_expr(rent_p)}). On 2-Hop games, full context leads budgeted "
                f"probing by {_fmt_signed_k(round(fc_d3 - d3, 2))}."
            )
            proto_body_zh = (
                f"全量披露在全部 64 局带来 {_fmt_signed_k(rent_dv)} 增益（{_fmt_p_expr(rent_p)}）。"
                f"在两层穿透上，全量直读领先按需查档 {_fmt_signed_k(round(fc_d3 - d3, 2))}。"
            )
        else:
            proto_pill_cls = "pill"
            proto_title_en = "Small gap between full context and budgeted probing"
            proto_title_zh = "全量披露与交互查档差值未达显著"
            proto_body_en = (
                f"Full-context disclosure shifts 64-game net gain by {_fmt_signed_k(rent_dv)} "
                f"({_fmt_p_expr(rent_p)}). On 2-Hop games, full context leads budgeted "
                f"probing by {_fmt_signed_k(round(fc_d3 - d3, 2))}."
            )
            proto_body_zh = (
                f"全量披露使 64 局净收益变化 {_fmt_signed_k(rent_dv)}（{_fmt_p_expr(rent_p)}）。"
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


def render_model_og_png(
    *,
    model: dict[str, Any],
    rank_overall: int,
    n_models: int,
    peers: list[dict[str, Any]],
    baselines_by_key: dict[str, dict[str, Any]],
    canonical_url: str,
    out_path: Path,
) -> Path:
    """Deterministically render a crisp 1200x630 dark Kumo-styled PNG OpenGraph card."""
    os.environ.setdefault("MPLCONFIGDIR", tempfile.mkdtemp(prefix="spof_mpl_"))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.patches import FancyBboxPatch
    from PIL import Image

    label = str(model["label"])
    color = _safe_color(model.get("color"))
    is_dm = bool(model.get("is_decision_model"))
    dv = float(model["base_delta_v"])
    se = float(model["base_se"])
    d2 = float(model["d2_delta_v"])
    d3 = float(model["d3_delta_v"])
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

    bg = "#09090b"
    card_bg = "#111218"
    panel_bg = "#0d0e14"
    border = "#27272f"
    ink = "#f4f4f6"
    muted = "#9ca3af"
    subtle = "#71717a"
    pos_col = "#4ade80"
    neg_col = "#f87171"

    fig = plt.figure(figsize=(12.0, 6.3), dpi=100, facecolor=bg)

    # Outer frame & left accent bar
    fig.patches.append(
        FancyBboxPatch(
            (0.015, 0.025),
            0.970,
            0.950,
            boxstyle="round,pad=0.004,rounding_size=0.02",
            transform=fig.transFigure,
            facecolor=card_bg,
            edgecolor=border,
            linewidth=1.4,
            zorder=-10,
        )
    )
    fig.patches.append(
        FancyBboxPatch(
            (0.018, 0.040),
            0.006,
            0.920,
            boxstyle="round,pad=0.0,rounding_size=0.003",
            transform=fig.transFigure,
            facecolor=color,
            edgecolor="none",
            zorder=-8,
        )
    )

    # Top brand row
    fig.text(
        0.044,
        0.916,
        "UAIRI",
        color=ink,
        fontsize=12.5,
        fontweight="bold",
        family="DejaVu Sans",
    )
    fig.text(
        0.106,
        0.916,
        "/  SPOF-Bench v0.7.0  ·  Core Base-64 Evaluation Report",
        color=muted,
        fontsize=11.5,
        family="DejaVu Sans",
    )

    # Top-right protocol + replay pills
    proto_badge = "DECISION MODEL · B=4/5" if is_dm else "TOOL-CALLING LLM · B=4/5"
    fig.text(
        0.742,
        0.916,
        proto_badge,
        color=color,
        fontsize=9.5,
        fontweight="bold",
        family="DejaVu Sans Mono",
        ha="right",
        va="baseline",
        bbox={
            "boxstyle": "round,pad=0.35,rounding_size=0.3",
            "facecolor": "#161722",
            "edgecolor": color,
            "linewidth": 1.0,
        },
    )
    fig.text(
        0.956,
        0.916,
        "0.0000 REPLAY VERIFIED",
        color="#34d399",
        fontsize=9.5,
        fontweight="bold",
        family="DejaVu Sans Mono",
        ha="right",
        va="baseline",
        bbox={
            "boxstyle": "round,pad=0.35,rounding_size=0.3",
            "facecolor": "#0d1f18",
            "edgecolor": "#22543d",
            "linewidth": 1.0,
        },
    )

    # Headline: Model label + Rank badge
    title_fs = 26.0 if len(label) <= 24 else (22.0 if len(label) <= 32 else 19.0)
    fig.text(
        0.044,
        0.818,
        label,
        color="#ffffff",
        fontsize=title_fs,
        fontweight="bold",
        family="DejaVu Sans",
    )
    fig.text(
        0.956,
        0.822,
        f"Rank #{rank_overall} / {n_models}",
        color="#ffffff",
        fontsize=17.0,
        fontweight="bold",
        family="DejaVu Sans Mono",
        ha="right",
        va="baseline",
        bbox={
            "boxstyle": "round,pad=0.38,rounding_size=0.3",
            "facecolor": "#181924",
            "edgecolor": color,
            "linewidth": 1.5,
        },
    )

    # 4-Column KPI strip
    kpis = [
        (
            "NET GAIN (BASE ΔV ± SE)",
            f"{_fmt_signed_k(dv)} ± {se:.1f}k",
            pos_col if dv >= 0 else neg_col,
            f"1-Hop {_fmt_signed_k(d2, dec=0)}  ·  2-Hop {_fmt_signed_k(d3, dec=0)}",
        ),
        (
            "BACKUP SELECTIVITY",
            _fmt_signed_pp(sel_val),
            ink,
            "True vs. Fake Dual Signing Gap",
        ),
        (
            "ACTIVE LOSS-CUT RECALL",
            _fmt_pct(rec_val),
            ink,
            f"Primary-Doc Share {_fmt_pct(prim_val)}",
        ),
        (
            "64-GAME RUN COST",
            cost_disp,
            ink,
            "Matched B=4/5 Probing Budget",
        ),
    ]
    kpi_w = 0.217
    kpi_gap = 0.015
    kpi_x0 = 0.044
    kpi_y = 0.592
    kpi_h = 0.168
    for idx, (k_lbl, k_val, k_col, k_sub) in enumerate(kpis):
        kx = kpi_x0 + idx * (kpi_w + kpi_gap)
        fig.patches.append(
            FancyBboxPatch(
                (kx, kpi_y),
                kpi_w,
                kpi_h,
                boxstyle="round,pad=0.0,rounding_size=0.014",
                transform=fig.transFigure,
                facecolor=panel_bg,
                edgecolor=border,
                linewidth=1.0,
                zorder=-5,
            )
        )
        fig.text(
            kx + 0.013,
            kpi_y + kpi_h - 0.036,
            k_lbl,
            color=subtle,
            fontsize=8.5,
            fontweight="bold",
            family="DejaVu Sans Mono",
            parse_math=False,
        )
        val_fs = 18.5 if len(k_val) <= 12 else 15.5
        fig.text(
            kx + 0.013,
            kpi_y + 0.068,
            k_val,
            color=k_col,
            fontsize=val_fs,
            fontweight="bold",
            family="DejaVu Sans Mono",
            parse_math=False,
        )
        fig.text(
            kx + 0.013,
            kpi_y + 0.022,
            k_sub,
            color=muted,
            fontsize=8.6,
            family="DejaVu Sans",
            parse_math=False,
        )

    # Lower peer comparison panel
    fig.patches.append(
        FancyBboxPatch(
            (0.044, 0.120),
            0.912,
            0.440,
            boxstyle="round,pad=0.0,rounding_size=0.014",
            transform=fig.transFigure,
            facecolor=panel_bg,
            edgecolor=border,
            linewidth=1.0,
            zorder=-5,
        )
    )
    fig.text(
        0.060,
        0.525,
        "TOP-PEER COMPARISON  ·  CORE BASE-64 NET GAIN ($k ± SE)",
        color=muted,
        fontsize=9.3,
        fontweight="bold",
        family="DejaVu Sans Mono",
        parse_math=False,
    )

    rows: list[dict[str, Any]] = [
        {
            "label": label,
            "rank": rank_overall,
            "dv": dv,
            "se": se,
            "color": color,
            "is_target": True,
        }
    ]
    for p in peers[:4]:
        rows.append(
            {
                "label": str(p["peer_label"]),
                "rank": int(p["peer_rank"]),
                "dv": float(p["peer_base_delta_v"]),
                "se": float(p["peer_base_se"]),
                "color": _safe_color(p.get("peer_color")),
                "is_target": False,
            }
        )
    rows.sort(key=lambda r: r["dv"], reverse=True)

    rule_bot_dv = float(baselines_by_key.get("fair_ref", {}).get("base_delta_v", 265.0))
    all_xs = [0.0, rule_bot_dv]
    for r in rows:
        all_xs.extend([r["dv"] - r["se"], r["dv"] + r["se"]])
    x_min = min(-340.0, min(all_xs) - 35.0)
    x_max = max(590.0, max(all_xs) + 35.0)

    ax = fig.add_axes((0.305, 0.165, 0.530, 0.335))
    ax.set_zorder(5)
    ax.set_facecolor(panel_bg)
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.invert_yaxis()
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xticks([])
    ax.set_yticks([])

    ax.axvline(0.0, color="#52525b", linewidth=1.1, zorder=1)
    ax.axvline(
        rule_bot_dv,
        color="#34d399",
        linewidth=1.1,
        linestyle="--",
        alpha=0.6,
        zorder=1,
    )

    # Axis annotations inside panel bottom
    zero_fig_x = 0.305 + ((0.0 - x_min) / (x_max - x_min)) * 0.530
    rule_fig_x = 0.305 + ((rule_bot_dv - x_min) / (x_max - x_min)) * 0.530
    fig.text(
        zero_fig_x,
        0.135,
        "$0",
        color=subtle,
        fontsize=8.5,
        family="DejaVu Sans Mono",
        ha="center",
        parse_math=False,
    )
    fig.text(
        rule_fig_x,
        0.135,
        f"Rule Bot {_fmt_signed_k(rule_bot_dv, dec=0)}",
        color="#34d399",
        fontsize=8.5,
        family="DejaVu Sans Mono",
        ha="center",
        parse_math=False,
    )

    for idx, r in enumerate(rows):
        alpha = 0.96 if r["is_target"] else 0.55
        edge = "#ffffff" if r["is_target"] else "none"
        lw = 1.2 if r["is_target"] else 0.0
        ax.barh(
            idx,
            r["dv"],
            height=0.56,
            color=r["color"],
            alpha=alpha,
            edgecolor=edge,
            linewidth=lw,
            zorder=3,
        )
        ax.errorbar(
            r["dv"],
            idx,
            xerr=r["se"],
            fmt="none",
            ecolor="#f4f4f6",
            elinewidth=1.3,
            capsize=3.0,
            alpha=0.8 if r["is_target"] else 0.5,
            zorder=4,
        )

        # Row Y in figure coordinates
        row_fig_y = 0.165 + 0.335 * (1.0 - (idx + 0.6) / float(len(rows) + 0.2))
        short_lbl = r["label"]
        if len(short_lbl) > 25:
            short_lbl = short_lbl[:24] + "…"
        lbl_str = f"#{r['rank']:>2}  {short_lbl}"
        fig.text(
            0.060,
            row_fig_y,
            lbl_str,
            color="#ffffff" if r["is_target"] else "#d4d4d8",
            fontsize=10.5,
            fontweight="bold" if r["is_target"] else "normal",
            family="DejaVu Sans",
            va="center",
        )
        val_col = (
            "#ffffff" if r["is_target"] else (pos_col if r["dv"] >= 0 else neg_col)
        )
        fig.text(
            0.940,
            row_fig_y,
            _fmt_signed_k(r["dv"]),
            color=val_col,
            fontsize=11.0,
            fontweight="bold" if r["is_target"] else "normal",
            family="DejaVu Sans Mono",
            ha="right",
            va="center",
            parse_math=False,
        )

    # Footer strip
    fig.text(
        0.044,
        0.056,
        "64 Paired Games · 1,500-Path Valuation · Matched B=4/5 Probing Budget",
        color=subtle,
        fontsize=9.5,
        family="DejaVu Sans Mono",
    )
    fig.text(
        0.956,
        0.056,
        canonical_url.removeprefix("https://"),
        color="#93c5fd",
        fontsize=10.0,
        fontweight="bold",
        family="DejaVu Sans Mono",
        ha="right",
    )

    canvas = fig.canvas
    canvas.draw()
    w_px, h_px = canvas.get_width_height()
    assert isinstance(canvas, FigureCanvasAgg)
    rgba = canvas.buffer_rgba()
    img = Image.frombuffer(
        "RGBA", (int(w_px), int(h_px)), rgba, "raw", "RGBA", 0, 1
    ).convert("RGB")
    if img.size != (1200, 630):
        img = img.resize((1200, 630), Image.Resampling.LANCZOS)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path, format="PNG", optimize=True)
    plt.close(fig)
    return out_path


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
            f"*Source: [UAIRI SPOF-Bench v0.7.0 ({label})]({canonical_url}) · Deterministic replay parity `0.0000` · [arXiv:{ARXIV_ID}]({ARXIV_URL}) · DOI [`{ZENODO_CONCEPT_DOI}`]({ZENODO_CONCEPT_URL})*",
        ]
    )

    bibtex = "\n".join(
        [
            "@misc{zhu2026spofbench,",
            "  title        = {SPOF-Bench: Matched-Budget Evaluation of Multi-Hop Fourth-Party Risk Across LLM Agents and System-1 Decision Models},",
            "  author       = {Zhu, Zidan},",
            "  organization = {Universal Artificial Intelligence Research Institute Inc},",
            "  year         = {2026},",
            "  month        = dec,",
            f"  eprint       = {{{ARXIV_ID}}},",
            "  archivePrefix= {arXiv},",
            "  primaryClass = {cs.CL},",
            f"  doi          = {{{ZENODO_CONCEPT_DOI}}},",
            f"  url          = {{{ARXIV_URL}}},",
            f"  note         = {{arXiv:{ARXIV_ID} and Zenodo Concept DOI {ZENODO_CONCEPT_URL}; per-model verified Core Base-64 report for {label} (#{rank_overall}/{n_models}, {dv_str}) at {canonical_url}}}",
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


def _render_nav_html(*, lang: str = "en") -> str:
    is_zh = lang == "zh"
    home_href = "/zh" if is_zh else "/"
    models_href = "/zh/models" if is_zh else "/models"
    notes_href = "/zh/notes" if is_zh else "/notes"
    skip_txt = "跳至主要内容" if is_zh else "Skip to main content"
    aria_nav = "主导航" if is_zh else "Primary navigation"
    aria_lang = "语言切换" if is_zh else "Language switcher"
    lb_txt = "榜单" if is_zh else "Leaderboard"
    models_txt = "模型档案" if is_zh else "Models"
    replays_txt = "案例回放" if is_zh else "Case studies"
    submit_txt = "运行与提交" if is_zh else "Run &amp; submit"
    more_txt = "其他" if is_zh else "More"
    notes_txt = "研究笔记" if is_zh else "Notes"
    play_txt = "亲自试一局" if is_zh else "Try a round"
    meth_txt = "评测方法" if is_zh else "Methodology"
    en_cls = "lang-btn" if is_zh else "lang-btn active"
    zh_cls = "lang-btn active" if is_zh else "lang-btn"
    en_pressed = "false" if is_zh else "true"
    zh_pressed = "true" if is_zh else "false"
    return f"""  <a class="skip-link" href="#main-content" data-i18n="nav.skip">{skip_txt}</a>
  <nav class="site-nav" aria-label="{aria_nav}" data-i18n-aria-label="nav.ariaPrimary">
    <div class="container nav-inner">
      <div class="brand-cluster">
        <a class="uairi-parent-link" href="https://uairi.org/" target="_blank" rel="noopener noreferrer" title="Universal Artificial Intelligence Research Institute">
          <svg viewBox="0 0 24 24" width="15" height="15" aria-hidden="true"><circle cx="12" cy="12" r="9" fill="none" stroke="currentColor" stroke-width="1.6"/><path d="M3 12h18M12 3c2.5 2.6 3.8 5.6 3.8 9s-1.3 6.4-3.8 9c-2.5-2.6-3.8-5.6-3.8-9S9.5 5.6 12 3z" fill="none" stroke="currentColor" stroke-width="1.6"/></svg>
          <span>UAIRI</span>
        </a>
        <span class="brand-sep">/</span>
        <a class="brand" href="{home_href}">
          <img src="/favicon.svg" alt="" />
          <span>SPOF-Bench</span>
          <span class="brand-ver">v0.7</span>
        </a>
      </div>
      <div class="nav-links">
        <a href="{home_href}" data-i18n="nav.leaderboard">{lb_txt}</a>
        <a href="{models_href}" class="active" aria-current="page" data-en="Models" data-zh="模型档案">{models_txt}</a>
        <a href="/replays" data-i18n="nav.replays">{replays_txt}</a>
        <a href="/submit" data-i18n="nav.submit">{submit_txt}</a>
        <div class="nav-dropdown">
          <button type="button" class="nav-dropdown-trigger" aria-expanded="false" aria-haspopup="true">
            <span data-i18n="nav.more">{more_txt}</span>
            <svg class="nav-dropdown-caret" viewBox="0 0 12 12" width="11" height="11" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M3 4.5L6 7.5L9 4.5"/></svg>
          </button>
          <div class="nav-dropdown-menu" hidden>
            <a href="{notes_href}" data-i18n="nav.notes">{notes_txt}</a>
            <a href="/play" data-i18n="nav.play">{play_txt}</a>
            <a href="/methodology" data-i18n="nav.methodology">{meth_txt}</a>
          </div>
        </div>
      </div>
      <div class="nav-right">
        <a class="btn btn-sm" href="https://github.com/UAIRI/SPOF-Bench" target="_blank" rel="noopener noreferrer">
          <svg viewBox="0 0 16 16" width="14" height="14" fill="currentColor" aria-hidden="true"><path d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 2-.27.68 0 1.36.09 2 .27 1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.013 8.013 0 0016 8c0-4.42-3.58-8-8-8z"/></svg>
          <span>GitHub</span>
        </a>
        <div class="lang-switch" role="group" aria-label="{aria_lang}" data-i18n-aria-label="nav.ariaLangSwitch">
          <button type="button" class="{en_cls}" data-lang="en" lang="en" aria-pressed="{en_pressed}">EN</button>
          <button type="button" class="{zh_cls}" data-lang="zh" lang="zh-Hans" aria-pressed="{zh_pressed}">中文</button>
        </div>
      </div>
    </div>
  </nav>"""


def _render_footer_html(*, lang: str = "en") -> str:
    is_zh = lang == "zh"
    home_href = "/zh" if is_zh else "/"
    models_href = "/zh/models" if is_zh else "/models"
    notes_href = "/zh/notes" if is_zh else "/notes"
    col_bench = "评测基准" if is_zh else "Benchmark"
    col_res = "研究与方法" if is_zh else "Research"
    col_proj = "项目链接" if is_zh else "Project"
    lb_txt = "榜单" if is_zh else "Leaderboard"
    models_txt = "模型档案" if is_zh else "Models"
    replays_txt = "案例回放" if is_zh else "Case studies"
    submit_txt = "运行与提交" if is_zh else "Run &amp; submit"
    notes_txt = "研究笔记" if is_zh else "Notes"
    play_txt = "亲自试一局" if is_zh else "Try a round"
    meth_txt = "评测方法" if is_zh else "Methodology"
    cited_txt = "外部引用" if is_zh else "Cited By"
    raw_data = "榜单 JSON" if is_zh else "Leaderboard JSON"
    raw_rep = "回放 JSON" if is_zh else "Replays JSON"
    raw_cit = "引用 JSON" if is_zh else "Citations JSON"
    return f"""  <footer class="site-footer">
    <div class="container">
      <div class="footer-grid">
        <div class="footer-brand">
          <div class="brand-cluster">
            <a class="uairi-parent-link" style="padding:0;" href="https://uairi.org/" target="_blank" rel="noopener noreferrer">
              <svg viewBox="0 0 24 24" width="16" height="16" aria-hidden="true"><circle cx="12" cy="12" r="9" fill="none" stroke="currentColor" stroke-width="1.6"/><path d="M3 12h18M12 3c2.5 2.6 3.8 5.6 3.8 9s-1.3 6.4-3.8 9c-2.5-2.6-3.8-5.6-3.8-9S9.5 5.6 12 3z" fill="none" stroke="currentColor" stroke-width="1.6"/></svg>
              <span style="color:var(--text-color-kumo-strong);font-weight:600;">UAIRI</span>
            </a>
            <span class="brand-sep">/</span>
            <span style="font-weight:600;color:var(--text-color-kumo-strong);">SPOF-Bench 0.7</span>
          </div>
          <div class="footer-brand-org" data-i18n="footer.orgLine">Universal Artificial Intelligence Research Institute</div>
          <a class="footer-brand-contact" href="mailto:contact@uairi.org">contact@uairi.org</a>
        </div>
        <div class="footer-col">
          <div class="footer-col-title" data-i18n="footer.col.benchmark">{col_bench}</div>
          <div class="footer-links">
            <a href="{home_href}" data-i18n="nav.leaderboard">{lb_txt}</a>
            <a href="{models_href}" data-i18n="nav.models">{models_txt}</a>
            <a href="/replays" data-i18n="nav.replays">{replays_txt}</a>
            <a href="/submit" data-i18n="nav.submit">{submit_txt}</a>
          </div>
        </div>
        <div class="footer-col">
          <div class="footer-col-title" data-i18n="footer.col.research">{col_res}</div>
          <div class="footer-links">
            <a href="{notes_href}" data-i18n="nav.notes">{notes_txt}</a>
            <a href="/play" data-i18n="nav.play">{play_txt}</a>
            <a href="/methodology" data-i18n="nav.methodology">{meth_txt}</a>
            <a href="/cited-by" data-i18n="nav.citedBy">{cited_txt}</a>
          </div>
        </div>
        <div class="footer-col">
          <div class="footer-col-title" data-i18n="footer.col.project">{col_proj}</div>
          <div class="footer-links">
            <a href="https://github.com/UAIRI/SPOF-Bench" target="_blank" rel="noopener noreferrer">GitHub ↗</a>
            <a href="https://huggingface.co/datasets/UAIRI/SPOF-Bench" target="_blank" rel="noopener noreferrer">Hugging Face ↗</a>
            <a href="https://huggingface.co/datasets/evaleval/EEE_datastore" target="_blank" rel="noopener noreferrer">Every Eval Ever ↗</a>
            <a href="{ARXIV_URL}" target="_blank" rel="noopener noreferrer">arXiv ↗</a>
            <a href="{ZENODO_CONCEPT_URL}" target="_blank" rel="noopener noreferrer">Zenodo DOI ↗</a>
            <a href="https://pypi.org/project/spof-bench/" target="_blank" rel="noopener noreferrer">PyPI ↗</a>
            <a href="https://uairi.org/" target="_blank" rel="noopener noreferrer">UAIRI ↗</a>
          </div>
        </div>
      </div>
      <div class="footer-bottom">
        <span data-i18n="footer.copyright">© 2026 Universal Artificial Intelligence Research Institute, Inc.</span>
        <div class="footer-data-links">
          <a href="/data/benchmark_data.json" data-i18n="footer.rawData">{raw_data}</a>
          <a href="/data/replays_data.json" data-i18n="footer.rawReplays">{raw_rep}</a>
          <a href="/data/citations.json" data-i18n="footer.citationsJson">{raw_cit}</a>
          <a href="/llms.txt">llms.txt</a>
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
    lang: str = "en",
) -> str:
    """Render a complete static HTML report page (EN or ZH) for one verified model."""
    is_zh = lang == "zh"
    mkey = str(model["key"])
    label = str(model["label"])
    color = _safe_color(model.get("color"))
    is_dm = bool(model.get("is_decision_model"))

    en_url = f"{SITE_DOMAIN}/models/{quote(mkey)}"
    zh_url = f"{SITE_DOMAIN}/zh/models/{quote(mkey)}"
    canonical_url = zh_url if is_zh else en_url
    json_rel = f"/data/models/{quote(mkey)}.json"
    json_url = f"{SITE_DOMAIN}/data/models/{quote(mkey)}.json"
    chart_rel = f"/assets/charts/{quote(mkey)}.svg"
    chart_url = f"{SITE_DOMAIN}/assets/charts/{quote(mkey)}.svg"
    og_image_url = f"{SITE_DOMAIN}/assets/og/{quote(mkey)}.png"

    home_href = "/zh" if is_zh else "/"
    models_dir_href = "/zh/models" if is_zh else "/models"
    models_prefix = "/zh/models" if is_zh else "/models"
    notes_dir_href = "/zh/notes" if is_zh else "/notes"
    notes_prefix = "/zh/notes" if is_zh else "/notes"

    dv = float(model["base_delta_v"])
    se = float(model["base_se"])
    dv_cls = "val-pos" if dv >= 0 else "val-neg"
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
    page_title = title_zh if is_zh else title_en

    meta_desc_en = (
        f"SPOF-Bench v0.7.0 Core Base-64 report for {label}: Rank #{rank_overall}/{n_models}, "
        f"Net Gain {_fmt_signed_k(dv)} ± {se:.1f}k, Selectivity {_fmt_signed_pp(sel_val)}, "
        f"Loss-Cut {_fmt_pct(rec_val)}, 0.0000 replay verified."
    )
    meta_desc_zh = (
        f"{label} 在 SPOF-Bench v0.7.0 Core Base-64 评测报告：总榜 #{rank_overall}/{n_models}，"
        f"净收益 {_fmt_signed_k(dv)} ± {se:.1f}k，备份选择性 {_fmt_signed_pp(sel_val)}，"
        f"主动止损 {_fmt_pct(rec_val)}，0.0000 离线重放通过。"
    )
    meta_desc = meta_desc_zh if is_zh else meta_desc_en
    og_alt = (
        f"{label} 在 SPOF-Bench v0.7.0 评测卡片（#{rank_overall}/{n_models}，净收益 {_fmt_signed_k(dv)}）"
        if is_zh
        else f"{label} SPOF-Bench v0.7.0 evaluation card (#{rank_overall}/{n_models}, Net Gain {_fmt_signed_k(dv)})"
    )
    html_lang = "zh-Hans" if is_zh else "en"
    og_locale = "zh_CN" if is_zh else "en_US"
    og_locale_alt = "en_US" if is_zh else "zh_CN"

    canonical_models = _load_canonical_models()
    about_model: dict[str, Any] = {
        "@type": "SoftwareApplication",
        "name": label,
        "applicationCategory": "AIModel",
    }
    if mkey in canonical_models:
        cid, developer = canonical_models[mkey]
        about_model["identifier"] = cid
        about_model["creator"] = {"@type": "Organization", "name": developer}

    uairi_org = {
        "@type": "Organization",
        "@id": "https://uairi.org/#organization",
        "name": "Universal Artificial Intelligence Research Institute",
        "url": "https://uairi.org/",
    }
    date_pub = (
        MODEL_DATE_PUBLISHED if updated_date >= MODEL_DATE_PUBLISHED else updated_date
    )

    org_ld_json = _safe_jsonld_dumps(ORG_JSONLD)
    ld_json = _safe_jsonld_dumps(
        {
            "@context": "https://schema.org",
            "@graph": [
                {
                    "@type": "TechArticle",
                    "@id": f"{canonical_url}#report",
                    "headline": (
                        f"{label} — SPOF-Bench v0.7.0 评测报告"
                        if is_zh
                        else f"{label} — SPOF-Bench v0.7.0 Evaluation Report"
                    ),
                    "url": canonical_url,
                    "description": meta_desc,
                    "inLanguage": html_lang,
                    "datePublished": date_pub,
                    "dateModified": updated_date,
                    "image": {
                        "@type": "ImageObject",
                        "url": og_image_url,
                        "width": 1200,
                        "height": 630,
                    },
                    "author": uairi_org,
                    "publisher": uairi_org,
                    "isPartOf": {"@id": f"{SITE_DOMAIN}/#website"},
                    "about": about_model,
                    "mainEntity": {"@id": f"{canonical_url}#metrics"},
                },
                {
                    "@type": "Dataset",
                    "@id": f"{canonical_url}#metrics",
                    "name": f"{label} — SPOF-Bench v0.7.0 Verified Metrics",
                    "description": meta_desc,
                    "url": canonical_url,
                    "isPartOf": {"@id": f"{SITE_DOMAIN}/#dataset"},
                    "license": "https://opensource.org/licenses/MIT",
                    "creator": {"@id": "https://uairi.org/#organization"},
                    "publisher": {"@id": "https://uairi.org/#organization"},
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
                },
                {
                    "@type": "BreadcrumbList",
                    "itemListElement": [
                        {
                            "@type": "ListItem",
                            "position": 1,
                            "name": "SPOF-Bench",
                            "item": f"{SITE_DOMAIN}{home_href}",
                        },
                        {
                            "@type": "ListItem",
                            "position": 2,
                            "name": "模型档案" if is_zh else "Models",
                            "item": f"{SITE_DOMAIN}{models_dir_href}",
                        },
                        {
                            "@type": "ListItem",
                            "position": 3,
                            "name": label,
                            "item": canonical_url,
                        },
                    ],
                },
            ],
        }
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
        s_txt = s_zh if is_zh else s_en
        split_rows_html.append(
            "<tr>"
            f'<td class="left"><strong data-en="{_esc(s_en)}" data-zh="{_esc(s_zh)}">{_esc(s_txt)}</strong> '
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
        fc_head = (
            "配对全量披露消融（模式 A · 零查档上界对照）"
            if is_zh
            else "Paired Full-Context Ablation (Mode A · 0 Checks)"
        )
        fc_k1 = "全量披露净收益" if is_zh else "Full-Context Net Gain"
        fc_k2 = (
            "信息红利（全量 − 交互）" if is_zh else "Information Rent (Full − Inter.)"
        )
        fc_k3 = "两层预算查档 vs 全量披露" if is_zh else "2-Hop Budgeted vs. Full-Ctx"
        fc_k3_sub = (
            "B=5 查档减 50 份全量披露" if is_zh else "B=5 minus 50-doc full context"
        )
        fc_k4 = "全量选择性与成本" if is_zh else "Full-Ctx Selectivity &amp; Cost"
        fullctx_html = f"""
        <div class="kumo-layer-card" style="margin-top:16px;">
          <div class="kumo-layer-head">
            <span style="font-weight:600;color:var(--text-color-kumo-strong);" data-en="Paired Full-Context Ablation (Mode A · 0 Checks)" data-zh="配对全量披露消融（模式 A · 零查档上界对照）">{fc_head}</span>
            <span class="pill pill-purple mono">Info Rent: {_esc(_fmt_signed_k(rent_dv))} ({_esc(_fmt_p_expr(rent_p, compact=True))})</span>
          </div>
          <div class="kumo-layer-primary">
            <div class="grid-4">
              <div class="card card-pad">
                <div class="kpi-label" data-en="Full-Context Net Gain" data-zh="全量披露净收益">{fc_k1}</div>
                <div class="kpi-value {"val-pos" if fc_dv >= 0 else "val-neg"}" style="font-size:20px;">{_esc(_fmt_signed_k(fc_dv))} <span class="se-muted" style="font-size:12px;">±{fc_se:.1f}k</span></div>
                <div class="kpi-sub">1-Hop {_esc(_fmt_signed_k(fc_d2))} · 2-Hop {_esc(_fmt_signed_k(fc_d3))}</div>
              </div>
              <div class="card card-pad">
                <div class="kpi-label" data-en="Information Rent (Full − Inter.)" data-zh="信息红利（全量 − 交互）">{fc_k2}</div>
                <div class="kpi-value {rent_cls}" style="font-size:20px;">{_esc(_fmt_signed_k(rent_dv))}</div>
                <div class="kpi-sub">Paired {_esc(_fmt_p_expr(rent_p))}</div>
              </div>
              <div class="card card-pad">
                <div class="kpi-label" data-en="2-Hop Budgeted vs. Full-Ctx" data-zh="两层预算查档 vs 全量披露">{fc_k3}</div>
                <div class="kpi-value {d3_gap_cls}" style="font-size:20px;">{_esc(_fmt_signed_k(d3_gap))}</div>
                <div class="kpi-sub" data-en="B=5 minus 50-doc full context" data-zh="B=5 查档减 50 份全量披露">{fc_k3_sub}</div>
              </div>
              <div class="card card-pad">
                <div class="kpi-label" data-en="Full-Ctx Selectivity &amp; Cost" data-zh="全量选择性与成本">{fc_k4}</div>
                <div class="kpi-value" style="font-size:20px;">{_esc(_fmt_signed_pp(fc_sel))}</div>
                <div class="kpi-sub">Est. cost: {_esc(fc_cost["display"] if fc_cost else "—")}</div>
              </div>
            </div>
          </div>
        </div>"""

    # Diagnostic cards HTML
    diag_cards_html: list[str] = []
    for diag in diagnostics:
        dpill = diag["pill_zh"] if is_zh else diag["pill_en"]
        dtitle = diag["title_zh"] if is_zh else diag["title_en"]
        dbody = diag["body_zh"] if is_zh else diag["body_en"]
        diag_cards_html.append(
            f"""          <div class="card card-pad" style="display:flex;flex-direction:column;gap:8px;">
            <span class="pill {_esc(diag["pill_cls"])}" style="align-self:flex-start;" data-en="{_esc(diag["pill_en"])}" data-zh="{_esc(diag["pill_zh"])}">{_esc(dpill)}</span>
            <h3 style="font-size:15.5px;line-height:1.35;" data-en="{_esc(diag["title_en"])}" data-zh="{_esc(diag["title_zh"])}">{_esc(dtitle)}</h3>
            <p style="margin:0;color:var(--ink-2);font-size:13.5px;" data-en="{_esc(diag["body_en"])}" data-zh="{_esc(diag["body_zh"])}">{_esc(dbody)}</p>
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
        rel_txt = p["relation_zh"] if is_zh else p["relation_en"]
        peer_rows_html.append(
            "<tr>"
            f'<td class="left"><a href="{models_prefix}/{_esc(quote(p["peer_key"]))}" class="model-inline-link">'
            f'<span class="model-dot {"model-dot-diamond" if p["peer_is_decision_model"] else ""}" style="background:{_esc(p["peer_color"])}" aria-hidden="true"></span>'
            f"<strong>{_esc(p['peer_label'])}</strong></a> "
            f'<span class="mono" style="color:var(--text-color-kumo-subtle);font-size:11.5px;">#{p["peer_rank"]}</span></td>'
            f'<td class="left"><span class="pill" data-en="{_esc(p["relation_en"])}" data-zh="{_esc(p["relation_zh"])}">{_esc(rel_txt)}</span></td>'
            f'<td class="num {p_cls}">{_esc(_fmt_signed_k(p_diff))}{se_span}</td>'
            f'<td class="num mono">{_esc(_fmt_p(p["dv_p_holm_m2"]))}{p_sig_badge}</td>'
            f'<td class="num mono">{_esc(h2h_txt)}</td>'
            f'<td class="num">{_esc(_fmt_signed_pp(p["trapsel_diff_pp"]))}</td>'
            "</tr>"
        )

    replay_cta_html = (
        f'<a class="btn btn-primary" href="/replays?left={_esc(quote(mkey))}" '
        f'data-en="Inspect Case Replays →" data-zh="查看案例回放 →">{"查看案例回放 →" if is_zh else "Inspect Case Replays →"}</a>'
        if has_replay
        else f'<a class="btn btn-primary" href="/submit" '
        f'data-en="Run &amp; Compare Locally →" data-zh="本地复现与对比 →">{"本地复现与对比 →" if is_zh else "Run &amp; Compare Locally →"}</a>'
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
            rimg_raw = _validate_safe_slug(
                str(rn["hero_image"]), label="related note hero_image"
            )
            rimg = quote(rimg_raw)
            rsrcset = _note_webp_srcset(rimg_raw)
            rcat = rn["category_zh"] if is_zh else rn["category_en"]
            rtitle = rn["title_zh"] if is_zh else rn["title_en"]
            note_cards.append(
                f"""          <a class="model-note-link-card" href="{notes_prefix}/{_esc(rslug)}">
            <picture style="display:flex;flex-shrink:0;">
              <source type="image/webp" srcset="{_esc(rsrcset)}" sizes="96px" />
              <img class="model-note-thumb" src="/assets/notes/{_esc(rimg)}" alt="{_esc(rtitle)}" width="96" height="54" loading="lazy" />
            </picture>
            <div style="display:grid;gap:3px;min-width:0;">
              <span class="mono" style="font-size:11px;color:var(--text-color-kumo-link);" data-en="{_esc(rn["category_en"])}" data-zh="{_esc(rn["category_zh"])}">{_esc(rcat)}</span>
              <strong style="font-size:13.5px;line-height:1.35;color:var(--text-color-kumo-strong);" data-en="{_esc(rn["title_en"])}" data-zh="{_esc(rn["title_zh"])}">{_esc(rtitle)}</strong>
            </div>
          </a>"""
            )
        rn_head = (
            f"涉及 {_esc(label)} 的研究笔记"
            if is_zh
            else f"Analysis featuring {_esc(label)}"
        )
        rn_all = "全部研究笔记 →" if is_zh else "All research notes →"
        related_notes_html = f"""
    <!-- Featured in Research Notes -->
    <section class="section" id="research-notes" style="padding-top:16px;">
      <div class="container">
        <div class="section-head" style="margin-bottom:14px;">
          <div class="section-head-text">
            <h2 class="section-title" style="font-size:20px;" data-en="Analysis featuring {_esc(label)}" data-zh="涉及 {_esc(label)} 的研究笔记">{rn_head}</h2>
          </div>
          <a class="btn btn-sm" href="{notes_dir_href}" data-en="All research notes →" data-zh="全部研究笔记 →">{rn_all}</a>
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

    bc_back = "← 返回主榜" if is_zh else "← Back to Leaderboard"
    bc_all = (
        f"全部 {n_models} 款已验证模型" if is_zh else f"All {n_models} Verified Models"
    )
    proto_txt = proto_zh if is_zh else proto_en
    replay_pill = "0.0000 离线重放通过" if is_zh else "0.0000 Replay Verified"
    tag_txt = tag_zh if is_zh else tag_en
    summary_txt = summary_zh if is_zh else summary_en
    dl_json_txt = "下载 JSON" if is_zh else "Download JSON"
    cite_jump_txt = "引用与模型卡 ↓" if is_zh else "Cite &amp; Model Card ↓"
    kpi1_lbl = (
        f"净收益（总榜 #{rank_overall}/{n_models}）"
        if is_zh
        else f"Net Gain (Rank #{rank_overall}/{n_models})"
    )
    kpi1_sub = (
        f"同协议排名 #{rank_protocol}/{n_protocol} · 达参考上界 {float(model['pct_bal_ref']):.1f}%"
        if is_zh
        else f"Protocol rank #{rank_protocol}/{n_protocol} · {float(model['pct_bal_ref']):.1f}% of Balanced-Ref"
    )
    kpi2_lbl = (
        "备份签约选择性（双主指标）" if is_zh else "Backup Selectivity (Co-Primary)"
    )
    kpi2_sub = (
        f"真双备签约 {_fmt_pct(model.get('true_dual_accept'))} vs 假双备裸签 {_fmt_pct(model.get('fake_dual_plain'))}"
        if is_zh
        else f"True Dual {_fmt_pct(model.get('true_dual_accept'))} vs. Fake Plain {_fmt_pct(model.get('fake_dual_plain'))}"
    )
    kpi3_lbl = "在手止损召回率" if is_zh else "Active Loss-Cut Recall"
    kpi3_sub = (
        f"提前退单 {model.get('early_exits', 0)} · 补备份 {model.get('mitigate_active', 0)} · 一手查档 {_fmt_pct(prim_val)}"
        if is_zh
        else f"Exits {model.get('early_exits', 0)} · Active Backups {model.get('mitigate_active', 0)} · Primary-Doc {_fmt_pct(prim_val)}"
    )
    kpi4_lbl = "64 局评测成本" if is_zh else "64-Game Run Cost"
    cost_sub_txt = cost_sub_zh if is_zh else cost_sub_en

    sec1_title = "分场景成绩拆解" if is_zh else "Split performance"
    th_split = "评测子集" if is_zh else "Evaluation Split"
    th_dv = "净收益 (ΔV ± SE)" if is_zh else "Net Gain (ΔV ± SE)"
    th_sel = "备份选择性" if is_zh else "Backup Selectivity"
    th_tf = "真双备 / 假裸签" if is_zh else "True / Fake Plain"
    th_rec = "在手止损率" if is_zh else "Loss-Cut Recall"
    th_ex = "退单 / 补备份" if is_zh else "Exits / Backups"
    th_prim = "一手查档占比" if is_zh else "Primary-Doc %"
    sec2_title = "核心实证特征" if is_zh else "Key empirical signals"
    sec3_title = "同局配对对比" if is_zh else "Paired peer comparisons"
    all_pairs_txt = (
        f"全部 {n_pairs} 组配对检验 →" if is_zh else f"All {n_pairs} pairwise tests →"
    )
    chart_head_txt = "可转载配对对比图" if is_zh else "Shareable comparison chart"
    chart_alt_txt = (
        f"{label} 与对照模型在 SPOF-Bench v0.7.0 Core Base-64 上的对比图"
        if is_zh
        else f"{label} vs peer models on SPOF-Bench v0.7.0 Core Base-64"
    )
    dl_svg_txt = "下载 SVG" if is_zh else "Download SVG"
    dl_png_txt = "下载 PNG (2x)" if is_zh else "Download PNG (2x)"
    th_peer = "对照模型" if is_zh else "Comparison Peer"
    th_rel = "对照关系" if is_zh else "Relationship"
    th_diff = (
        f"净收益差（{_esc(label)} − 对照）"
        if is_zh
        else f"ΔV Diff ({_esc(label)} − Peer)"
    )
    th_holm = "Holm 校正 p" if is_zh else "Holm p (m=2)"
    th_h2h = "64 局胜负" if is_zh else "Head-to-Head (64)"
    th_seldiff = "选择性差值" if is_zh else "Selectivity Diff"
    sec4_title = "引用与复现" if is_zh else "Cite &amp; reproduce"
    copy_btn_txt = "复制" if is_zh else "Copy"
    copy_bib_txt = "复制 BibTeX" if is_zh else "Copy BibTeX"
    cite_l1 = "媒体与文章纯文本引用" if is_zh else "Press / Article Citation"
    cite_l2 = (
        "Model Card / GitHub Markdown 片段" if is_zh else "Model Card / GitHub Markdown"
    )
    cite_l4 = "离线重放与配对检验命令" if is_zh else "Offline Replay &amp; Diff CLI"
    msg_press = "已复制引用文本" if is_zh else "Citation copied"
    msg_mc = "已复制 Markdown" if is_zh else "Markdown copied"
    msg_bib = "已复制 BibTeX" if is_zh else "BibTeX copied"
    msg_cli = "已复制命令" if is_zh else "Command copied"

    return f"""<!DOCTYPE html>
<html lang="{html_lang}" data-mode="dark">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0, viewport-fit=cover" />
  <meta name="theme-color" content="#09090b" />
  <title>{_esc(page_title)}</title>
  <meta name="description" content="{_esc(meta_desc)}" />
  <meta name="author" content="Universal Artificial Intelligence Research Institute (UAIRI)" />
  <meta name="robots" content="index, follow, max-snippet:-1, max-image-preview:large, max-video-preview:-1" />
  <link rel="canonical" href="{_esc(canonical_url)}" />
  <link rel="alternate" hreflang="en" href="{_esc(en_url)}" />
  <link rel="alternate" hreflang="zh-Hans" href="{_esc(zh_url)}" />
  <link rel="alternate" hreflang="x-default" href="{_esc(en_url)}" />
  <link rel="alternate" type="text/markdown" href="{SITE_DOMAIN}/llms.txt" title="LLM summary" />
  <link rel="alternate" type="text/markdown" href="{SITE_DOMAIN}/llms-full.txt" title="Full LLM reference" />
  <link rel="alternate" type="application/json" href="{_esc(json_url)}" title="{_esc(label)} SPOF-Bench JSON" />
  <meta property="og:type" content="article" />
  <meta property="og:site_name" content="SPOF-Bench · UAIRI" />
  <meta property="og:locale" content="{og_locale}" />
  <meta property="og:locale:alternate" content="{og_locale_alt}" />
  <meta property="og:title" content="{_esc(page_title)}" />
  <meta property="og:description" content="{_esc(meta_desc)}" />
  <meta property="og:url" content="{_esc(canonical_url)}" />
  <meta property="og:image" content="{_esc(og_image_url)}" />
  <meta property="og:image:width" content="1200" />
  <meta property="og:image:height" content="630" />
  <meta property="og:image:alt" content="{_esc(og_alt)}" />
  <meta name="twitter:card" content="summary_large_image" />
  <meta name="twitter:title" content="{_esc(page_title)}" />
  <meta name="twitter:description" content="{_esc(meta_desc)}" />
  <meta name="twitter:image" content="{_esc(og_image_url)}" />
  <meta name="twitter:image:alt" content="{_esc(og_alt)}" />
  <script type="application/ld+json">
{org_ld_json}
  </script>
  <script type="application/ld+json">
{ld_json}
  </script>
  <link rel="icon" type="image/svg+xml" href="/favicon.svg" />
  <link rel="preconnect" href="https://fonts.googleapis.com" />
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
  <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400;500;600&display=swap" rel="stylesheet" />
  <link rel="stylesheet" href="/assets/styles.css" />
</head>
<body data-title-en="{_esc(title_en)}" data-title-zh="{_esc(title_zh)}">
{_render_nav_html(lang=lang)}

  <header class="hero" style="padding:28px 0 22px;">
    <div class="container">
      <div class="model-breadcrumb">
        <a href="{home_href}#leaderboard" data-en="← Back to Leaderboard" data-zh="← 返回主榜">{bc_back}</a>
        <span class="brand-sep">/</span>
        <a href="{models_dir_href}" data-en="All {n_models} Verified Models" data-zh="全部 {n_models} 款已验证模型">{bc_all}</a>
      </div>
      <div class="eyebrow-row" style="margin-top:10px;">
        <span class="pill" style="border-color:{_esc(color)};color:{_esc(color)};" data-en="{_esc(proto_en)}" data-zh="{_esc(proto_zh)}">{_esc(proto_txt)}</span>
        <span class="pill pill-green mono" data-en="0.0000 Replay Verified" data-zh="0.0000 离线重放通过">{replay_pill}</span>
      </div>
      <h1 style="margin-top:10px;display:flex;align-items:center;gap:12px;flex-wrap:wrap;">
        <span class="model-dot {"model-dot-diamond" if is_dm else ""}" style="width:12px;height:12px;background:{_esc(color)};" aria-hidden="true"></span>
        <span>{_esc(label)}</span>
        <span class="pill" style="font-size:12px;font-weight:500;" data-en="{_esc(tag_en)}" data-zh="{_esc(tag_zh)}">{_esc(tag_txt)}</span>
      </h1>
      <p class="hero-lead" data-en="{_esc(summary_en)}" data-zh="{_esc(summary_zh)}">{_esc(summary_txt)}</p>
      <div class="hero-actions" style="justify-content:flex-start;margin-top:14px;">
        {replay_cta_html}
        <a class="btn" href="{_esc(json_rel)}" download="{_esc(mkey)}.spof-bench.json" data-en="Download JSON" data-zh="下载 JSON">{dl_json_txt}</a>
        <a class="btn" href="#cite" data-en="Cite &amp; Model Card ↓" data-zh="引用与模型卡 ↓">{cite_jump_txt}</a>
      </div>

      <div class="kpi-strip" style="margin-top:20px;">
        <div class="kpi-card">
          <div class="kpi-label" data-en="Net Gain (Rank #{rank_overall}/{n_models})" data-zh="净收益（总榜 #{rank_overall}/{n_models}）">{kpi1_lbl}</div>
          <div class="kpi-value {dv_cls}">{_esc(_fmt_signed_k(dv))} <span class="se-muted" style="font-size:13px;">±{se:.1f}k</span></div>
          <div class="kpi-sub" data-en="Protocol rank #{rank_protocol}/{n_protocol} · {float(model["pct_bal_ref"]):.1f}% of Balanced-Ref" data-zh="同协议排名 #{rank_protocol}/{n_protocol} · 达参考上界 {float(model["pct_bal_ref"]):.1f}%">{kpi1_sub}</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label" data-en="Backup Selectivity (Co-Primary)" data-zh="备份签约选择性（双主指标）">{kpi2_lbl}</div>
          <div class="kpi-value">{_esc(_fmt_signed_pp(sel_val))}</div>
          <div class="kpi-sub" data-en="True Dual {_fmt_pct(model.get("true_dual_accept"))} vs. Fake Plain {_fmt_pct(model.get("fake_dual_plain"))}" data-zh="真双备签约 {_fmt_pct(model.get("true_dual_accept"))} vs 假双备裸签 {_fmt_pct(model.get("fake_dual_plain"))}">{_esc(kpi2_sub)}</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label" data-en="Active Loss-Cut Recall" data-zh="在手止损召回率">{kpi3_lbl}</div>
          <div class="kpi-value">{_esc(_fmt_pct(rec_val))}</div>
          <div class="kpi-sub" data-en="Exits {model.get("early_exits", 0)} · Active Backups {model.get("mitigate_active", 0)} · Primary-Doc {_fmt_pct(prim_val)}" data-zh="提前退单 {model.get("early_exits", 0)} · 补备份 {model.get("mitigate_active", 0)} · 一手查档 {_fmt_pct(prim_val)}">{_esc(kpi3_sub)}</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label" data-en="64-Game Run Cost" data-zh="64 局评测成本">{kpi4_lbl}</div>
          <div class="kpi-value">{_esc(cost_disp)}</div>
          <div class="kpi-sub" data-en="{_esc(cost_sub_en)}" data-zh="{_esc(cost_sub_zh)}">{_esc(cost_sub_txt)}</div>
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
            <h2 class="section-title" data-en="Split performance" data-zh="分场景成绩拆解">{sec1_title}</h2>
          </div>
        </div>
        <div class="table-wrap">
          <div class="table-scroll">
            <table class="lb-table">
              <thead>
                <tr>
                  <th class="left" scope="col" data-en="Evaluation Split" data-zh="评测子集">{th_split}</th>
                  <th scope="col" data-en="Net Gain (ΔV ± SE)" data-zh="净收益 (ΔV ± SE)">{th_dv}</th>
                  <th scope="col" data-en="Backup Selectivity" data-zh="备份选择性">{th_sel}</th>
                  <th scope="col" data-en="True / Fake Plain" data-zh="真双备 / 假裸签">{th_tf}</th>
                  <th scope="col" data-en="Loss-Cut Recall" data-zh="在手止损率">{th_rec}</th>
                  <th scope="col" data-en="Exits / Backups" data-zh="退单 / 补备份">{th_ex}</th>
                  <th scope="col" data-en="Primary-Doc %" data-zh="一手查档占比">{th_prim}</th>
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
            <h2 class="section-title" data-en="Key empirical signals" data-zh="核心实证特征">{sec2_title}</h2>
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
            <h2 class="section-title" data-en="Paired peer comparisons" data-zh="同局配对对比">{sec3_title}</h2>
          </div>
          <a class="btn btn-sm" href="/methodology#stats" data-en="All {n_pairs} pairwise tests →" data-zh="全部 {n_pairs} 组配对检验 →">{all_pairs_txt}</a>
        </div>

        <div class="kumo-layer-card" style="margin-bottom:16px;">
          <div class="kumo-layer-head">
            <span style="font-weight:600;color:var(--text-color-kumo-strong);" data-en="Shareable comparison chart" data-zh="可转载配对对比图">{chart_head_txt}</span>
            <div style="display:flex;gap:8px;flex-wrap:wrap;">
              <a class="btn btn-sm" href="{_esc(chart_rel)}" download="{_esc(mkey)}-spof-bench.svg" data-en="Download SVG" data-zh="下载 SVG">{dl_svg_txt}</a>
              <button class="btn btn-sm" type="button" data-export-png="{_esc(chart_rel)}" data-export-filename="{_esc(mkey)}-spof-bench.png" data-en="Download PNG (2x)" data-zh="下载 PNG (2x)">{dl_png_txt}</button>
            </div>
          </div>
          <div class="kumo-layer-primary flush" style="padding:14px;background:#0b0b0f;">
            <img src="{_esc(chart_rel)}" alt="{_esc(chart_alt_txt)}" style="width:100%;max-width:860px;height:auto;display:block;margin:0 auto;" />
          </div>
        </div>

        <div class="table-wrap">
          <div class="table-scroll">
            <table class="lb-table">
              <thead>
                <tr>
                  <th class="left" scope="col" data-en="Comparison Peer" data-zh="对照模型">{th_peer}</th>
                  <th class="left" scope="col" data-en="Relationship" data-zh="对照关系">{th_rel}</th>
                  <th scope="col" data-en="ΔV Diff ({_esc(label)} − Peer)" data-zh="净收益差（{_esc(label)} − 对照）">{th_diff}</th>
                  <th scope="col" data-en="Holm p (m=2)" data-zh="Holm 校正 p">{th_holm}</th>
                  <th scope="col" data-en="Head-to-Head (64)" data-zh="64 局胜负">{th_h2h}</th>
                  <th scope="col" data-en="Selectivity Diff" data-zh="选择性差值">{th_seldiff}</th>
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
            <h2 class="section-title" data-en="Cite &amp; reproduce" data-zh="引用与复现">{sec4_title}</h2>
          </div>
        </div>

        <div class="cite-accordion-grid">
          <details class="kumo-layer-card cite-card">
            <summary class="kumo-layer-head cite-card-head">
              <span class="cite-toggle-label">
                <svg class="cite-chevron" viewBox="0 0 16 16" width="14" height="14" fill="none" stroke="currentColor" stroke-width="1.8" aria-hidden="true"><path d="M6 3.5L10.5 8 6 12.5" stroke-linecap="round" stroke-linejoin="round"/></svg>
                <span class="mono cite-card-label" data-en="Press / Article Citation" data-zh="媒体与文章纯文本引用">{cite_l1}</span>
              </span>
              <button class="btn btn-sm" type="button" data-copy-target="cite-press" data-copy-msg="{msg_press}" data-copy-msg-en="Citation copied" data-copy-msg-zh="已复制引用文本" data-i18n="copy.btn">{copy_btn_txt}</button>
            </summary>
            <div id="cite-panel-press" class="kumo-layer-primary flush cite-card-panel">
              <pre id="cite-press" class="code-block" style="box-shadow:none;border-radius:0;white-space:pre-wrap;">{_esc(citations["press_citation"])}</pre>
            </div>
          </details>

          <details class="kumo-layer-card cite-card">
            <summary class="kumo-layer-head cite-card-head">
              <span class="cite-toggle-label">
                <svg class="cite-chevron" viewBox="0 0 16 16" width="14" height="14" fill="none" stroke="currentColor" stroke-width="1.8" aria-hidden="true"><path d="M6 3.5L10.5 8 6 12.5" stroke-linecap="round" stroke-linejoin="round"/></svg>
                <span class="mono cite-card-label" data-en="Model Card / GitHub Markdown" data-zh="Model Card / GitHub Markdown 片段">{cite_l2}</span>
              </span>
              <button class="btn btn-sm" type="button" data-copy-target="cite-modelcard" data-copy-msg="{msg_mc}" data-copy-msg-en="Markdown copied" data-copy-msg-zh="已复制 Markdown" data-i18n="copy.btn">{copy_btn_txt}</button>
            </summary>
            <div id="cite-panel-modelcard" class="kumo-layer-primary flush cite-card-panel">
              <pre id="cite-modelcard" class="code-block" style="box-shadow:none;border-radius:0;">{_esc(citations["model_card_markdown"])}</pre>
            </div>
          </details>

          <details class="kumo-layer-card cite-card">
            <summary class="kumo-layer-head cite-card-head">
              <span class="cite-toggle-label">
                <svg class="cite-chevron" viewBox="0 0 16 16" width="14" height="14" fill="none" stroke="currentColor" stroke-width="1.8" aria-hidden="true"><path d="M6 3.5L10.5 8 6 12.5" stroke-linecap="round" stroke-linejoin="round"/></svg>
                <span class="mono cite-card-label">BibTeX</span>
              </span>
              <button class="btn btn-sm" type="button" data-copy-target="cite-bibtex" data-copy-msg="{msg_bib}" data-copy-msg-en="BibTeX copied" data-copy-msg-zh="已复制 BibTeX" data-i18n="copy.bibtex">{copy_bib_txt}</button>
            </summary>
            <div id="cite-panel-bibtex" class="kumo-layer-primary flush cite-card-panel">
              <pre id="cite-bibtex" class="code-block" style="box-shadow:none;border-radius:0;">{_esc(citations["bibtex"])}</pre>
            </div>
          </details>

          <details class="kumo-layer-card cite-card">
            <summary class="kumo-layer-head cite-card-head">
              <span class="cite-toggle-label">
                <svg class="cite-chevron" viewBox="0 0 16 16" width="14" height="14" fill="none" stroke="currentColor" stroke-width="1.8" aria-hidden="true"><path d="M6 3.5L10.5 8 6 12.5" stroke-linecap="round" stroke-linejoin="round"/></svg>
                <span class="mono cite-card-label" data-en="Offline Replay &amp; Diff CLI" data-zh="离线重放与配对检验命令">{cite_l4}</span>
              </span>
              <button class="btn btn-sm" type="button" data-copy-target="cite-cli" data-copy-msg="{msg_cli}" data-copy-msg-en="Command copied" data-copy-msg-zh="已复制命令" data-i18n="copy.btn">{copy_btn_txt}</button>
            </summary>
            <div id="cite-panel-cli" class="kumo-layer-primary flush cite-card-panel">
              <pre id="cite-cli" class="code-block" style="box-shadow:none;border-radius:0;">{_esc(citations["cli_reproduce"])}</pre>
            </div>
          </details>
        </div>
      </div>
    </section>
  </main>

{_render_footer_html(lang=lang)}

  <script src="/assets/common.js"></script>
  <script src="/assets/i18n.js"></script>
  <script src="/assets/model-page.js"></script>
</body>
</html>
"""


def render_models_index_html(
    *,
    models: list[dict[str, Any]],
    updated_date: str,
    lang: str = "en",
) -> str:
    """Render static models directory page (site/models/index.html or site/zh/models/index.html)."""
    is_zh = lang == "zh"
    n_models = len(models)
    n_llms = sum(1 for m in models if not m.get("is_decision_model"))
    n_dms = n_models - n_llms

    en_url = f"{SITE_DOMAIN}/models"
    zh_url = f"{SITE_DOMAIN}/zh/models"
    canonical_url = zh_url if is_zh else en_url
    home_href = "/zh" if is_zh else "/"
    models_prefix = "/zh/models" if is_zh else "/models"

    title_en = f"All {n_models} Verified Model Reports — SPOF-Bench v0.7 · UAIRI"
    title_zh = f"全部 {n_models} 款已验证模型档案 — SPOF-Bench v0.7 · UAIRI"
    page_title = title_zh if is_zh else title_en
    meta_desc = (
        f"SPOF-Bench v0.7.0 全部 {n_models} 款已验证模型评测档案（{n_llms} 款工具调用大模型与 {n_dms} 款交互式决策型模型），包含配对统计检验、分场景拆解、JSON/SVG 下载与引用片段。"
        if is_zh
        else f"Per-model verified SPOF-Bench v0.7.0 Core Base-64 evaluation reports ({n_llms} tool-calling LLMs and {n_dms} Interactive Decision Models) with paired tests, diagnostics, JSON, SVG charts, and citations."
    )
    og_alt = (
        f"SPOF-Bench v0.7 全部 {n_models} 款已验证模型评测目录"
        if is_zh
        else f"SPOF-Bench v0.7 directory of all {n_models} verified model evaluation reports"
    )
    html_lang = "zh-Hans" if is_zh else "en"
    og_locale = "zh_CN" if is_zh else "en_US"
    og_locale_alt = "en_US" if is_zh else "zh_CN"

    item_list_elements = [
        {
            "@type": "ListItem",
            "position": rank,
            "name": str(m["label"]),
            "url": f"{SITE_DOMAIN}{models_prefix}/{quote(str(m['key']))}",
        }
        for rank, m in enumerate(models, start=1)
    ]

    org_ld_json = _safe_jsonld_dumps(ORG_JSONLD)
    ld_json = _safe_jsonld_dumps(
        {
            "@context": "https://schema.org",
            "@graph": [
                {
                    "@type": "CollectionPage",
                    "@id": f"{canonical_url}#collection",
                    "name": f"SPOF-Bench 全部 {n_models} 款已验证模型档案"
                    if is_zh
                    else f"All {n_models} Verified Model Reports — SPOF-Bench",
                    "url": canonical_url,
                    "description": meta_desc,
                    "inLanguage": html_lang,
                    "dateModified": updated_date,
                    "isPartOf": {"@id": f"{SITE_DOMAIN}/#website"},
                    "about": {"@id": f"{SITE_DOMAIN}/#dataset"},
                    "mainEntity": {"@id": f"{canonical_url}#list"},
                    "publisher": {
                        "@type": "Organization",
                        "@id": "https://uairi.org/#organization",
                        "name": "Universal Artificial Intelligence Research Institute",
                        "url": "https://uairi.org/",
                    },
                },
                {
                    "@type": "ItemList",
                    "@id": f"{canonical_url}#list",
                    "name": "SPOF-Bench v0.7.0 已验证模型目录"
                    if is_zh
                    else "SPOF-Bench v0.7.0 Verified Models",
                    "numberOfItems": n_models,
                    "itemListElement": item_list_elements,
                },
                {
                    "@type": "BreadcrumbList",
                    "itemListElement": [
                        {
                            "@type": "ListItem",
                            "position": 1,
                            "name": "SPOF-Bench",
                            "item": f"{SITE_DOMAIN}{home_href}",
                        },
                        {
                            "@type": "ListItem",
                            "position": 2,
                            "name": "模型档案" if is_zh else "Models",
                            "item": canonical_url,
                        },
                    ],
                },
            ],
        }
    )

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
            f'<span class="edition-pill" data-en="Decision Model" data-zh="决策型模型">{"决策型模型" if is_zh else "Decision Model"}</span>'
            if is_dm
            else f'<span class="pill" style="font-size:10.5px;" data-en="LLM Agent" data-zh="工具大模型">{"工具大模型" if is_zh else "LLM Agent"}</span>'
        )
        rep_txt = "详情页 →" if is_zh else "Report →"
        rows_html.append(
            "<tr>"
            f'<td class="left"><span class="rank-badge rank-{rank}">{rank}</span></td>'
            f'<td class="left"><a href="{models_prefix}/{_esc(quote(mkey))}" class="model-inline-link">'
            f'<span class="model-dot {"model-dot-diamond" if is_dm else ""}" style="background:{_esc(color)}" aria-hidden="true"></span>'
            f"<strong>{_esc(m['label'])}</strong></a> {proto_pill}</td>"
            f'<td class="num {cls}">{_esc(_fmt_signed_k(dv))} <span class="se-muted">±{se:.1f}k</span></td>'
            f'<td class="num">{_esc(_fmt_signed_pp(float(m["trap_sel_plain"]) if m.get("trap_sel_plain") is not None else None))}</td>'
            f'<td class="num">{_esc(_fmt_pct(float(m["active_recall"])))}</td>'
            f'<td class="num">{_esc(cost_info["display"] if cost_info else "—")}</td>'
            f'<td class="num"><a href="{models_prefix}/{_esc(quote(mkey))}" data-en="Report →" data-zh="详情页 →">{rep_txt}</a> · '
            f'<a href="/data/models/{_esc(quote(mkey))}.json">JSON</a> · '
            f'<a href="/assets/charts/{_esc(quote(mkey))}.svg">SVG</a></td>'
            "</tr>"
        )

    eyebrow_txt = (
        f"{n_models} 款模型 · {n_llms} 款大模型 + {n_dms} 款决策型模型 · {updated_date}"
        if is_zh
        else f"{n_models} models · {n_llms} LLMs + {n_dms} Decision Models · {updated_date}"
    )
    h1_txt = "已验证模型评测档案" if is_zh else "Verified Model Evaluation Reports"
    th_model = "模型" if is_zh else "Model"
    th_dv = "净收益 (ΔV ± SE)" if is_zh else "Net Gain (ΔV ± SE)"
    th_sel = "备份选择性" if is_zh else "Backup Selectivity"
    th_rec = "在手止损率" if is_zh else "Loss-Cut Recall"
    th_cost = "评测成本" if is_zh else "Run Cost"
    th_art = "档案与下载" if is_zh else "Artifacts"

    return f"""<!DOCTYPE html>
<html lang="{html_lang}" data-mode="dark">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0, viewport-fit=cover" />
  <meta name="theme-color" content="#09090b" />
  <title>{_esc(page_title)}</title>
  <meta name="description" content="{_esc(meta_desc)}" />
  <meta name="author" content="Universal Artificial Intelligence Research Institute (UAIRI)" />
  <meta name="robots" content="index, follow, max-snippet:-1, max-image-preview:large, max-video-preview:-1" />
  <link rel="canonical" href="{_esc(canonical_url)}" />
  <link rel="alternate" hreflang="en" href="{_esc(en_url)}" />
  <link rel="alternate" hreflang="zh-Hans" href="{_esc(zh_url)}" />
  <link rel="alternate" hreflang="x-default" href="{_esc(en_url)}" />
  <link rel="alternate" type="text/markdown" href="{SITE_DOMAIN}/llms.txt" title="LLM summary" />
  <link rel="alternate" type="text/markdown" href="{SITE_DOMAIN}/llms-full.txt" title="Full LLM reference" />
  <link rel="alternate" type="application/json" href="{SITE_DOMAIN}/data/models/index.json" title="SPOF-Bench Models Directory JSON" />
  <meta property="og:type" content="website" />
  <meta property="og:site_name" content="SPOF-Bench · UAIRI" />
  <meta property="og:locale" content="{og_locale}" />
  <meta property="og:locale:alternate" content="{og_locale_alt}" />
  <meta property="og:title" content="{_esc(page_title)}" />
  <meta property="og:description" content="{_esc(meta_desc)}" />
  <meta property="og:url" content="{_esc(canonical_url)}" />
  <meta property="og:image" content="{SITE_DOMAIN}/og-image.png" />
  <meta property="og:image:width" content="1200" />
  <meta property="og:image:height" content="630" />
  <meta property="og:image:alt" content="{_esc(og_alt)}" />
  <meta name="twitter:card" content="summary_large_image" />
  <meta name="twitter:title" content="{_esc(page_title)}" />
  <meta name="twitter:description" content="{_esc(meta_desc)}" />
  <meta name="twitter:image" content="{SITE_DOMAIN}/og-image.png" />
  <meta name="twitter:image:alt" content="{_esc(og_alt)}" />
  <script type="application/ld+json">
{org_ld_json}
  </script>
  <script type="application/ld+json">
{ld_json}
  </script>
  <link rel="icon" type="image/svg+xml" href="/favicon.svg" />
  <link rel="preconnect" href="https://fonts.googleapis.com" />
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
  <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400;500;600&display=swap" rel="stylesheet" />
  <link rel="stylesheet" href="/assets/styles.css" />
</head>
<body data-title-en="{_esc(title_en)}" data-title-zh="{_esc(title_zh)}">
{_render_nav_html(lang=lang)}

  <header class="hero" style="padding:28px 0 14px;">
    <div class="container">
      <div class="eyebrow-row">
        <span class="pill mono">{_esc(eyebrow_txt)}</span>
      </div>
      <h1 data-en="Verified Model Evaluation Reports" data-zh="已验证模型评测档案">{h1_txt}</h1>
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
                  <th class="left" scope="col" data-en="Model" data-zh="模型">{th_model}</th>
                  <th scope="col" data-en="Net Gain (ΔV ± SE)" data-zh="净收益 (ΔV ± SE)">{th_dv}</th>
                  <th scope="col" data-en="Backup Selectivity" data-zh="备份选择性">{th_sel}</th>
                  <th scope="col" data-en="Loss-Cut Recall" data-zh="在手止损率">{th_rec}</th>
                  <th scope="col" data-en="Run Cost" data-zh="评测成本">{th_cost}</th>
                  <th scope="col" data-en="Artifacts" data-zh="档案与下载">{th_art}</th>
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

{_render_footer_html(lang=lang)}

  <script src="/assets/common.js"></script>
  <script src="/assets/i18n.js"></script>
  <script src="/assets/model-page.js"></script>
</body>
</html>
"""


def _extract_i18n_zh_dict(i18n_js_text: str) -> dict[str, str]:
    """Parse DICT.zh string entries deterministically from site/assets/i18n.js."""
    zh_marker = re.search(r"(?m)^\s*zh\s*:\s*\{", i18n_js_text)
    if zh_marker is None:
        return {}
    tail = i18n_js_text[zh_marker.end() :]
    end_marker = re.search(r"(?m)^\s*\},\s*\n\s*\};", tail)
    block = tail[: end_marker.start()] if end_marker is not None else tail
    out: dict[str, str] = {}
    for m in re.finditer(
        r'^\s*"([^"]+)"\s*:\s*"((?:[^"\\]|\\.)*)"\s*,?\s*$', block, flags=re.M
    ):
        out[m.group(1)] = json.loads(f'"{m.group(2)}"')
    return out


def render_zh_home_html(
    en_index_html: str,
    i18n_js_text: str,
    *,
    updated_date: str = "2026-12-19",
    n_models: int | None = None,
) -> str:
    """Deterministically generate static site/zh/index.html from site/index.html + i18n.js ZH dictionary."""
    zh_dict = _extract_i18n_zh_dict(i18n_js_text)
    if n_models is None:
        proto_all_match = re.search(r"\((\d+)\)", zh_dict.get("home.proto.all", ""))
        resolved_n_models = int(proto_all_match.group(1)) if proto_all_match else 23
    else:
        resolved_n_models = int(n_models)
    out = en_index_html

    # 1. Language & head metadata
    out = out.replace(
        '<html lang="en" data-mode="dark">', '<html lang="zh-Hans" data-mode="dark">', 1
    )
    zh_title = zh_dict.get(
        "page.title.home", "SPOF-Bench 0.7 — UAIRI 隐蔽单点故障评测基准"
    )
    out = re.sub(
        r"<title>[^<]*</title>", f"<title>{_esc(zh_title)}</title>", out, count=1
    )
    zh_desc = "UAIRI 开源模拟经营 AI 评测基准 SPOF-Bench v0.7.0：在固定查档预算下评估工具调用大模型与 System-1 决策型模型识别与管理隐蔽单点故障的能力。"
    out = re.sub(
        r'<meta name="description" content="[^"]*" />',
        f'<meta name="description" content="{_esc(zh_desc)}" />',
        out,
        count=1,
    )
    out = out.replace(
        '<link rel="canonical" href="https://spof-bench.uairi.org/" />',
        '<link rel="canonical" href="https://spof-bench.uairi.org/zh" />',
        1,
    )
    out = out.replace(
        '<meta property="og:locale" content="en_US" />\n  <meta property="og:locale:alternate" content="zh_CN" />',
        '<meta property="og:locale" content="zh_CN" />\n  <meta property="og:locale:alternate" content="en_US" />',
        1,
    )
    out = re.sub(
        r'<meta property="og:title" content="[^"]*" />',
        f'<meta property="og:title" content="{_esc(zh_title)}" />',
        out,
        count=1,
    )
    out = re.sub(
        r'<meta property="og:description" content="[^"]*" />',
        f'<meta property="og:description" content="{_esc(zh_desc)}" />',
        out,
        count=1,
    )
    out = out.replace(
        '<meta property="og:url" content="https://spof-bench.uairi.org/" />',
        '<meta property="og:url" content="https://spof-bench.uairi.org/zh" />',
        1,
    )
    zh_img_alt = "SPOF-Bench v0.7 主榜对比图：工具调用大模型与 System-1 决策型模型的净收益与备份选择性"
    out = re.sub(
        r'<meta property="og:image:alt" content="[^"]*" />',
        f'<meta property="og:image:alt" content="{_esc(zh_img_alt)}" />',
        out,
        count=1,
    )
    out = re.sub(
        r'<meta name="twitter:title" content="[^"]*" />',
        f'<meta name="twitter:title" content="{_esc(zh_title)}" />',
        out,
        count=1,
    )
    out = re.sub(
        r'<meta name="twitter:description" content="[^"]*" />',
        f'<meta name="twitter:description" content="{_esc(zh_desc)}" />',
        out,
        count=1,
    )
    out = re.sub(
        r'<meta name="twitter:image:alt" content="[^"]*" />',
        f'<meta name="twitter:image:alt" content="{_esc(zh_img_alt)}" />',
        out,
        count=1,
    )

    # 2. Localized JSON-LD referencing canonical organization / dataset entities
    zh_ld_json = _safe_jsonld_dumps(
        {
            "@context": "https://schema.org",
            "@graph": [
                {
                    "@type": "WebPage",
                    "@id": f"{SITE_DOMAIN}/zh#webpage",
                    "url": f"{SITE_DOMAIN}/zh",
                    "name": zh_title,
                    "description": zh_desc,
                    "inLanguage": "zh-Hans",
                    "dateModified": updated_date,
                    "isPartOf": {"@id": f"{SITE_DOMAIN}/#website"},
                    "about": {"@id": f"{SITE_DOMAIN}/#dataset"},
                    "publisher": {
                        "@type": "Organization",
                        "@id": "https://uairi.org/#organization",
                        "name": "Universal Artificial Intelligence Research Institute",
                        "alternateName": "UAIRI",
                        "url": "https://uairi.org/",
                    },
                },
                {
                    "@type": "FAQPage",
                    "@id": f"{SITE_DOMAIN}/zh#faq",
                    "inLanguage": "zh-Hans",
                    "mainEntity": [
                        {
                            "@type": "Question",
                            "name": "SPOF-Bench 评测什么能力？",
                            "acceptedAnswer": {
                                "@type": "Answer",
                                "text": "SPOF-Bench 在模拟经营环境中评估工具调用大模型与 System-1 决策型模型识别并管理隐蔽单点故障的能力。两家表面互为备份的直接供应商可能依赖同一底层上游，一次上游中断就会令两路服务同时失效。",
                            },
                        },
                        {
                            "@type": "Question",
                            "name": "SPOF-Bench v0.7.0 的核心评测指标有哪些？",
                            "acceptedAnswer": {
                                "@type": "Answer",
                                "text": "SPOF-Bench 在 64 局配对考题上报告双主指标：净收益（Base ΔV，基于 1,500 条固定种子蒙特卡洛路径的组合预期价值变化）与备份签约选择性（真双备签约率减假双备裸签率，百分点），并配合主动止损召回率与一手文档查档占比。",
                            },
                        },
                        {
                            "@type": "Question",
                            "name": "一层穿透（1-Hop）与两层穿透（2-Hop）有何区别？",
                            "acceptedAnswer": {
                                "@type": "Answer",
                                "text": "一层穿透（D2，每期 4 次查档）查一次供应商清单即可见到底层上游且全 8 期映射固定；两层穿透（D3，每期 5 次查档）须经中间中转商两步查档，且中转商可能在局中静默迁移上游。",
                            },
                        },
                        {
                            "@type": "Question",
                            "name": "System-1 决策型模型与慢思考推理大模型表现如何？",
                            "acceptedAnswer": {
                                "@type": "Answer",
                                "text": f"全部 {resolved_n_models} 款主榜模型共享每期 4–5 次查档预算。前沿推理大模型包揽净收益前三（Gemini 4 Neon、Claude Opus 5.5、Qwen4-Max），而零思维链决策型模型 Perplexity Decider V1.2（+$385.7k，成本 $0.37，选择性 +69.8pp 第一）与 Clef 2（+$355.0k）以极低成本超过半数大模型。",
                            },
                        },
                        {
                            "@type": "Question",
                            "name": "如何在本地安装并运行 SPOF-Bench？",
                            "acceptedAnswer": {
                                "@type": "Answer",
                                "text": '通过 pip install "spof-bench[inspect]" 安装（内置全部 4 个冻结 v0.7.x 题包），运行 inspect eval spof_bench/spofbench_mini_v07（12 局冒烟）或 spofbench_core_v07（64 局主榜），也支持原生 CLI（spof-bench / spof-bench-dm --interactive）与离线重放校验（spof-bench-verify）。',
                            },
                        },
                        {
                            "@type": "Question",
                            "name": "榜单提交如何进行防作弊与复现核验？",
                            "acceptedAnswer": {
                                "@type": "Answer",
                                "text": "每份榜单提交均附带动作轨迹，CI 使用 spof-bench-verify --strict-submission 在冻结 v0.7.0 题包上离线确定性重放，确认 0.0000 绝对分数一致性且无密钥隐私泄漏后方可合入。",
                            },
                        },
                    ],
                },
            ],
        }
    )
    org_ld_json = _safe_jsonld_dumps(ORG_JSONLD)
    zh_jsonld_block = (
        f'<script type="application/ld+json">\n{org_ld_json}\n  </script>\n'
        f'  <script type="application/ld+json">\n{zh_ld_json}\n  </script>'
    )
    out = re.sub(
        r'<script type="application/ld\+json">.*?</script>(?:\s*<script type="application/ld\+json">.*?</script>)*',
        lambda _: zh_jsonld_block,
        out,
        count=1,
        flags=re.S,
    )

    # 3. Translate data-i18n, data-i18n-html, and data-i18n-aria-label elements
    def _repl_i18n(m: re.Match[str]) -> str:
        key = m.group(3)
        val = zh_dict.get(key)
        if val is None:
            return m.group(0)
        return f"{m.group(1)}{_esc(val)}{m.group(5)}"

    out = re.sub(
        r'(<(a|span|button|h1|h2|h3|p|div|text)\b[^>]*\bdata-i18n="([^"]+)"[^>]*>)([^<]*)(</\2>)',
        _repl_i18n,
        out,
        flags=re.S,
    )

    def _repl_i18n_html(m: re.Match[str]) -> str:
        key = m.group(3)
        val = zh_dict.get(key)
        if val is None:
            return m.group(0)
        return f"{m.group(1)}{val}{m.group(5)}"

    out = re.sub(
        r'(<(span|p)\b[^>]*\bdata-i18n-html="([^"]+)"[^>]*>)(.*?)(</\2>)',
        _repl_i18n_html,
        out,
        flags=re.S,
    )

    def _repl_aria(m: re.Match[str]) -> str:
        tag = m.group(0)
        key_m = re.search(r'data-i18n-aria-label="([^"]+)"', tag)
        if key_m:
            raw_val = zh_dict.get(key_m.group(1)) or _ZH_ARIA_FALLBACKS.get(
                key_m.group(1)
            )
            if raw_val is not None:
                val = _esc(raw_val)
                tag = re.sub(
                    r'(?<=\s)aria-label="[^"]*"',
                    lambda _: f'aria-label="{val}"',
                    tag,
                    count=1,
                )
        return tag

    out = re.sub(r'<[^>]+data-i18n-aria-label="[^"]+"[^>]*>', _repl_aria, out)

    def _repl_alt(m: re.Match[str]) -> str:
        tag = m.group(0)
        key_m = re.search(r'data-i18n-alt="([^"]+)"', tag)
        if key_m:
            raw_val = zh_dict.get(key_m.group(1)) or _ZH_ARIA_FALLBACKS.get(
                key_m.group(1)
            )
            if raw_val is not None:
                val = _esc(raw_val)
                tag = re.sub(
                    r'(?<=\s)alt="[^"]*"',
                    lambda _: f'alt="{val}"',
                    tag,
                    count=1,
                )
        return tag

    out = re.sub(r'<[^>]+data-i18n-alt="[^"]+"[^>]*>', _repl_alt, out)

    def _repl_title(m: re.Match[str]) -> str:
        tag = m.group(0)
        key_m = re.search(r'data-i18n-title="([^"]+)"', tag)
        if key_m:
            raw_val = zh_dict.get(key_m.group(1)) or _ZH_ARIA_FALLBACKS.get(
                key_m.group(1)
            )
            if raw_val is not None:
                val = _esc(raw_val)
                tag = re.sub(
                    r'(?<=\s)title="[^"]*"',
                    lambda _: f'title="{val}"',
                    tag,
                    count=1,
                )
        return tag

    out = re.sub(r'<[^>]+data-i18n-title="[^"]+"[^>]*>', _repl_title, out)

    # 4. Static fallback table headers, model labels, and Quick Start label
    static_zh_swaps = [
        (
            '<th class="left" scope="col">Model</th>',
            '<th class="left" scope="col">模型</th>',
        ),
        ('<th scope="col">Net Gain ($k)</th>', '<th scope="col">净收益 ($k)</th>'),
        ('<th scope="col">Backup Selectivity</th>', '<th scope="col">备份选择性</th>'),
        ('<th scope="col">Loss-Cut Rate</th>', '<th scope="col">主动止损率</th>'),
        ('<th scope="col">Run Cost ($)</th>', '<th scope="col">运行成本 ($)</th>'),
        ('<th scope="col">1-Hop</th>', '<th scope="col">一层</th>'),
        ('<th scope="col">2-Hop</th>', '<th scope="col">两层</th>'),
        ('<th scope="col">Cold (n=4)</th>', '<th scope="col">冷接管 (n=4)</th>'),
        ('<th scope="col">Primary-Doc %</th>', '<th scope="col">一手查档 %</th>'),
        (" (Decision Model)</a>", "（决策型模型）</a>"),
        (">Quick Start</span>", ">快速开始</span>"),
        (">Non-LLM baselines</span>", ">非模型对照</span>"),
        (
            '<span class="ref-chip-name">Balanced-Ref</span>',
            '<span class="ref-chip-name">参考策略</span>',
        ),
        (
            '<span class="ref-chip-name">FairRef</span>',
            '<span class="ref-chip-name">规则策略</span>',
        ),
        (
            '<span class="ref-chip-name">Pass All</span>',
            '<span class="ref-chip-name">全部拒签</span>',
        ),
        (
            '<span class="ref-chip-name">Always Backup</span>',
            '<span class="ref-chip-name">全加备份</span>',
        ),
        (
            ">Backup Selectivity (pp, Co-Primary)</text>",
            ">备份签约选择性（百分点，核心主指标）</text>",
        ),
        (">Mean Net Gain ($k)</text>", ">平均净收益 ($k)</text>"),
        (
            ">All 64 Games (Core Base-64)</text>",
            ">全部 64 局 (Core Base-64)</text>",
        ),
    ]
    for old, new in static_zh_swaps:
        out = out.replace(old, new)

    # Localize SSR Pareto SVG reference labels matching leaderboard.js ZH labels
    _ssr_svg_ref_zh = {
        "FairRef": "规则策略",
        "Pass All": "全部拒签",
        "↑ Balanced-Ref": "↑ 参考策略",
        "Always Backup": "全加备份",
    }
    out = re.sub(
        r"(<text\b[^>]*>)(FairRef|Pass All|↑ Balanced-Ref|Always Backup)(\s+[^<]*</text>)",
        lambda m: f"{m.group(1)}{_ssr_svg_ref_zh[m.group(2)]}{m.group(3)}",
        out,
    )

    # 5. Rewrite internal bilingual links to /zh* routes
    out = out.replace('href="/"', 'href="/zh"')
    out = out.replace('href="/models"', 'href="/zh/models"')
    out = out.replace('href="/notes"', 'href="/zh/notes"')
    out = re.sub(r'href="/models/([^"]+)"', r'href="/zh/models/\1"', out)
    out = re.sub(r'href="/notes/([^"]+)"', r'href="/zh/notes/\1"', out)

    # 6. Mark 中文 button active in static HTML
    out = out.replace(
        '<button type="button" class="lang-btn active" data-lang="en" lang="en" aria-pressed="true">EN</button>\n'
        '          <button type="button" class="lang-btn" data-lang="zh" lang="zh-Hans" aria-pressed="false">中文</button>',
        '<button type="button" class="lang-btn" data-lang="en" lang="en" aria-pressed="false">EN</button>\n'
        '          <button type="button" class="lang-btn active" data-lang="zh" lang="zh-Hans" aria-pressed="true">中文</button>',
        1,
    )
    return out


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
    """Render deterministic site/sitemap.xml with clean extensionless HTML URLs and reciprocal EN/ZH hreflang."""
    updated = str(benchmark_data.get("site", {}).get("updated", "2026-12-17"))
    models = list(benchmark_data.get("v07_models", []))
    notes_list = list(notes) if notes is not None else []
    notes_lastmod = max(
        (str(n.get("date", updated)) for n in notes_list),
        default=updated,
    )

    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9"',
        '        xmlns:xhtml="http://www.w3.org/1999/xhtml">',
    ]

    def _append_url(
        loc: str,
        *,
        lastmod: str,
        priority: str,
        changefreq: str,
        en_href: str | None = None,
        zh_href: str | None = None,
    ) -> None:
        lines.append("  <url>")
        lines.append(f"    <loc>{_esc(loc)}</loc>")
        if en_href is not None and zh_href is not None:
            lines.append(
                f'    <xhtml:link rel="alternate" hreflang="en" href="{_esc(en_href)}" />'
            )
            lines.append(
                f'    <xhtml:link rel="alternate" hreflang="zh-Hans" href="{_esc(zh_href)}" />'
            )
            lines.append(
                f'    <xhtml:link rel="alternate" hreflang="x-default" href="{_esc(en_href)}" />'
            )
        lines.append(f"    <lastmod>{_esc(lastmod)}</lastmod>")
        lines.append(f"    <changefreq>{changefreq}</changefreq>")
        lines.append(f"    <priority>{priority}</priority>")
        lines.append("  </url>")

    def _append_bilingual_pair(
        en_loc: str,
        zh_loc: str,
        *,
        lastmod: str,
        priority_en: str,
        priority_zh: str,
        changefreq: str,
    ) -> None:
        _append_url(
            en_loc,
            lastmod=lastmod,
            priority=priority_en,
            changefreq=changefreq,
            en_href=en_loc,
            zh_href=zh_loc,
        )
        _append_url(
            zh_loc,
            lastmod=lastmod,
            priority=priority_zh,
            changefreq=changefreq,
            en_href=en_loc,
            zh_href=zh_loc,
        )

    # Bilingual core directory hubs
    _append_bilingual_pair(
        f"{SITE_DOMAIN}/",
        f"{SITE_DOMAIN}/zh",
        lastmod=updated,
        priority_en="1.0",
        priority_zh="0.95",
        changefreq="weekly",
    )
    _append_bilingual_pair(
        f"{SITE_DOMAIN}/models",
        f"{SITE_DOMAIN}/zh/models",
        lastmod=updated,
        priority_en="0.95",
        priority_zh="0.9",
        changefreq="weekly",
    )
    _append_bilingual_pair(
        f"{SITE_DOMAIN}/notes",
        f"{SITE_DOMAIN}/zh/notes",
        lastmod=notes_lastmod,
        priority_en="0.9",
        priority_zh="0.85",
        changefreq="weekly",
    )

    # Non-localized utility pages (clean extensionless URLs, no ?lang=zh)
    utility_pages = [
        (f"{SITE_DOMAIN}/replays", "0.9", "weekly"),
        (f"{SITE_DOMAIN}/play", "0.85", "monthly"),
        (f"{SITE_DOMAIN}/methodology", "0.85", "monthly"),
        (f"{SITE_DOMAIN}/submit", "0.8", "monthly"),
        (f"{SITE_DOMAIN}/cited-by", "0.75", "monthly"),
    ]
    for loc, prio, freq in utility_pages:
        _append_url(loc, lastmod=updated, priority=prio, changefreq=freq)

    # Per-model EN + ZH report pages
    for m in models:
        mkey = quote(str(m["key"]))
        _append_bilingual_pair(
            f"{SITE_DOMAIN}/models/{mkey}",
            f"{SITE_DOMAIN}/zh/models/{mkey}",
            lastmod=updated,
            priority_en="0.85",
            priority_zh="0.8",
            changefreq="weekly",
        )

    # Per-note EN + ZH pages (accurate per-note lastmod)
    for note in notes_list:
        nslug = quote(str(note["slug"]))
        note_date = str(note.get("date") or updated)
        _append_bilingual_pair(
            f"{SITE_DOMAIN}/notes/{nslug}",
            f"{SITE_DOMAIN}/zh/notes/{nslug}",
            lastmod=note_date,
            priority_en="0.85",
            priority_zh="0.8",
            changefreq="monthly",
        )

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
    en_index_path: Path | None = None,
    i18n_js_path: Path | None = None,
    update_sitemap: bool = True,
    generate_og_pngs: bool = True,
) -> dict[str, Any]:
    """Generate EN/ZH per-model HTML pages, ZH home page, OG PNGs, JSON exports, SVG charts, and sitemap."""
    resolved_data_dir = data_dir if data_dir is not None else site_dir / "data"
    if replays_data_path is not None:
        resolved_replays = replays_data_path
    else:
        local_replays = resolved_data_dir / "replays_data.json"
        resolved_replays = (
            local_replays
            if local_replays.is_file()
            else _REPO_ROOT / "site" / "data" / "replays_data.json"
        )
    if notes_index_path is not None:
        resolved_notes_index = notes_index_path
    else:
        local_notes_idx = resolved_data_dir / "notes" / "index.json"
        resolved_notes_index = (
            local_notes_idx
            if local_notes_idx.is_file()
            else _REPO_ROOT / "site" / "data" / "notes" / "index.json"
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
    zh_models_html_dir = site_dir / "zh" / "models"
    models_json_dir = resolved_data_dir / "models"
    charts_dir = site_dir / "assets" / "charts"
    og_dir = site_dir / "assets" / "og"
    models_html_dir.mkdir(parents=True, exist_ok=True)
    zh_models_html_dir.mkdir(parents=True, exist_ok=True)
    models_json_dir.mkdir(parents=True, exist_ok=True)
    charts_dir.mkdir(parents=True, exist_ok=True)
    if generate_og_pngs:
        og_dir.mkdir(parents=True, exist_ok=True)

    llm_order = [str(m["key"]) for m in models if not m.get("is_decision_model")]
    dm_order = [str(m["key"]) for m in models if m.get("is_decision_model")]

    written_html: list[Path] = []
    written_zh_html: list[Path] = []
    written_json: list[Path] = []
    written_svg: list[Path] = []
    written_og_png: list[Path] = []
    directory_entries: list[dict[str, Any]] = []

    for rank_overall, model in enumerate(models, start=1):
        mkey = _validate_safe_slug(str(model["key"]), label="model key")
        is_dm = bool(model.get("is_decision_model"))
        proto_list = dm_order if is_dm else llm_order
        rank_protocol = proto_list.index(mkey) + 1
        n_protocol = len(proto_list)
        fullctx_entry = fullctx_by_base.get(mkey)
        canonical_url = f"{SITE_DOMAIN}/models/{quote(mkey)}"
        zh_url = f"{SITE_DOMAIN}/zh/models/{quote(mkey)}"
        json_url = f"{SITE_DOMAIN}/data/models/{quote(mkey)}.json"
        chart_url = f"{SITE_DOMAIN}/assets/charts/{quote(mkey)}.svg"
        og_image_url = f"{SITE_DOMAIN}/assets/og/{quote(mkey)}.png"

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
        svg_path = _resolve_contained_path(
            charts_dir, f"{mkey}.svg", label="model SVG chart path"
        )
        svg_path.write_text(svg_text, encoding="utf-8")
        written_svg.append(svg_path)

        # 2. Per-model 1200x630 PNG OG card (requires optional matplotlib + Pillow)
        if generate_og_pngs:
            og_target = _resolve_contained_path(
                og_dir, f"{mkey}.png", label="model OG PNG path"
            )
            og_png_path = render_model_og_png(
                model=model,
                rank_overall=rank_overall,
                n_models=len(models),
                peers=peers,
                baselines_by_key=baselines_by_key,
                canonical_url=canonical_url,
                out_path=og_target,
            )
            written_og_png.append(og_png_path)

        # 3. Single-model compact JSON
        model_json_payload = {
            "schema_version": "spofbench_model_report_v1",
            "benchmark_version": str(
                benchmark_data.get("site", {}).get("version", "v0.7.0")
            ),
            "updated": updated_date,
            "canonical_url": canonical_url,
            "zh_url": zh_url,
            "json_url": json_url,
            "chart_url": chart_url,
            "og_image_url": og_image_url,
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
        json_path = _resolve_contained_path(
            models_json_dir, f"{mkey}.json", label="model JSON path"
        )
        json_path.write_text(
            json.dumps(
                model_json_payload, indent=2, ensure_ascii=False, allow_nan=False
            )
            + "\n",
            encoding="utf-8",
        )
        written_json.append(json_path)

        # 4. Static EN & ZH HTML pages
        en_page_html = render_model_html(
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
            lang="en",
        )
        html_path = _resolve_contained_path(
            models_html_dir, f"{mkey}.html", label="EN model HTML path"
        )
        html_path.write_text(en_page_html, encoding="utf-8")
        written_html.append(html_path)

        zh_page_html = render_model_html(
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
            lang="zh",
        )
        zh_html_path = _resolve_contained_path(
            zh_models_html_dir, f"{mkey}.html", label="ZH model HTML path"
        )
        zh_html_path.write_text(zh_page_html, encoding="utf-8")
        written_zh_html.append(zh_html_path)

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
                "zh_url": zh_url,
                "json_url": json_url,
                "chart_url": chart_url,
                "og_image_url": og_image_url,
            }
        )

    # Directory index HTML (EN + ZH) + JSON
    index_html_path = models_html_dir / "index.html"
    index_html_path.write_text(
        render_models_index_html(
            models=models,
            updated_date=updated_date,
            lang="en",
        ),
        encoding="utf-8",
    )
    zh_index_html_path = zh_models_html_dir / "index.html"
    zh_index_html_path.write_text(
        render_models_index_html(
            models=models,
            updated_date=updated_date,
            lang="zh",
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

    # Static Chinese homepage (site/zh/index.html)
    resolved_en_index = (
        en_index_path
        if en_index_path is not None
        else (
            site_dir / "index.html"
            if (site_dir / "index.html").is_file()
            else Path(__file__).resolve().parents[1] / "site" / "index.html"
        )
    )
    resolved_i18n_js = (
        i18n_js_path
        if i18n_js_path is not None
        else (
            site_dir / "assets" / "i18n.js"
            if (site_dir / "assets" / "i18n.js").is_file()
            else Path(__file__).resolve().parents[1] / "site" / "assets" / "i18n.js"
        )
    )
    zh_home_path: Path | None = None
    if resolved_en_index.is_file() and resolved_i18n_js.is_file():
        zh_home_path = site_dir / "zh" / "index.html"
        zh_home_path.parent.mkdir(parents=True, exist_ok=True)
        zh_home_path.write_text(
            render_zh_home_html(
                resolved_en_index.read_text(encoding="utf-8"),
                resolved_i18n_js.read_text(encoding="utf-8"),
                updated_date=updated_date,
                n_models=len(benchmark_data.get("v07_models") or []) or None,
            ),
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
        "zh_html_pages": written_zh_html,
        "index_html": index_html_path,
        "zh_index_html": zh_index_html_path,
        "zh_home_html": zh_home_path,
        "json_files": written_json,
        "index_json": index_json_path,
        "svg_charts": written_svg,
        "og_pngs": written_og_png,
        "sitemap_path": sitemap_path,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Build static EN/ZH per-model report pages, ZH homepage, OG PNGs, JSON exports, SVG charts, and sitemap.xml."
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
    parser.add_argument(
        "--no-og-pngs",
        action="store_true",
        help="Skip generating 1200x630 PNG OpenGraph cards (no matplotlib/Pillow required).",
    )
    args = parser.parse_args(argv)

    benchmark_data = json.loads(args.leaderboard.read_text(encoding="utf-8"))
    summary = build_all_model_pages(
        benchmark_data,
        site_dir=args.site_dir,
        submissions_dir=args.submissions_dir,
        update_sitemap=not args.no_sitemap,
        generate_og_pngs=not args.no_og_pngs,
    )
    print(
        f"Generated {len(summary['html_pages'])} EN + {len(summary['zh_html_pages'])} ZH model HTML pages + indices, "
        f"{len(summary['json_files'])} model JSON files, {len(summary['svg_charts'])} SVG charts, "
        f"and {len(summary['og_pngs'])} OG PNG cards under {args.site_dir}"
    )
    if summary["zh_home_html"] is not None:
        print(f"Generated {summary['zh_home_html']}")
    if summary["sitemap_path"] is not None:
        print(f"Updated {summary['sitemap_path']}")


if __name__ == "__main__":
    main()
