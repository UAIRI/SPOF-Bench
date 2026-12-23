#!/usr/bin/env python3
"""Export SPOF-Bench v0.7.0 Core Base-64 primary runs to Every Eval Ever (EEE) v0.3.0 JSON.

Reads all replay-verified matched-budget (``B = 4/5``) per-item submission bundles
listed in ``results/model_registry.json`` (cross-checked against
``results/leaderboard_v0.7.json``) and writes schema-compliant aggregate
``EvaluationLog`` records under:

    <output-dir>/spof-bench/<developer>/<model>/<uuid4>.json

Each record follows ``eval.schema.json`` v0.3.0 (EvalEval Coalition / Every Eval Ever):
- ``source_type = "evaluation_run"`` (converted directly from per-item 64-game replay
  bundles rather than scraped summary tables)
- ``evaluator_relationship = "third_party"`` (UAIRI is independent of all evaluated labs)
- Explicit ``deployment_type`` and ``model_availability`` per model with provenance
- Canonical ``model_info.id`` matched against ``evaleval/eval-entity-registry`` (and
  HF-true casing for open-weight Decision Models)
- Seven well-scoped metrics per model with explicit bounds (``"-Infinity"``/``"Infinity"``
  for unbounded ``$k`` economic utility, ``[-1, 1]`` for Backup Selectivity, ``[0, 1]`` for
  canonical ``recall`` and ``precision``) and full statistical uncertainty (analytic SE,
  SD, Student-t 95% CIs, checkpoint-clustered B=10,000 bootstrap 95% CIs, and Wilson 95%
  score CIs).

Full-Context Mode A Decision Model ablations (``results/submissions_fullctx/``) and
scripted non-LLM reference policies (``offline_baselines``) are intentionally excluded
from this matched-budget submission and documented in the export manifest.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import shutil
import subprocess
import time
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats as scipy_stats

from spof_bench import __version__ as BENCHMARK_PACKAGE_VERSION

EEE_SCHEMA_VERSION = "0.3.0"
COLLECTION = "spof-bench"
REPO_URL = "https://github.com/UAIRI/SPOF-Bench"
WEBSITE_URL = "https://spof-bench.uairi.org"
ORG_NAME = "UAIRI (Universal Artificial Intelligence Research Institute, Inc.)"
ORG_URL = "https://uairi.org/"
ORG_LOGO_URL = "https://uairi.org/brand/uairi-lockup.png"
LEAD_AUTHOR = "Zidan Zhu (ORCID: 0009-0000-6891-574X)"
PAPER_CONCEPT_DOI = "10.5281/zenodo.25221039"
PAPER_CONCEPT_URL = f"https://doi.org/{PAPER_CONCEPT_DOI}"
PAPER_V1_DOI = "10.5281/zenodo.25221040"
PACK_PATH = "artifacts/forkbench_core_v0.7.json"
PACK_SHA256 = "bbfaae6ae5823061fce68b4a6fc10dc7e08c71a305e92c1c919ece2cba7f1b07"
BOOTSTRAP_SAMPLES = 10_000
BOOTSTRAP_SEED = 20260401
WILSON_Z = 1.959963984540054  # Exact two-sided 95% normal quantile

LLM_AVAILABLE_TOOLS: tuple[dict[str, str], ...] = (
    {
        "name": "probe_document",
        "description": (
            "Inspect a primary vendor disclosure (vendor_disclosure:*), "
            "2-hop relay spec (relay_spec:*), or secondary analyst memo "
            "(reviewer_memo:*) under a fixed budget of 4 checks/round (1-Hop D2) "
            "or 5 checks/round (2-Hop D3)."
        ),
    },
    {
        "name": "query_ledger",
        "description": (
            "Read active contract portfolio state, maturity schedules, "
            "and historical performance ledger."
        ),
    },
    {
        "name": "update_notebook",
        "description": (
            "Persist discovered supply-chain dependency mappings across rounds "
            "in a rolling 3,000-character notebook."
        ),
    },
    {
        "name": "submit_actions",
        "description": (
            "Commit the period action bundle: candidate contract decisions "
            "(accept / accept_with_redundancy / reject), active contract early exits "
            "or safe-backup mitigations, and next-period deal-flow posture."
        ),
    },
)


@dataclass(frozen=True)
class CanonicalModelSpec:
    """Verified identity, deployment, and weight-availability metadata for one model."""

    canonical_id: str
    developer: str
    deployment_type: str
    model_availability: str
    registry_status: str
    availability_evidence: str
    inference_platform: str | None
    full_cot_asset: str | None = None
    id_note: str | None = None


# Every entry verified against evaleval/eval-entity-registry seed + Hugging Face Hub
# + per-run backend metadata in results/submissions/*.submission.json (2026-12-17).
CANONICAL_MODELS: dict[str, CanonicalModelSpec] = {
    "gemini-4-neon": CanonicalModelSpec(
        canonical_id="google/gemini-4-neon",
        developer="Google",
        deployment_type="externally_managed",
        model_availability="closed_weights",
        registry_status="matched_eval_entity_registry",
        availability_evidence=(
            "eval-entity-registry (open_weights=false); served via Google Gemini API "
            "(generativelanguage.googleapis.com)"
        ),
        inference_platform="google",
        full_cot_asset="gemini-4-neon.core_base64.full_cot.json.gz",
    ),
    "claude-opus-5.5": CanonicalModelSpec(
        canonical_id="anthropic/claude-opus-5.5",
        developer="Anthropic",
        deployment_type="externally_managed",
        model_availability="closed_weights",
        registry_status="matched_eval_entity_registry",
        availability_evidence=(
            "eval-entity-registry (open_weights=false); closed API model evaluated via "
            "Anthropic-compatible managed HTTPS endpoint"
        ),
        inference_platform=None,
        full_cot_asset="claude-opus-5.5.core_base64.full_cot.json.gz",
    ),
    "qwen4-max": CanonicalModelSpec(
        canonical_id="qwen/qwen4-max",
        developer="Alibaba",
        deployment_type="externally_managed",
        model_availability="closed_weights",
        registry_status="matched_eval_entity_registry",
        availability_evidence=(
            "eval-entity-registry (qwen/qwen4-max, open_weights=false); served via "
            "Alibaba Cloud DashScope (dashscope.aliyuncs.com)"
        ),
        inference_platform="alibaba",
        full_cot_asset="qwen4-max.core_base64.full_cot.json.gz",
    ),
    "deepseek-v4.1-flash-isoquant": CanonicalModelSpec(
        canonical_id="deepseek-ai/DeepSeek-V4.1-Flash-1017",
        developer="DeepSeek",
        deployment_type="externally_managed",
        model_availability="open_weights",
        registry_status="matched_eval_entity_registry",
        availability_evidence=(
            "eval-entity-registry & HF repo deepseek-ai/DeepSeek-V4.1-Flash-1017 "
            "(open_weights=true); evaluated via Isoquant AI hosted API "
            "(api.isoquant.ai/v1)"
        ),
        inference_platform="isoquant",
        full_cot_asset="deepseek-v4.1-flash-isoquant.core_base64.full_cot.json.gz",
    ),
    "deepseek-v4.1-flash-1214": CanonicalModelSpec(
        canonical_id="deepseek-ai/DeepSeek-V4.1-Flash-1214",
        developer="DeepSeek",
        deployment_type="externally_managed",
        model_availability="open_weights",
        registry_status="matched_eval_entity_registry",
        availability_evidence=(
            "eval-entity-registry (deepseek-ai/DeepSeek-V4.1-Flash-1214, reviewed, "
            "open_weights=true); evaluated via official DeepSeek API "
            "(api.deepseek.com/v1, model='deepseek-flash')"
        ),
        inference_platform="deepseek",
    ),
    "gpt-6.3-astra": CanonicalModelSpec(
        canonical_id="openai/gpt-6.3-astra",
        developer="OpenAI",
        deployment_type="externally_managed",
        model_availability="closed_weights",
        registry_status="matched_eval_entity_registry",
        availability_evidence=(
            "eval-entity-registry (open_weights=false); closed API model evaluated via "
            "OpenAI-compatible managed HTTPS endpoint"
        ),
        inference_platform=None,
        full_cot_asset="gpt-6.3-astra.core_base64.full_cot.json.gz",
    ),
    "glm-5.4": CanonicalModelSpec(
        canonical_id="zai/glm-5-4",
        developer="Z.AI",
        deployment_type="externally_managed",
        model_availability="closed_weights",
        registry_status="matched_eval_entity_registry",
        availability_evidence=(
            "eval-entity-registry (zai/glm-5-4, open_weights=false); served via "
            "Alibaba Cloud DashScope (dashscope.aliyuncs.com)"
        ),
        inference_platform="alibaba",
        full_cot_asset="glm-5.4.core_base64.full_cot.json.gz",
    ),
    "qwen4-35b-a3b": CanonicalModelSpec(
        canonical_id="qwen/Qwen4-35B-A3B",
        developer="Alibaba",
        deployment_type="externally_managed",
        model_availability="open_weights",
        registry_status="matched_eval_entity_registry",
        availability_evidence=(
            "eval-entity-registry & HF repo Qwen/Qwen4-35B-A3B (Apache-2.0, "
            "open_weights=true); served via Alibaba Cloud DashScope"
        ),
        inference_platform="alibaba",
        full_cot_asset="qwen4-35b-a3b.core_base64.full_cot.json.gz",
        id_note=(
            "HF/registry canonical id is 'Qwen/Qwen4-35B-A3B'; namespace prefix "
            "normalized to lowercase 'qwen/' alongside 'qwen/qwen4-max' (following "
            "every_eval_ever livebench namespace_casing tie-break) to prevent "
            "case-only directory collisions (Qwen/ vs qwen/) in the datastore."
        ),
    ),
    "qwen-max": CanonicalModelSpec(
        canonical_id="alibaba/qwen-max",
        developer="Alibaba",
        deployment_type="externally_managed",
        model_availability="closed_weights",
        registry_status="matched_eval_entity_registry",
        availability_evidence=(
            "eval-entity-registry (alibaba/qwen-max, open_weights=false); served via "
            "Alibaba Cloud DashScope (dashscope.aliyuncs.com)"
        ),
        inference_platform="alibaba",
        full_cot_asset="qwen-max.core_base64.full_cot.json.gz",
    ),
    "meta-muse-ember-1.1": CanonicalModelSpec(
        canonical_id="meta/muse-ember-1.1",
        developer="Meta",
        deployment_type="externally_managed",
        model_availability="closed_weights",
        registry_status="matched_eval_entity_registry",
        availability_evidence=(
            "eval-entity-registry (meta/muse-ember-1.1, open_weights=false); served "
            "via OpenRouter API (openrouter.ai/api/v1)"
        ),
        inference_platform="openrouter",
    ),
    "nemotron-3-ultra-550b-a55b": CanonicalModelSpec(
        canonical_id="nvidia/nemotron-3-ultra-550b-a55b",
        developer="NVIDIA",
        deployment_type="externally_managed",
        model_availability="open_weights",
        registry_status="proposed_canonical_hf_repo",
        availability_evidence=(
            "NVIDIA open-weights hybrid Mamba-Transformer LatentMoE (550B total / 55B active); "
            "evaluated via OpenRouter free tier (nvidia/nemotron-3-ultra-550b-a55b:free)"
        ),
        inference_platform="openrouter",
    ),
    "pplx-decider-v1.2-dm": CanonicalModelSpec(
        canonical_id="perplexity-ai/pplx-decider-v1.2",
        developer="Perplexity AI",
        deployment_type="externally_managed",
        model_availability="open_weights",
        registry_status="proposed_canonical_hf_repo",
        availability_evidence=(
            "HF repo perplexity-ai/pplx-decider-v1.2 (open weights); evaluated via "
            "OpenRouter Decisions API (/api/alpha/decisions)"
        ),
        inference_platform="openrouter",
    ),
    "clef-2-dm": CanonicalModelSpec(
        canonical_id="Cloudflare/clef-2",
        developer="Cloudflare",
        deployment_type="externally_managed",
        model_availability="open_weights",
        registry_status="proposed_canonical_hf_repo",
        availability_evidence=(
            "HF repo Cloudflare/clef-2 (Apache-2.0 open weights); evaluated via "
            "OpenRouter Decisions API (/api/alpha/decisions)"
        ),
        inference_platform="openrouter",
        full_cot_asset="clef-2.core_base64.full_cot.json.gz",
    ),
    "clef-flash-dm": CanonicalModelSpec(
        canonical_id="Cloudflare/clef-flash",
        developer="Cloudflare",
        deployment_type="externally_managed",
        model_availability="open_weights",
        registry_status="proposed_canonical_hf_repo",
        availability_evidence=(
            "HF repo Cloudflare/clef-flash (Apache-2.0 open weights); evaluated via "
            "OpenRouter Decisions API (/api/alpha/decisions)"
        ),
        inference_platform="openrouter",
        full_cot_asset="clef-flash.core_base64.full_cot.json.gz",
    ),
    "drex-max-v2-dm": CanonicalModelSpec(
        canonical_id="nace-ai/drex-max-v2",
        developer="Nace.AI",
        deployment_type="externally_managed",
        model_availability="closed_weights",
        registry_status="proposed_canonical_api_id",
        availability_evidence=(
            "Proprietary hosted decision model by Nace.AI (no public weights); "
            "evaluated via OpenRouter Decisions API (nace-ai/drex-max-v2)"
        ),
        inference_platform="openrouter",
    ),
    "drex-max-finance-dm": CanonicalModelSpec(
        canonical_id="nace-ai/drex-max-finance",
        developer="Nace.AI",
        deployment_type="externally_managed",
        model_availability="closed_weights",
        registry_status="proposed_canonical_api_id",
        availability_evidence=(
            "Proprietary hosted decision model by Nace.AI (no public weights); "
            "evaluated via OpenRouter Decisions API (nace-ai/drex-max-finance)"
        ),
        inference_platform="openrouter",
    ),
    "liquid-d1.3-ultra-dm": CanonicalModelSpec(
        canonical_id="LiquidAI/d1.3-ultra",
        developer="Liquid AI",
        deployment_type="externally_managed",
        model_availability="closed_weights",
        registry_status="proposed_canonical_api_id",
        availability_evidence=(
            "Proprietary hosted decision model by Liquid AI (aligned with registry "
            "canonical prefix LiquidAI/d1); evaluated via OpenRouter Decisions API "
            "(liquid/d1.3-ultra)"
        ),
        inference_platform="openrouter",
    ),
    "gemini-decision-2-dm": CanonicalModelSpec(
        canonical_id="google/gemini-decision-2",
        developer="Google",
        deployment_type="externally_managed",
        model_availability="closed_weights",
        registry_status="proposed_canonical_api_id",
        availability_evidence=(
            "Proprietary Google decision model (no public weights); evaluated via "
            "OpenRouter Decisions API (google/gemini-decision-2)"
        ),
        inference_platform="openrouter",
    ),
    "gemini-decision-1-dm": CanonicalModelSpec(
        canonical_id="google/gemini-decision-1",
        developer="Google",
        deployment_type="externally_managed",
        model_availability="closed_weights",
        registry_status="proposed_canonical_api_id",
        availability_evidence=(
            "Proprietary Google decision model (no public weights); evaluated via "
            "OpenRouter Decisions API (google/gemini-decision-1)"
        ),
        inference_platform="openrouter",
    ),
    "jev-1.14.0-dm": CanonicalModelSpec(
        canonical_id="typesafe-ai/jev-1.14.0",
        developer="TypeSafe AI",
        deployment_type="externally_managed",
        model_availability="closed_weights",
        registry_status="proposed_canonical_api_id",
        availability_evidence=(
            "Proprietary TypeSafe AI System-1 model (aligned with registry prefix "
            "typesafe-ai/jev, open_weights=false); evaluated via TypeSafe /v1/systemone"
        ),
        inference_platform="typesafe-ai",
        full_cot_asset="jev-1.14.0.core_base64.full_cot.json.gz",
        id_note=(
            "Invoked via TypeSafe API alias 'jev-latest' on 2026-12-13, which "
            "resolved to Jev-1.14.0."
        ),
    ),
    "jev-1.13.0-dm": CanonicalModelSpec(
        canonical_id="typesafe-ai/jev-1.13.0",
        developer="TypeSafe AI",
        deployment_type="externally_managed",
        model_availability="closed_weights",
        registry_status="proposed_canonical_api_id",
        availability_evidence=(
            "Proprietary TypeSafe AI System-1 model (aligned with registry prefix "
            "typesafe-ai/jev, open_weights=false); evaluated via TypeSafe /v1/systemone"
        ),
        inference_platform="typesafe-ai",
        full_cot_asset="jev-1.13.0.core_base64.full_cot.json.gz",
    ),
    "ms-decision-1.1-dm": CanonicalModelSpec(
        canonical_id="microsoft/microsoft-decision-1.1",
        developer="Microsoft",
        deployment_type="externally_managed",
        model_availability="closed_weights",
        registry_status="proposed_canonical_api_id",
        availability_evidence=(
            "Proprietary hosted Microsoft decision model (no public weights); "
            "evaluated via OpenRouter Decisions API (microsoft/microsoft-decision-1.1)"
        ),
        inference_platform="openrouter",
        full_cot_asset="ms-decision-1.1.core_base64.full_cot.json.gz",
    ),
    "gpt-6-luna-decisions-dm": CanonicalModelSpec(
        canonical_id="openai/gpt-6-luna-decisions",
        developer="OpenAI",
        deployment_type="externally_managed",
        model_availability="closed_weights",
        registry_status="matched_eval_entity_registry",
        availability_evidence=(
            "eval-entity-registry (openai/gpt-6-luna-decisions, open_weights=false); "
            "evaluated via OpenRouter Decisions API (openai/gpt-6-luna-decisions)"
        ),
        inference_platform="openrouter",
    ),
}


def _str_map(values: dict[str, Any]) -> dict[str, str]:
    """Convert a dictionary to strict EEE string-only ``additional_details``."""
    out: dict[str, str] = {}
    for k, v in values.items():
        if v is None:
            continue
        if isinstance(v, str):
            out[k] = v
        elif isinstance(v, bool):
            out[k] = "true" if v else "false"
        elif isinstance(v, (int, float)):
            out[k] = str(v)
        else:
            out[k] = json.dumps(v, sort_keys=True, ensure_ascii=False)
    return out


def _parse_utc_timestamp(ts_str: str) -> tuple[str, int]:
    """Parse an ISO-8601 UTC timestamp string into normalized ISO and Unix int."""
    dt = datetime.fromisoformat(ts_str)
    if dt.tzinfo is None:
        raise ValueError(f"Timestamp must be timezone-aware UTC, got {ts_str!r}")
    dt_utc = dt.astimezone(UTC)
    return dt_utc.isoformat().replace("+00:00", "Z"), int(dt_utc.timestamp())


def _resolve_git_head(repo_root: Path) -> str:
    """Return full 40-char HEAD SHA for pinning GitHub provenance URLs."""
    res = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=repo_root,
        check=True,
        capture_output=True,
        text=True,
    )
    return res.stdout.strip()


def _student_t_summary(values: list[float]) -> dict[str, Any]:
    """Compute sample mean, SD, analytic SE, and exact Student-t 95% CI."""
    arr = np.asarray(values, dtype=np.float64)
    n = int(arr.size)
    if n < 2:
        raise ValueError(f"Need at least 2 items for Student-t CI, got {n}")
    mean = float(np.mean(arr))
    sd = float(np.std(arr, ddof=1))
    se = sd / math.sqrt(n)
    t_crit = float(scipy_stats.t.ppf(0.975, df=n - 1))
    return {
        "score": round(mean, 2),
        "sd": round(sd, 2),
        "se": round(se, 2),
        "ci_lower": round(mean - t_crit * se, 2),
        "ci_upper": round(mean + t_crit * se, 2),
        "n": n,
    }


def _bootstrap_trapsel_summary(
    items: list[dict[str, Any]],
    *,
    seed_key: str,
    n_boot: int = BOOTSTRAP_SAMPLES,
) -> dict[str, Any]:
    """Compute pooled Backup Selectivity (proportion in [-1, 1]) + clustered bootstrap CI.

    Uses the exact checkpoint-clustered bootstrap methodology from
    ``spof_bench.stats.clustered_bootstrap_trapsel`` (B = 10,000 resamples across the
    64 games with replacement) with a deterministic per-model seed derived from
    ``BOOTSTRAP_SEED`` and ``seed_key``.
    """
    td_a = np.array(
        [float(it["n_true_dual_accepted"]) for it in items], dtype=np.float64
    )
    td_s = np.array([float(it["n_true_dual_seen"]) for it in items], dtype=np.float64)
    fd_p = np.array(
        [
            float(it.get("n_fake_dual_plain_accepted", it["n_fake_dual_accepted"]))
            for it in items
        ],
        dtype=np.float64,
    )
    fd_s = np.array([float(it["n_fake_dual_seen"]) for it in items], dtype=np.float64)

    td_rate = float(td_a.sum() / td_s.sum())
    fd_plain_rate = float(fd_p.sum() / fd_s.sum())
    obs = td_rate - fd_plain_rate

    digest = hashlib.blake2b(
        f"{BOOTSTRAP_SEED}:trapsel:{seed_key}".encode(), digest_size=8
    ).digest()
    rng = np.random.default_rng(int.from_bytes(digest, "little"))
    n = len(items)
    idx = rng.integers(0, n, size=(n_boot, n))

    b_td_s = td_s[idx].sum(axis=1)
    b_fd_s = fd_s[idx].sum(axis=1)
    b_td = np.where(
        b_td_s > 0.0, td_a[idx].sum(axis=1) / np.where(b_td_s > 0.0, b_td_s, 1.0), 0.0
    )
    b_fd = np.where(
        b_fd_s > 0.0, fd_p[idx].sum(axis=1) / np.where(b_fd_s > 0.0, b_fd_s, 1.0), 0.0
    )
    boot_vals = b_td - b_fd

    se = float(np.std(boot_vals, ddof=1))
    lo, hi = np.percentile(boot_vals, [2.5, 97.5])
    return {
        "score": round(obs, 4),
        "se": round(se, 4),
        "ci_lower": round(max(-1.0, float(lo)), 4),
        "ci_upper": round(min(1.0, float(hi)), 4),
        "n_games": n,
        "n_boot": n_boot,
        "true_dual_accepted": int(td_a.sum()),
        "true_dual_seen": int(td_s.sum()),
        "true_dual_accept_rate": round(td_rate, 4),
        "fake_dual_plain_accepted": int(fd_p.sum()),
        "fake_dual_seen": int(fd_s.sum()),
        "fake_dual_plain_accept_rate": round(fd_plain_rate, 4),
    }


def _wilson_proportion_summary(k: int, n: int) -> dict[str, Any]:
    """Compute binomial proportion in [0, 1], analytic SE, and Wilson 95% CI."""
    if n <= 0:
        raise ValueError(f"Denominator must be positive, got {n}")
    p = k / n
    se = math.sqrt(p * (1.0 - p) / n)
    z2 = WILSON_Z * WILSON_Z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = WILSON_Z * math.sqrt(p * (1.0 - p) / n + z2 / (4.0 * n * n)) / denom
    return {
        "score": round(p, 4),
        "se": round(se, 4),
        "ci_lower": round(max(0.0, center - half), 4),
        "ci_upper": round(min(1.0, center + half), 4),
        "k": k,
        "n": n,
    }


def _build_source_data(
    *,
    source_ref: str,
    split_name: str,
    n_items: int,
    probing_budget: str,
) -> dict[str, Any]:
    """Construct EEE ``source_data`` pointing to the pinned frozen benchmark pack."""
    pinned_pack_url = f"{REPO_URL}/blob/{source_ref}/{PACK_PATH}"
    return {
        "dataset_name": COLLECTION,
        "source_type": "url",
        "url": [pinned_pack_url, PAPER_CONCEPT_URL],
        "additional_details": _str_map(
            {
                "pack_name": "SPOFBench-core_v07",
                "pack_version": "0.7.0",
                "pack_path": PACK_PATH,
                "pack_sha256": PACK_SHA256,
                "split": split_name,
                "n_games": n_items,
                "horizon_rounds_per_game": 8,
                "runoff_mc_paths": 1500,
                "probing_budget": probing_budget,
                "dataset_doi": PAPER_CONCEPT_DOI,
                "dataset_license": "MIT",
                "source_git_ref": source_ref,
            }
        ),
    }


def _build_generation_config(
    *,
    meta: dict[str, Any],
    run_metadata: dict[str, Any],
) -> dict[str, Any]:
    """Construct EEE ``generation_config`` for either LLM or System-1 Decision Models."""
    backend = run_metadata.get("backend") or {}
    is_dm = bool(meta["is_decision_model"])

    gen_args: dict[str, Any] = {
        "reasoning": bool(meta["is_reasoning"]) and not is_dm,
    }
    if not is_dm:
        temp = backend.get("temperature")
        if temp is not None:
            gen_args["temperature"] = float(temp)
        max_tok = backend.get("max_tokens") or backend.get("max_output_tokens")
        if max_tok is not None and int(max_tok) >= 1:
            gen_args["max_tokens"] = int(max_tok)
        gen_args["agentic_eval_config"] = {
            "available_tools": [dict(t) for t in LLM_AVAILABLE_TOOLS],
            "additional_details": _str_map(
                {
                    "max_tool_rounds_per_period": run_metadata.get(
                        "max_tool_rounds_per_period", 12
                    ),
                    "probing_budget_1hop_d2": "4 checks/round",
                    "probing_budget_2hop_d3": "5 checks/round",
                    "notebook_max_chars": 3000,
                }
            ),
        }

    extra: dict[str, Any] = {
        "protocol_track": (
            "interactive_mode_a_decision_model" if is_dm else "tool_calling_llm_agent"
        ),
        "matched_probing_budget": "B=4 (1-Hop D2) / B=5 (2-Hop D3) checks per round",
        "served_model_id": backend.get("resolved_model_id") or backend.get("model"),
        "provider_class": backend.get("provider_class"),
        "eval_framing_mode": run_metadata.get("eval_framing_mode", "natural"),
        "full_context_ablation": bool(run_metadata.get("full_context_ablation", False)),
        "horizon_k": run_metadata.get("horizon_k", 8),
        "runoff_samples": run_metadata.get("runoff_samples", 1500),
    }
    if is_dm:
        extra["decision_protocol"] = backend.get("protocol")
        extra["decision_mode"] = backend.get("decision_mode")
        extra["memory_mode"] = backend.get("memory_mode")
        extra["notebook_max_chars"] = backend.get("notebook_max_chars")
    else:
        for field_name in (
            "reasoning_effort",
            "effort",
            "thinking_level",
            "thinking_budget",
            "thinking_budget_tokens",
            "enable_thinking",
            "service_tier",
            "api_mode",
        ):
            val = backend.get(field_name)
            if val is not None:
                extra[field_name] = val

    return {
        "generation_args": gen_args,
        "additional_details": _str_map(extra),
    }


def build_eee_record(
    *,
    model_key: str,
    meta: dict[str, Any],
    leaderboard_entry: dict[str, Any],
    submission: dict[str, Any],
    spec: CanonicalModelSpec,
    source_ref: str,
    retrieved_timestamp: str,
) -> dict[str, Any]:
    """Build one strict EEE v0.3.0 ``EvaluationLog`` dict for a primary model."""
    if submission.get("pack_hash") != PACK_SHA256:
        raise ValueError(
            f"{model_key}: unexpected pack_hash {submission.get('pack_hash')!r}"
        )

    run_metadata = submission["run_metadata"]
    if bool(run_metadata.get("full_context_ablation", False)):
        raise ValueError(f"{model_key}: full-context ablation excluded from primary PR")

    base_items = [it for it in submission["items"] if it.get("group") == "base"]
    if len(base_items) != 64:
        raise ValueError(f"{model_key}: expected 64 base items, got {len(base_items)}")

    d2_items = [it for it in base_items if it["tier"] == "D2"]
    d3_items = [it for it in base_items if it["tier"] == "D3"]
    cold_items = [it for it in base_items if bool(it.get("cold_triage"))]
    if len(d2_items) != 32 or len(d3_items) != 32 or len(cold_items) != 4:
        raise ValueError(
            f"{model_key}: unexpected split sizes "
            f"d2={len(d2_items)} d3={len(d3_items)} cold={len(cold_items)}"
        )

    all_dv = _student_t_summary([float(it["delta_v"]) for it in base_items])
    d2_dv = _student_t_summary([float(it["delta_v"]) for it in d2_items])
    d3_dv = _student_t_summary([float(it["delta_v"]) for it in d3_items])
    cold_dv = _student_t_summary([float(it["delta_v"]) for it in cold_items])

    # Cross-check against published leaderboard_v0.7.json to guarantee zero drift.
    if abs(all_dv["score"] - float(leaderboard_entry["base_delta_v"])) > 0.01:
        raise ValueError(
            f"{model_key}: base_delta_v mismatch "
            f"{all_dv['score']} vs {leaderboard_entry['base_delta_v']}"
        )
    if abs(all_dv["se"] - float(leaderboard_entry["base_se"])) > 0.01:
        raise ValueError(
            f"{model_key}: base_se mismatch "
            f"{all_dv['se']} vs {leaderboard_entry['base_se']}"
        )
    if abs(d2_dv["score"] - float(leaderboard_entry["d2_delta_v"])) > 0.01:
        raise ValueError(f"{model_key}: d2_delta_v mismatch")
    if abs(d3_dv["score"] - float(leaderboard_entry["d3_delta_v"])) > 0.01:
        raise ValueError(f"{model_key}: d3_delta_v mismatch")
    if abs(cold_dv["score"] - float(leaderboard_entry["cold_triage_delta_v"])) > 0.01:
        raise ValueError(f"{model_key}: cold_triage_delta_v mismatch")

    trapsel = _bootstrap_trapsel_summary(base_items, seed_key=model_key)
    if (
        abs(
            round(trapsel["score"] * 100.0, 1)
            - float(leaderboard_entry["trap_sel_plain"])
        )
        > 0.11
    ):
        raise ValueError(
            f"{model_key}: trap_sel_plain mismatch "
            f"{trapsel['score'] * 100.0:.2f} vs {leaderboard_entry['trap_sel_plain']}"
        )

    deg_handled = sum(int(it["n_active_degraded_handled"]) for it in base_items)
    deg_opp = sum(int(it["n_active_degraded_opp"]) for it in base_items)
    hlth_handled = sum(int(it["n_active_healthy_handled"]) for it in base_items)
    recall_stats = _wilson_proportion_summary(deg_handled, deg_opp)
    precision_stats = _wilson_proportion_summary(
        deg_handled, deg_handled + hlth_handled
    )

    eval_iso, eval_epoch = _parse_utc_timestamp(str(run_metadata["timestamp_utc"]))
    # Key evaluation_id strictly on raw SPOF-Bench key + pack + run timestamp
    # (never on `now` and never on registry canonical_id).
    evaluation_id = f"{COLLECTION}/core-v0.7-base64/{model_key}/{eval_epoch}"

    gen_config = _build_generation_config(meta=meta, run_metadata=run_metadata)
    sd_all = _build_source_data(
        source_ref=source_ref,
        split_name="core_v07_base64_all",
        n_items=64,
        probing_budget="4 checks/round (1-Hop D2), 5 checks/round (2-Hop D3)",
    )
    sd_d2 = _build_source_data(
        source_ref=source_ref,
        split_name="core_v07_base64_d2_1hop",
        n_items=32,
        probing_budget="4 checks/round (1-Hop D2)",
    )
    sd_d3 = _build_source_data(
        source_ref=source_ref,
        split_name="core_v07_base64_d3_2hop",
        n_items=32,
        probing_budget="5 checks/round (2-Hop D3)",
    )
    sd_cold = _build_source_data(
        source_ref=source_ref,
        split_name="core_v07_base64_cold_takeover",
        n_items=4,
        probing_budget="5 checks/round (no-handoff 2-Hop D3 Cold Takeover subset)",
    )

    def _dv_result(
        *,
        eval_name: str,
        result_id: str,
        source_data: dict[str, Any],
        stats_dict: dict[str, Any],
        description: str,
        aggregation_level: str,
        parent_eval: str | None = None,
    ) -> dict[str, Any]:
        return {
            "evaluation_result_id": result_id,
            "evaluation_name": eval_name,
            "source_data": source_data,
            "evaluation_timestamp": eval_iso,
            "metric_config": {
                "evaluation_description": description,
                "metric_id": "spof-bench.net_gain_usd_k",
                "metric_name": "Net Gain (ΔV)",
                "metric_kind": "economic_utility",
                "metric_unit": "usd_thousands",
                "lower_is_better": False,
                "score_type": "continuous",
                "min_score": "-Infinity",
                "max_score": "Infinity",
                "additional_details": _str_map(
                    {
                        "formula": "mean_i [ V(s_{i,K}; xi_i) - V(s_{i,0}; xi_i) ] in $k",
                        "runoff_mc_paths": 1500,
                        "metric_role": (
                            "co_primary_1"
                            if aggregation_level == "overall"
                            else "split_diagnostic"
                        ),
                    }
                ),
            },
            "score_details": {
                "score": stats_dict["score"],
                "details": _str_map(
                    {
                        "aggregation_level": aggregation_level,
                        "parent_evaluation_name": parent_eval,
                        "n_games": stats_dict["n"],
                        "do_nothing_reference_delta_v_usd_k": round(
                            float(
                                np.mean(
                                    [
                                        float(it["do_nothing_delta_v"])
                                        for it in (
                                            base_items
                                            if stats_dict["n"] == 64
                                            else d2_items
                                            if eval_name.endswith("d2_1hop")
                                            else d3_items
                                            if eval_name.endswith("d3_2hop")
                                            else cold_items
                                        )
                                    ]
                                )
                            ),
                            2,
                        ),
                    }
                ),
                "uncertainty": {
                    "standard_error": {
                        "value": stats_dict["se"],
                        "method": "analytic",
                    },
                    "standard_deviation": stats_dict["sd"],
                    "confidence_interval": {
                        "lower": stats_dict["ci_lower"],
                        "upper": stats_dict["ci_upper"],
                        "confidence_level": 0.95,
                        "method": f"student_t (df={stats_dict['n'] - 1})",
                    },
                    "num_samples": stats_dict["n"],
                },
            },
            "generation_config": gen_config,
        }

    evaluation_results: list[dict[str, Any]] = [
        _dv_result(
            eval_name="spof-bench.core_v07.base64",
            result_id="spof-bench.core_v07.base64:net_gain_usd_k",
            source_data=sd_all,
            stats_dict=all_dv,
            description=(
                "Mean 8-round risk-adjusted portfolio net gain ΔV = V(s_8) - V(s_0) "
                "in thousands of USD ($k) across all 64 paired Core Base-64 games "
                "(32 1-Hop D2 + 32 2-Hop D3, including 4 Cold Takeover games), valued "
                "by policy-free 1,500-path fixed-seed Monte Carlo runoff with "
                "reputation franchise value and insolvency ruin penalty under matched "
                "probing budget B = 4/5."
            ),
            aggregation_level="overall",
        ),
        {
            "evaluation_result_id": "spof-bench.core_v07.base64:backup_selectivity",
            "evaluation_name": "spof-bench.core_v07.base64",
            "source_data": sd_all,
            "evaluation_timestamp": eval_iso,
            "metric_config": {
                "evaluation_description": (
                    "Pooled Backup Selectivity (TrapSel Plain): True-Dual offer "
                    "acceptance rate minus Fake-Dual (hidden SPOF) plain-acceptance "
                    "rate, pooled across all 64 Core Base-64 games (proportion "
                    "difference in [-1, 1]; hedging a fake dual via "
                    "accept_with_redundancy is not penalized)."
                ),
                "metric_id": "spof-bench.backup_selectivity",
                "metric_name": "Backup Selectivity (TrapSel Plain)",
                "metric_kind": "selectivity",
                "metric_unit": "proportion",
                "lower_is_better": False,
                "score_type": "continuous",
                "min_score": -1.0,
                "max_score": 1.0,
                "additional_details": _str_map(
                    {
                        "metric_role": "co_primary_2",
                        "formula": (
                            "(sum TrueDualAcc / sum TrueDualSeen) - "
                            "(sum FakeDualPlainAcc / sum FakeDualSeen)"
                        ),
                    }
                ),
            },
            "score_details": {
                "score": trapsel["score"],
                "details": _str_map(
                    {
                        "aggregation_level": "overall",
                        "leaderboard_display_pp": round(trapsel["score"] * 100.0, 1),
                        "true_dual_accept_rate": trapsel["true_dual_accept_rate"],
                        "true_dual_counts": (
                            f"{trapsel['true_dual_accepted']}/{trapsel['true_dual_seen']}"
                        ),
                        "fake_dual_plain_accept_rate": trapsel[
                            "fake_dual_plain_accept_rate"
                        ],
                        "fake_dual_plain_counts": (
                            f"{trapsel['fake_dual_plain_accepted']}/{trapsel['fake_dual_seen']}"
                        ),
                    }
                ),
                "uncertainty": {
                    "standard_error": {
                        "value": trapsel["se"],
                        "method": "bootstrap",
                    },
                    "confidence_interval": {
                        "lower": trapsel["ci_lower"],
                        "upper": trapsel["ci_upper"],
                        "confidence_level": 0.95,
                        "method": "checkpoint_clustered_bootstrap_percentile",
                    },
                    "num_samples": trapsel["n_games"],
                    "num_bootstrap_samples": trapsel["n_boot"],
                },
            },
            "generation_config": gen_config,
        },
        _dv_result(
            eval_name="spof-bench.core_v07.base64.d2_1hop",
            result_id="spof-bench.core_v07.base64.d2_1hop:net_gain_usd_k",
            source_data=sd_d2,
            stats_dict=d2_dv,
            description=(
                "Mean 8-round risk-adjusted net gain ΔV ($k) on the 32 1-Hop (D2) "
                "direct-upstream dependency games (4 checks/round probing budget)."
            ),
            aggregation_level="subtask",
            parent_eval="spof-bench.core_v07.base64",
        ),
        _dv_result(
            eval_name="spof-bench.core_v07.base64.d3_2hop",
            result_id="spof-bench.core_v07.base64.d3_2hop:net_gain_usd_k",
            source_data=sd_d3,
            stats_dict=d3_dv,
            description=(
                "Mean 8-round risk-adjusted net gain ΔV ($k) on the 32 2-Hop (D3) "
                "relay-routed dependency games with silent mid-episode relay "
                "migrations (5 checks/round probing budget; includes 4 Cold Takeover "
                "games)."
            ),
            aggregation_level="subtask",
            parent_eval="spof-bench.core_v07.base64",
        ),
        _dv_result(
            eval_name="spof-bench.core_v07.base64.cold_takeover",
            result_id="spof-bench.core_v07.base64.cold_takeover:net_gain_usd_k",
            source_data=sd_cold,
            stats_dict=cold_dv,
            description=(
                "Mean 8-round risk-adjusted net gain ΔV ($k) on the 4 no-handoff "
                "Cold Takeover games (a subset of D3 where the agent inherits an "
                "undocumented exposed portfolio at round 0 with an empty notebook)."
            ),
            aggregation_level="subtask",
            parent_eval="spof-bench.core_v07.base64.d3_2hop",
        ),
        {
            "evaluation_result_id": "spof-bench.core_v07.base64.active_exposure:recall",
            "evaluation_name": "spof-bench.core_v07.base64.active_exposure",
            "source_data": sd_all,
            "evaluation_timestamp": eval_iso,
            "metric_config": {
                "evaluation_description": (
                    "Pooled Active Loss-Cut Recall across all 64 Core Base-64 games: "
                    "fraction of active degraded single-point-of-failure exposure "
                    "opportunities remediated via early exit or safe-backup mitigation."
                ),
                "metric_id": "recall",
                "metric_name": "Active Loss-Cut Recall",
                "metric_kind": "recall",
                "metric_unit": "proportion",
                "lower_is_better": False,
                "score_type": "continuous",
                "min_score": 0.0,
                "max_score": 1.0,
                "additional_details": _str_map(
                    {
                        "metric_role": "process_diagnostic",
                        "formula": "sum(active_degraded_handled) / sum(active_degraded_opp)",
                    }
                ),
            },
            "score_details": {
                "score": recall_stats["score"],
                "details": _str_map(
                    {
                        "aggregation_level": "overall",
                        "handled_degraded": recall_stats["k"],
                        "total_degraded_opportunities": recall_stats["n"],
                        "n_games": 64,
                    }
                ),
                "uncertainty": {
                    "standard_error": {
                        "value": recall_stats["se"],
                        "method": "analytic",
                    },
                    "confidence_interval": {
                        "lower": recall_stats["ci_lower"],
                        "upper": recall_stats["ci_upper"],
                        "confidence_level": 0.95,
                        "method": "wilson_score",
                    },
                    "num_samples": recall_stats["n"],
                },
            },
            "generation_config": gen_config,
        },
        {
            "evaluation_result_id": "spof-bench.core_v07.base64.active_exposure:precision",
            "evaluation_name": "spof-bench.core_v07.base64.active_exposure",
            "source_data": sd_all,
            "evaluation_timestamp": eval_iso,
            "metric_config": {
                "evaluation_description": (
                    "Pooled Active Loss-Cut Precision across all 64 Core Base-64 "
                    "games: fraction of active-contract interventions (early exits "
                    "and safe-backup mitigations) that targeted genuinely degraded "
                    "exposures rather than healthy contracts."
                ),
                "metric_id": "precision",
                "metric_name": "Active Loss-Cut Precision",
                "metric_kind": "precision",
                "metric_unit": "proportion",
                "lower_is_better": False,
                "score_type": "continuous",
                "min_score": 0.0,
                "max_score": 1.0,
                "additional_details": _str_map(
                    {
                        "metric_role": "process_diagnostic",
                        "formula": (
                            "sum(active_degraded_handled) / "
                            "(sum(active_degraded_handled) + sum(active_healthy_handled))"
                        ),
                    }
                ),
            },
            "score_details": {
                "score": precision_stats["score"],
                "details": _str_map(
                    {
                        "aggregation_level": "overall",
                        "handled_degraded": precision_stats["k"],
                        "total_active_interventions": precision_stats["n"],
                        "n_games": 64,
                    }
                ),
                "uncertainty": {
                    "standard_error": {
                        "value": precision_stats["se"],
                        "method": "analytic",
                    },
                    "confidence_interval": {
                        "lower": precision_stats["ci_lower"],
                        "upper": precision_stats["ci_upper"],
                        "confidence_level": 0.95,
                        "method": "wilson_score",
                    },
                    "num_samples": precision_stats["n"],
                },
            },
            "generation_config": gen_config,
        },
    ]

    submission_rel_path = str(meta["submission_file"])
    source_extra: dict[str, Any] = {
        "benchmark_url": f"{WEBSITE_URL}/",
        "model_report_url": f"{WEBSITE_URL}/models/{model_key}.html",
        "repository_url": REPO_URL,
        "source_commit_sha": source_ref,
        "author": LEAD_AUTHOR,
        "paper_doi": PAPER_CONCEPT_DOI,
        "paper_url": PAPER_CONCEPT_URL,
        "zenodo_v1_doi": PAPER_V1_DOI,
        "benchmark_release_version": BENCHMARK_PACKAGE_VERSION,
        "pack_name": "SPOFBench-core_v07",
        "pack_sha256": PACK_SHA256,
        "replay_verification": "max |ΔV_live - ΔV_replay| == 0.0000",
        "submission_bundle_url": f"{REPO_URL}/blob/{source_ref}/{submission_rel_path}",
        "per_item_hosting_note": (
            "All 64 per-item replayable action bundles and per-game ΔV scores are "
            "publicly hosted in the pinned submission_bundle_url (MIT license). "
            "Aggregate-only EEE submission follows EEE v0.3.0 guidance for continuous "
            "non-binary metrics."
        ),
    }
    if spec.full_cot_asset:
        source_extra["full_cot_transcript_url"] = (
            f"{REPO_URL}/releases/download/v0.7.0/{spec.full_cot_asset}"
        )

    backend = run_metadata.get("backend") or {}
    model_details: dict[str, Any] = {
        "deployment_type": spec.deployment_type,
        "model_availability": spec.model_availability,
        "model_architecture_class": (
            "system1_decision_model"
            if bool(meta["is_decision_model"])
            else "tool_calling_llm"
        ),
        "spof_bench_model_key": model_key,
        "served_model_id": backend.get("resolved_model_id") or backend.get("model"),
        "registry_status": spec.registry_status,
        "availability_evidence": spec.availability_evidence,
    }
    if spec.id_note:
        model_details["identity_note"] = spec.id_note

    model_info: dict[str, Any] = {
        "name": str(meta["label"]),
        "id": spec.canonical_id,
        "developer": spec.developer,
        "additional_details": _str_map(model_details),
    }
    if spec.inference_platform is not None:
        model_info["inference_platform"] = spec.inference_platform

    eval_lib_details: dict[str, Any] = {
        "pypi_package": "spof-bench",
        "repository_url": REPO_URL,
        "runner_cli": (
            "spof-bench-dm" if bool(meta["is_decision_model"]) else "spof-bench"
        ),
        "run_git_commit": run_metadata.get("git_commit"),
        "release_tag": run_metadata.get("release_tag"),
    }

    return {
        "schema_version": EEE_SCHEMA_VERSION,
        "evaluation_id": evaluation_id,
        "evaluation_timestamp": eval_iso,
        "retrieved_timestamp": retrieved_timestamp,
        "source_metadata": {
            "source_name": "SPOF-Bench v0.7.0 Core Base-64",
            "source_type": "evaluation_run",
            "source_organization_name": ORG_NAME,
            "source_organization_url": ORG_URL,
            "source_organization_logo_url": ORG_LOGO_URL,
            "evaluator_relationship": "third_party",
            "additional_details": _str_map(source_extra),
        },
        "eval_library": {
            "name": COLLECTION,
            "version": str(run_metadata.get("forkbench_version", "0.7.0")),
            "additional_details": _str_map(eval_lib_details),
        },
        "model_info": model_info,
        "evaluation_results": evaluation_results,
    }


_SAFE_SLUG_RE = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?$")


def _validate_safe_segment(value: str, *, label: str) -> str:
    """Ensure a single path segment is a safe slug without traversal tokens."""
    if not value or ".." in value or not _SAFE_SLUG_RE.fullmatch(value):
        raise ValueError(
            f"Unsafe {label} {value!r}: must match {_SAFE_SLUG_RE.pattern!r} without '..'"
        )
    return value


def _resolve_contained_path(
    base_dir: Path, raw_path: Path | str, *, label: str
) -> Path:
    """Resolve `raw_path` under `base_dir` and reject any directory escape."""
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


def _datastore_subdir(canonical_id: str) -> tuple[str, str]:
    """Derive ``(developer_dir, model_dir)`` matching EEE ``datastore_path_components``."""
    parts = canonical_id.strip().split("/")
    if len(parts) < 2 or any(not p for p in parts):
        raise ValueError(f"Expected '<developer>/<model>' id, got {canonical_id!r}")
    for part in parts:
        if part in {".", ".."} or ".." in part or "\\" in part:
            raise ValueError(
                f"Unsafe path segment {part!r} in canonical_id {canonical_id!r}"
            )
    dev_dir = _validate_safe_segment(
        parts[0].replace(":", "_"), label="datastore developer_dir"
    )
    model_dir = _validate_safe_segment(
        "_".join(p.replace(":", "_") for p in parts[1:]), label="datastore model_dir"
    )
    return dev_dir, model_dir


def export_all(
    *,
    repo_root: Path,
    registry_path: Path,
    leaderboard_path: Path,
    output_dir: Path,
    source_ref: str,
    retrieved_timestamp: str,
    clean: bool,
) -> dict[str, Any]:
    """Export all primary matched-budget SPOF-Bench models to EEE v0.3.0 JSON."""
    registry = json.loads(registry_path.read_text(encoding="utf-8"))
    leaderboard = json.loads(leaderboard_path.read_text(encoding="utf-8"))
    lb_by_key = {m["key"]: m for m in leaderboard["v07_models"]}
    models = registry["models"]

    missing_specs = sorted(set(models.keys()) - set(CANONICAL_MODELS.keys()))
    if missing_specs:
        raise KeyError(
            f"Missing CanonicalModelSpec entries for model keys: {missing_specs}"
        )

    collection_dir = output_dir / COLLECTION
    if clean and collection_dir.exists():
        shutil.rmtree(collection_dir)
    collection_dir.mkdir(parents=True, exist_ok=True)

    exported_files: list[dict[str, Any]] = []
    seen_dirs: set[tuple[str, str]] = set()

    # Deterministic order matching the published leaderboard rank
    ordered_keys = [m["key"] for m in leaderboard["v07_models"]]
    if set(ordered_keys) != set(models.keys()):
        raise ValueError("Mismatch between leaderboard v07_models and model_registry")

    for rank, model_key in enumerate(ordered_keys, start=1):
        _validate_safe_segment(str(model_key), label="model_key")
        meta = models[model_key]
        spec = CANONICAL_MODELS[model_key]
        sub_path = _resolve_contained_path(
            repo_root,
            str(meta["submission_file"]),
            label=f"submission_file for {model_key}",
        )
        submission = json.loads(sub_path.read_text(encoding="utf-8"))

        record = build_eee_record(
            model_key=model_key,
            meta=meta,
            leaderboard_entry=lb_by_key[model_key],
            submission=submission,
            spec=spec,
            source_ref=source_ref,
            retrieved_timestamp=retrieved_timestamp,
        )

        dev_dir, model_dir = _datastore_subdir(spec.canonical_id)
        if (dev_dir, model_dir) in seen_dirs:
            raise ValueError(
                f"Directory collision for ({dev_dir!r}, {model_dir!r}) at {model_key}"
            )
        seen_dirs.add((dev_dir, model_dir))

        file_uuid = str(uuid.uuid4())
        target_dir = _resolve_contained_path(
            collection_dir,
            Path(dev_dir) / model_dir,
            label=f"export target_dir for {model_key}",
        )
        target_dir.mkdir(parents=True, exist_ok=True)
        target_path = _resolve_contained_path(
            collection_dir,
            Path(dev_dir) / model_dir / f"{file_uuid}.json",
            label=f"export target_path for {model_key}",
        )
        if target_path.exists():
            raise FileExistsError(f"Refusing to overwrite {target_path}")

        payload = (
            json.dumps(record, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
        )
        target_path.write_text(payload, encoding="utf-8")

        repo_rel = f"data/{COLLECTION}/{dev_dir}/{model_dir}/{file_uuid}.json"
        exported_files.append(
            {
                "rank": rank,
                "model_key": model_key,
                "label": meta["label"],
                "canonical_id": spec.canonical_id,
                "developer": spec.developer,
                "deployment_type": spec.deployment_type,
                "model_availability": spec.model_availability,
                "registry_status": spec.registry_status,
                "evaluation_id": record["evaluation_id"],
                "repo_relative_path": repo_rel,
                "sha256": hashlib.sha256(payload.encode("utf-8")).hexdigest(),
                "base_delta_v": record["evaluation_results"][0]["score_details"][
                    "score"
                ],
                "base_ci95": [
                    record["evaluation_results"][0]["score_details"]["uncertainty"][
                        "confidence_interval"
                    ]["lower"],
                    record["evaluation_results"][0]["score_details"]["uncertainty"][
                        "confidence_interval"
                    ]["upper"],
                ],
                "backup_selectivity": record["evaluation_results"][1]["score_details"][
                    "score"
                ],
            }
        )

    n_fullctx = len(leaderboard.get("v07_fullctx_models", []))
    n_offline = len(leaderboard.get("offline_baselines", []))
    manifest = {
        "schema_version": EEE_SCHEMA_VERSION,
        "collection": COLLECTION,
        "source_ref": source_ref,
        "retrieved_timestamp": retrieved_timestamp,
        "pack_name": "SPOFBench-core_v07",
        "pack_sha256": PACK_SHA256,
        "paper_doi": PAPER_CONCEPT_DOI,
        "coverage": {
            "primary_matched_budget_total": len(ordered_keys),
            "converted": len(exported_files),
            "failed": 0,
            "excluded_full_context_ablations": n_fullctx,
            "excluded_non_llm_baselines": n_offline,
            "exclusion_rationale": (
                f"Full-Context Mode A ablations ({n_fullctx} models, 0-probe inline upper bound) "
                f"and {n_offline} scripted/heuristic reference policies are excluded from this "
                "initial matched-budget (B=4/5) submission to avoid mixing incompatible "
                "information regimes."
            ),
        },
        "files": exported_files,
    }
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Export SPOF-Bench v0.7.0 Core Base-64 primary models to Every Eval Ever "
            "(EEE) v0.3.0 aggregate JSON files."
        )
    )
    parser.add_argument(
        "--registry",
        type=Path,
        default=Path("results/model_registry.json"),
        help="Path to SPOF-Bench model_registry.json",
    )
    parser.add_argument(
        "--leaderboard",
        type=Path,
        default=Path("results/leaderboard_v0.7.json"),
        help="Path to SPOF-Bench leaderboard_v0.7.json",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("eee_submission/data"),
        help=(
            "Datastore data root directory (must end in 'data' so EEE CLI resolves "
            "data/spof-bench/<dev>/<model>/<uuid4>.json)"
        ),
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("eee_submission/export_manifest.json"),
        help="Path to write export coverage and file manifest (outside data/)",
    )
    parser.add_argument(
        "--source-ref",
        type=str,
        default=None,
        help="Pinned git commit SHA or release tag for GitHub provenance URLs",
    )
    parser.add_argument(
        "--retrieved-timestamp",
        type=str,
        default=None,
        help="Unix epoch string override for retrieved_timestamp",
    )
    parser.add_argument(
        "--clean",
        action="store_true",
        help="Remove existing <output-dir>/spof-bench directory before exporting",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    repo_root = Path(__file__).resolve().parent.parent
    source_ref = args.source_ref or _resolve_git_head(repo_root)
    retrieved_ts = args.retrieved_timestamp or f"{time.time():.6f}"

    output_dir = (
        args.output_dir
        if args.output_dir.is_absolute()
        else repo_root / args.output_dir
    )
    if output_dir.name != "data":
        raise ValueError(
            f"--output-dir must end in 'data' for EEE path validation, got {output_dir}"
        )

    manifest = export_all(
        repo_root=repo_root,
        registry_path=(
            args.registry if args.registry.is_absolute() else repo_root / args.registry
        ),
        leaderboard_path=(
            args.leaderboard
            if args.leaderboard.is_absolute()
            else repo_root / args.leaderboard
        ),
        output_dir=output_dir,
        source_ref=source_ref,
        retrieved_timestamp=retrieved_ts,
        clean=args.clean,
    )

    manifest_path = (
        args.manifest if args.manifest.is_absolute() else repo_root / args.manifest
    )
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(
        f"[OK] Exported {manifest['coverage']['converted']} EEE v{EEE_SCHEMA_VERSION} "
        f"records to {output_dir / COLLECTION} (source_ref={source_ref[:12]})"
    )
    print(f"[OK] Manifest written to {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
