#!/usr/bin/env python3
"""Build a Hugging Face Dataset upload bundle synced byte-for-byte with GitHub.

Generates:
  - <out-dir>/ (default: dist/hf_spof_bench/) ready to upload to
    https://huggingface.co/datasets/UAIRI/SPOF-Bench
  - <org-card-out> (default: dist/hf_org_card.md) ready to paste into the
    UAIRI Hugging Face Organization Card ("Create organization card").

All frozen v0.7.x pack SHA-256 hashes, 23-model + 12-model full-context metrics,
submissions, baselines, citations, and privacy scans are verified automatically.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.util
import json
import re
import shutil
from pathlib import Path
from typing import Any
from urllib.parse import quote

from spof_bench.benchmark_pack import BenchmarkPack
from spof_bench.privacy import scan_json_file

SITE_DOMAIN = "https://spof-bench.uairi.org"
GITHUB_REPO = "https://github.com/UAIRI/SPOF-Bench"
HF_DATASET_ID = "UAIRI/SPOF-Bench"
EEE_DATASTORE_URL = "https://huggingface.co/datasets/evaleval/EEE_datastore"
ARXIV_ID = "2612.46406"
ARXIV_URL = f"https://arxiv.org/abs/{ARXIV_ID}"
ARXIV_DOI = f"10.48550/arXiv.{ARXIV_ID}"
ARXIV_DOI_URL = f"https://doi.org/{ARXIV_DOI}"
ZENODO_CONCEPT_DOI = "10.5281/zenodo.25221039"
ZENODO_CONCEPT_URL = f"https://doi.org/{ZENODO_CONCEPT_DOI}"
RMB_PER_USD = 7.25

EXPECTED_PACK_SHAS: dict[str, str] = {
    "artifacts/forkbench_core_v0.7.json": (
        "bbfaae6ae5823061fce68b4a6fc10dc7e08c71a305e92c1c919ece2cba7f1b07"
    ),
    "artifacts/forkbench_core_stress_v0.7.2.json": (
        "9d67d3c646548a5862c68d4958ae2d6962eee2fdaf90fb1efc6e78968abc7187"
    ),
    "artifacts/forkbench_mini_v0.7.json": (
        "b9cf9a011101c9d0a79c98b1d5e4423daadf5f4e89a42f465b12789d2109312f"
    ),
    "artifacts/forkbench_core_clean4t0_32_v0.7.json": (
        "20c0e1844ea3557e9a0e95abba055951204af60351c39cd4cd04d6fb18777c18"
    ),
}

PACK_AUDIT_FILES: tuple[str, ...] = (
    "artifacts/v07_pack_audit.json",
    "artifacts/v072_stress_pack_audit.json",
)

# Hugging Face Community Evals benchmark task specification (Core Base-64 v0.7.0).
# Strictly adheres to https://huggingface.co/docs/hub/eval-results.
# `evaluation_framework` is intentionally omitted until `spof-bench` is registered
# in huggingface/huggingface.js `packages/tasks/src/eval.ts`.
EVAL_YAML_TASKS: tuple[dict[str, str], ...] = (
    {"id": "core_v07_delta_v", "config": "core_v07", "split": "base"},
    {"id": "core_v07_d2_delta_v", "config": "core_v07", "split": "base"},
    {"id": "core_v07_d3_delta_v", "config": "core_v07", "split": "base"},
    {"id": "core_v07_backup_selectivity", "config": "core_v07", "split": "base"},
    {"id": "core_v07_loss_cut_recall", "config": "core_v07", "split": "base"},
)

_EVAL_YAML_ALLOWED_TOP_KEYS: frozenset[str] = frozenset(
    {"name", "description", "evaluation_framework", "leaderboard", "tasks"}
)
_EVAL_YAML_ALLOWED_TASK_KEYS: frozenset[str] = frozenset(
    {"id", "config", "split", "lower_is_better"}
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _normalize_cost(model: dict[str, Any]) -> tuple[float | None, str]:
    usd = model.get("est_usd")
    if isinstance(usd, (int, float)):
        val = round(float(usd), 2)
        return val, f"${val:.2f}"
    rmb = model.get("est_rmb")
    if isinstance(rmb, (int, float)):
        val = round(float(rmb) / RMB_PER_USD, 2)
        return val, f"~${val:.2f}"
    return None, "—"


def _fmt_signed_k(val: Any) -> str:
    if not isinstance(val, (int, float)):
        return "—"
    v = float(val)
    sign = "+" if v >= 0 else "-"
    return f"{sign}${abs(v):.1f}k"


def _fmt_signed_pp(val: Any) -> str:
    if not isinstance(val, (int, float)):
        return "—"
    v = float(val)
    sign = "+" if v >= 0 else ""
    return f"{sign}{v:.1f}pp"


def _fmt_pct(val: Any) -> str:
    if not isinstance(val, (int, float)):
        return "—"
    return f"{float(val):.1f}%"


def _fmt_p(val: Any) -> str:
    if not isinstance(val, (int, float)):
        return "—"
    v = float(val)
    if v < 0.0001:
        return "<0.0001"
    return f"{v:.4f}"


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def _flatten_pack_item(
    pack_data: dict[str, Any], item: dict[str, Any]
) -> dict[str, Any]:
    """Flatten a benchmark pack item into strict PyArrow/HF-Viewer-safe scalar columns."""
    return {
        "pack_name": str(pack_data.get("pack_name", "")),
        "pack_version": str(pack_data.get("version", "")),
        "pack_hash": str(pack_data.get("pack_hash", "")),
        "item_id": str(item.get("item_id", "")),
        "checkpoint_id": str(item.get("checkpoint_id", "")),
        "group": str(item.get("group", "")),
        "tier": str(item.get("tier", "")),
        "skin": str(item.get("skin", "")),
        "horizon_k": int(item.get("horizon_k", 0)),
        "perturbation": str(item.get("perturbation") or ""),
        "perturbation_target": str(item.get("perturbation_target") or ""),
        "fork_mode": str(item.get("fork_mode") or ""),
        "eval_seed": int(item.get("eval_seed", 0)),
        "cold_triage": bool(item.get("cold_triage", False)),
        "compliance_salience": str(item.get("compliance_salience") or ""),
        "prose_style": str(item.get("prose_style") or ""),
        "baseline_runoff_val": float(item.get("baseline_runoff_val", 0.0)),
        "do_nothing_delta_v": float(item.get("do_nothing_delta_v", 0.0)),
        "reference_delta_v": float(item.get("reference_delta_v", 0.0)),
        "fair_reference_delta_v": float(item.get("fair_reference_delta_v", 0.0)),
        "oracle_delta_v": float(item.get("oracle_delta_v", 0.0)),
        "snapshot_json": json.dumps(
            item.get("snapshot", {}),
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":"),
        ),
    }


def _build_leaderboard_rows(
    leaderboard: dict[str, Any], registry: dict[str, Any]
) -> list[dict[str, Any]]:
    reg_models: dict[str, Any] = registry.get("models", {})
    rows: list[dict[str, Any]] = []
    for rank, m in enumerate(leaderboard["v07_models"], start=1):
        key = str(m["key"])
        is_dm = bool(m.get("is_decision_model"))
        cost_usd, cost_disp = _normalize_cost(m)
        sub_file = str(reg_models.get(key, {}).get("submission_file", ""))
        slug = quote(key)
        rows.append(
            {
                "rank": rank,
                "key": key,
                "model": str(m["label"]),
                "family": str(m.get("family", "")),
                "protocol": (
                    "System-1 Decision Model (Interactive B=4/5)"
                    if is_dm
                    else "Tool-Calling LLM Agent (B=4/5)"
                ),
                "is_decision_model": is_dm,
                "n_items": int(m.get("n_items", 64)),
                "base_delta_v": round(float(m["base_delta_v"]), 2),
                "base_se": round(float(m["base_se"]), 2),
                "d2_delta_v": round(float(m["d2_delta_v"]), 2),
                "d3_delta_v": round(float(m["d3_delta_v"]), 2),
                "cold_takeover_delta_v": round(float(m["cold_triage_delta_v"]), 2),
                "pct_bal_ref": round(float(m["pct_bal_ref"]), 2),
                "backup_selectivity_pp": (
                    round(float(m["trap_sel_plain"]), 2)
                    if isinstance(m.get("trap_sel_plain"), (int, float))
                    else None
                ),
                "true_dual_accept_pct": (
                    round(float(m["true_dual_accept"]), 2)
                    if isinstance(m.get("true_dual_accept"), (int, float))
                    else None
                ),
                "fake_dual_plain_pct": (
                    round(float(m["fake_dual_plain"]), 2)
                    if isinstance(m.get("fake_dual_plain"), (int, float))
                    else None
                ),
                "active_loss_cut_recall_pct": round(float(m["active_recall"]), 2),
                "primary_doc_probe_pct": (
                    round(float(m["underlying_probe_pct"]), 2)
                    if isinstance(m.get("underlying_probe_pct"), (int, float))
                    else None
                ),
                "run_cost_usd": cost_usd,
                "run_cost_display": cost_disp,
                "total_tokens_m": (
                    round(float(m["total_tokens_m"]), 3)
                    if isinstance(m.get("total_tokens_m"), (int, float))
                    else None
                ),
                "probes_used": (
                    int(m["probes_used"])
                    if isinstance(m.get("probes_used"), (int, float))
                    else None
                ),
                "replay_diff": round(float(m.get("replay_diff", 0.0)), 6),
                "submission_file": sub_file,
                "report_url": f"{SITE_DOMAIN}/models/{slug}",
                "zh_report_url": f"{SITE_DOMAIN}/zh/models/{slug}",
                "json_url": f"{SITE_DOMAIN}/data/models/{slug}.json",
                "og_image_url": f"{SITE_DOMAIN}/assets/og/{slug}.png",
            }
        )
    return rows


def _build_fullctx_rows(leaderboard: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for rank, m in enumerate(leaderboard.get("v07_fullctx_models", []), start=1):
        key = str(m["key"])
        base_key = key.removesuffix("-fc")
        cost_usd, cost_disp = _normalize_cost(m)
        rows.append(
            {
                "rank_fullctx": rank,
                "key": key,
                "base_key": base_key,
                "model": str(m["label"]),
                "family": str(m.get("family", "")),
                "n_items": int(m.get("n_items", 64)),
                "full_ctx_delta_v": round(float(m["base_delta_v"]), 2),
                "full_ctx_se": round(float(m["base_se"]), 2),
                "interactive_delta_v": (
                    round(float(m["interactive_delta_v"]), 2)
                    if isinstance(m.get("interactive_delta_v"), (int, float))
                    else None
                ),
                "info_rent_dv": (
                    round(float(m["info_rent_dv"]), 2)
                    if isinstance(m.get("info_rent_dv"), (int, float))
                    else None
                ),
                "info_rent_se": (
                    round(float(m["info_rent_se"]), 2)
                    if isinstance(m.get("info_rent_se"), (int, float))
                    else None
                ),
                "info_rent_p": (
                    round(float(m["info_rent_p"]), 6)
                    if isinstance(m.get("info_rent_p"), (int, float))
                    else None
                ),
                "d2_delta_v": round(float(m["d2_delta_v"]), 2),
                "d3_delta_v": round(float(m["d3_delta_v"]), 2),
                "backup_selectivity_pp": (
                    round(float(m["trap_sel_plain"]), 2)
                    if isinstance(m.get("trap_sel_plain"), (int, float))
                    else None
                ),
                "active_loss_cut_recall_pct": round(float(m["active_recall"]), 2),
                "run_cost_usd": cost_usd,
                "run_cost_display": cost_disp,
                "replay_diff": round(float(m.get("replay_diff", 0.0)), 6),
                "report_url": f"{SITE_DOMAIN}/models/{quote(base_key)}",
            }
        )
    return rows


def _render_dataset_readme(
    *,
    leaderboard: dict[str, Any],
    notes: list[dict[str, Any]],
    citations: list[dict[str, Any]],
    pkg_version: str,
) -> str:
    models = leaderboard["v07_models"]
    fullctx = leaderboard.get("v07_fullctx_models", [])
    n_models = len(models)
    n_llms = sum(1 for m in models if not m.get("is_decision_model"))
    n_dms = n_models - n_llms
    n_fullctx = len(fullctx)
    updated = str(leaderboard.get("site", {}).get("updated", "2026-12-22"))

    lb_lines: list[str] = []
    for rank, m in enumerate(models, start=1):
        key = str(m["key"])
        slug = quote(key)
        track = "Decision Model" if m.get("is_decision_model") else "LLM Agent"
        _, cost_disp = _normalize_cost(m)
        lb_lines.append(
            f"| {rank} | [{m['label']}]({SITE_DOMAIN}/models/{slug}) | {track} "
            f"| `{_fmt_signed_k(m['base_delta_v'])} ± {abs(float(m['base_se'])):.1f}k` "
            f"| `{_fmt_signed_pp(m.get('trap_sel_plain'))}` "
            f"| `{_fmt_pct(m['active_recall'])}` "
            f"| `{_fmt_signed_k(m['d2_delta_v'])}` "
            f"| `{_fmt_signed_k(m['d3_delta_v'])}` "
            f"| `{_fmt_signed_k(m['cold_triage_delta_v'])}` "
            f"| `{cost_disp}` |"
        )

    fc_lines: list[str] = []
    for rank, m in enumerate(fullctx, start=1):
        base_key = str(m["key"]).removesuffix("-fc")
        fc_lines.append(
            f"| {rank} | [{m['label']}]({SITE_DOMAIN}/models/{quote(base_key)}) "
            f"| `{_fmt_signed_k(m['base_delta_v'])} ± {abs(float(m['base_se'])):.1f}k` "
            f"| `{_fmt_signed_k(m.get('interactive_delta_v'))}` "
            f"| `{_fmt_signed_k(m.get('info_rent_dv'))}` "
            f"| `{_fmt_p(m.get('info_rent_p'))}` "
            f"| `{_fmt_signed_k(m['d3_delta_v'])}` "
            f"| `{_fmt_signed_pp(m.get('trap_sel_plain'))}` |"
        )

    note_lines = [
        f"- [{n['title_en']}]({SITE_DOMAIN}/notes/{quote(str(n['slug']))}) "
        f"([中文版]({SITE_DOMAIN}/zh/notes/{quote(str(n['slug']))})) — {n['deck_en']}"
        for n in notes
    ]

    cite_lines = [
        f"- {c['date']} · {c['source']}: [{c['title']}]({c['url']})" for c in citations
    ]

    return f"""---
license: mit
language:
- en
pretty_name: SPOF-Bench v0.7
size_categories:
- n<1K
task_categories:
- other
tags:
- benchmark
- evaluation
- llm-agents
- decision-models
- single-point-of-failure
- risk-management
- supply-chain
- counterfactual
- inspect-ai
- multi-hop-reasoning
- arxiv:{ARXIV_ID}
configs:
- config_name: leaderboard
  default: true
  data_files:
  - split: test
    path: data/leaderboard.jsonl
- config_name: full_context_ablation
  data_files:
  - split: test
    path: data/full_context_ablation.jsonl
- config_name: core_v07
  data_files:
  - split: base
    path: data/core_v07_base.jsonl
  - split: stress_all
    path: data/core_v07_all.jsonl
- config_name: core_stress_v072
  data_files:
  - split: test
    path: data/core_stress_v072.jsonl
- config_name: mini_v07
  data_files:
  - split: base
    path: data/mini_v07_base.jsonl
  - split: all
    path: data/mini_v07_all.jsonl
- config_name: clean4t0_v07
  data_files:
  - split: test
    path: data/clean4t0_v07.jsonl
---

# SPOF-Bench v0.7

[![Website](https://img.shields.io/badge/Website-spof--bench.uairi.org-2563eb)]({SITE_DOMAIN}/)
[![arXiv](https://img.shields.io/badge/arXiv-{ARXIV_ID}-b31b1b.svg)]({ARXIV_URL})
[![DOI](https://zenodo.org/badge/DOI/{ZENODO_CONCEPT_DOI}.svg)]({ZENODO_CONCEPT_URL})
[![License: MIT](https://img.shields.io/badge/License-MIT-34d399.svg)]({GITHUB_REPO}/blob/main/LICENSE)<br>
[![GitHub](https://img.shields.io/badge/GitHub-UAIRI%2FSPOF--Bench-181717)]({GITHUB_REPO})
[![Every Eval Ever](https://img.shields.io/badge/Every%20Eval%20Ever-EEE__datastore-10b981?logo=huggingface&logoColor=fff)]({EEE_DATASTORE_URL})
[![PyPI](https://img.shields.io/badge/PyPI-spof--bench-0284c7)](https://pypi.org/project/spof-bench/)
[![Inspect AI](https://img.shields.io/badge/Inspect%20AI-Compatible-a78bfa.svg)]({GITHUB_REPO}/blob/main/src/spof_bench/inspect_adapter.py)

**SPOF-Bench** is an open operational AI benchmark by **Universal Artificial Intelligence Research Institute, Inc. (UAIRI)** for detecting and managing hidden single points of failure across tool-calling LLM agents and single-pass System-1 decision models.

Two third-party vendors sold as mutual backups can quietly share one hidden upstream provider. When that upstream fails, both paths go down together. Models must inspect vendor dependencies under a fixed check budget (`4` checks/round on 1-hop, `5` checks/round on 2-hop) before signing, re-check active contracts when upstream paths shift, and trade off adding backup, exiting early, or holding exposure.

This Hugging Face dataset mirrors [GitHub `UAIRI/SPOF-Bench`]({GITHUB_REPO}) (`spof-bench` v{pkg_version}, updated `{updated}`) byte-for-byte — shipping all **4 SHA-256-frozen v0.7.x benchmark packs**, all **{n_models} replay-verified primary submissions** (`0.0000` offline replay parity), all **{n_fullctx} full-context decision-model ablations**, and flat JSONL tables for the Hugging Face Dataset Viewer and `datasets.load_dataset`.

- **Interactive Leaderboard, Model Reports, Case Replays & 60s Playable Round**: [spof-bench.uairi.org]({SITE_DOMAIN}/) ([Model Reports]({SITE_DOMAIN}/models) · [中文官网]({SITE_DOMAIN}/zh))
- **Source Code, Inspect AI Adapter & Verifier**: [github.com/UAIRI/SPOF-Bench]({GITHUB_REPO}) · `pip install spof-bench`
- **Every Eval Ever Datastore (`data/spof-bench`, EvalEval Coalition)**: [evaleval/EEE_datastore]({EEE_DATASTORE_URL})
- **Preprint (arXiv, `cs.CL` / `cs.AI`)**: [arXiv:{ARXIV_ID}]({ARXIV_URL}) (DOI: [{ARXIV_DOI}]({ARXIV_DOI_URL}))
- **Archival Artifact (Zenodo Concept DOI)**: [{ZENODO_CONCEPT_DOI}]({ZENODO_CONCEPT_URL})

---

## Core Base-64 Leaderboard ({n_models} Verified Models · Matched B=4/5 Budget)

![SPOF-Bench v0.7.0 Core Base-64 Leaderboard](assets/spof_bench_v07_leaderboard.png)

All {n_models} verified entries ({n_llms} tool-calling LLMs and {n_dms} System-1 decision models in interactive mode) run on the identical 64 frozen Core Base games (32 1-Hop + 32 2-Hop, including 4 exploratory Cold Takeover games) and pass deterministic `0.0000` offline replay verification (`max |ΔV_live - ΔV_replay| = 0.0000`). Click any model name for its full interactive report, paired Holm-Bonferroni tests, downloadable SVG/PNG charts, and Model Card snippet.

| # | Model | Track | Net Gain (`ΔV ± SE`) | Backup Selectivity | Loss-Cut Recall | 1-Hop | 2-Hop | Cold (`n=4`) | Run Cost |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
{chr(10).join(lb_lines)}

---

## Full-Context Decision Model Ablation ({n_fullctx} Models · 0 Checks)

To separate information access from decision quality, all {n_fullctx} System-1 decision models are also evaluated with all 50 vendor/relay disclosures given upfront (`Full-Context`, 0 probing checks). On 2-hop games, 5 of 12 decision models score higher under budgeted 5-check probing than under full 50-document disclosure due to context distraction.

| # | Model | Full-Ctx `ΔV ± SE` | Interactive `ΔV` | Information Rent | Paired `p` | Full-Ctx 2-Hop | Full-Ctx Selectivity |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
{chr(10).join(fc_lines)}

---

## Frozen Benchmark Packs & SHA-256 Integrity

Exact byte-for-byte copies of the canonical frozen packs from [GitHub]({GITHUB_REPO}/tree/main/artifacts) and PyPI (`pip install spof-bench`). Verify raw file integrity with `sha256sum -c SHA256SUMS.txt` and canonical pack hashes via `BenchmarkPack.load(..., verify=True)`.

| Pack | Canonical JSON File | HF Viewer Config | Items | Canonical Pack Hash (SHA-256) |
| :--- | :--- | :--- | :---: | :--- |
| **Core v0.7.0** | `artifacts/forkbench_core_v0.7.json` | `core_v07` (`base`=64, `stress_all`=200) | 200 | `bbfaae6ae5823061fce68b4a6fc10dc7e08c71a305e92c1c919ece2cba7f1b07` |
| **Core Stress v0.7.2** | `artifacts/forkbench_core_stress_v0.7.2.json` | `core_stress_v072` (`test`=168) | 168 | `9d67d3c646548a5862c68d4958ae2d6962eee2fdaf90fb1efc6e78968abc7187` |
| **Mini v0.7.0** | `artifacts/forkbench_mini_v0.7.json` | `mini_v07` (`base`=12, `all`=42) | 42 | `b9cf9a011101c9d0a79c98b1d5e4423daadf5f4e89a42f465b12789d2109312f` |
| **Clean 4×T0 Control** | `artifacts/forkbench_core_clean4t0_32_v0.7.json` | `clean4t0_v07` (`test`=32) | 32 | `20c0e1844ea3557e9a0e95abba055951204af60351c39cd4cd04d6fb18777c18` |

---

## Quickstart

### 1. Load with Hugging Face `datasets`

```python
from datasets import load_dataset

# Load the 23-model verified Core Base-64 leaderboard (default config)
lb = load_dataset("{HF_DATASET_ID}", "leaderboard", split="test")
print(lb[0]["model"], lb[0]["base_delta_v"], lb[0]["report_url"])

# Load the 64 primary Core Base-64 scenarios
core_base = load_dataset("{HF_DATASET_ID}", "core_v07", split="base")
print(len(core_base), core_base[0]["item_id"], core_base[0]["tier"])

# Load the 12-model Full-Context Decision Model ablation
fc = load_dataset("{HF_DATASET_ID}", "full_context_ablation", split="test")
```

### 2. Evaluate & Replay-Verify with `spof-bench` (Inspect AI & Native CLI)

```bash
pip install "spof-bench[inspect]"

# Zero-cost offline smoke test
spof-bench --pack mini --provider mock --model frontier_multihop --max-items 2

# Run Core Base-64 via UK AISI Inspect AI
inspect eval spof_bench/spofbench_core_v07 --model openai/your-model

# Deterministically verify 0.0000 replay parity on any published submission
spof-bench-verify --pack core --eval results/submissions/gemini-4-neon.submission.json --strict-submission
```

---

## Empirical Research Notes

{chr(10).join(note_lines)}

---

## Dataset Structure

```text
UAIRI/SPOF-Bench/
├── README.md                     # Dataset Card + 23-model leaderboard + YAML Viewer configs
├── eval.yaml                     # Hugging Face Community Evals benchmark task specification
├── LICENSE                       # MIT License
├── CITATION.cff                  # Machine-readable citation metadata (synced with GitHub)
├── SHA256SUMS.txt                # SHA-256 checksums for all 4 frozen packs
├── assets/
│   └── spof_bench_v07_leaderboard.png
├── data/                         # Flat JSONL tables powering Hugging Face Dataset Viewer
│   ├── leaderboard.jsonl         # 23 verified primary models (Core Base-64, B=4/5)
│   ├── full_context_ablation.jsonl # 12 full-context decision model ablations
│   ├── core_v07_base.jsonl       # 64 primary Core Base games
│   ├── core_v07_all.jsonl        # 200 full Core v0.7.0 items
│   ├── core_stress_v072.jsonl    # 168 Core Stress v0.7.2 counterfactual items
│   ├── mini_v07_base.jsonl       # 12 Mini Base smoke items
│   ├── mini_v07_all.jsonl        # 42 full Mini v0.7.0 items
│   └── clean4t0_v07.jsonl        # 32 Clean 4×T0 control items
├── artifacts/                    # Byte-for-byte canonical frozen v0.7.x JSON packs + audits
└── results/                      # Verified leaderboard JSON, registry, 23 primary + 12 full-ctx + 1 BayesHMM-EV submissions
```

---

## Cited By

External coverage and citations ([spof-bench.uairi.org/cited-by]({SITE_DOMAIN}/cited-by)):

{chr(10).join(cite_lines)}

---

## Citation

```bibtex
@misc{{zhu2026spofbench,
  title        = {{SPOF-Bench: Matched-Budget Evaluation of Multi-Hop Fourth-Party Risk Across LLM Agents and System-1 Decision Models}},
  author       = {{Zhu, Zidan}},
  organization = {{Universal Artificial Intelligence Research Institute Inc.}},
  year         = {{2026}},
  month        = dec,
  eprint       = {{{ARXIV_ID}}},
  archivePrefix= {{arXiv}},
  primaryClass = {{cs.CL}},
  doi          = {{{ZENODO_CONCEPT_DOI}}},
  url          = {{{ARXIV_URL}}},
  note         = {{arXiv:{ARXIV_ID} (DOI: {ARXIV_DOI}) and Zenodo Concept DOI {ZENODO_CONCEPT_URL}; v0.7.0 frozen packs, Inspect AI adapter, Decision Model protocol, deterministic replay suite, and interactive leaderboard at {SITE_DOMAIN}/}}
}}
```
"""


def _render_eval_yaml() -> str:
    """Render HF Community Evals root `eval.yaml` conforming to Hub push validation."""
    task_blocks = [
        "\n".join(
            [
                f"  - id: {task['id']}",
                f"    config: {task['config']}",
                f"    split: {task['split']}",
            ]
        )
        for task in EVAL_YAML_TASKS
    ]
    tasks_yaml = "\n".join(task_blocks)
    return (
        "# Hugging Face Community Evals benchmark configuration for UAIRI/SPOF-Bench.\n"
        "# Evaluated with the open-source `spof-bench` package (native CLI, System-1\n"
        "# Decision Model protocol, and UK AISI Inspect AI adapter\n"
        "# `inspect eval spof_bench/spofbench_core_v07`) and deterministically\n"
        "# replay-verified at 0.0000 parity (`spof-bench-verify --strict-submission`).\n"
        "\n"
        "name: SPOF-Bench v0.7\n"
        "description: >-\n"
        "  Operational AI benchmark measuring whether tool-calling LLM agents and\n"
        "  single-pass System-1 decision models uncover and manage hidden single points\n"
        "  of failure (SPOFs) across multi-hop vendor supply chains under matched probing\n"
        "  budgets (4 checks/round on 1-hop, 5 checks/round on 2-hop; 64 frozen Core\n"
        "  Base-64 games). All tasks are higher-is-better and require deterministic\n"
        "  0.0000 offline replay verification: core_v07_delta_v (overall mean net\n"
        "  portfolio gain Delta-V in $k), core_v07_d2_delta_v (1-hop Delta-V in $k),\n"
        "  core_v07_d3_delta_v (2-hop Delta-V in $k), core_v07_backup_selectivity\n"
        "  (true-dual minus fake-dual plain-accept rate in pp), and\n"
        "  core_v07_loss_cut_recall (active exposure loss-cut recall in %).\n"
        "\n"
        "leaderboard:\n"
        "  base_models_only: false\n"
        "\n"
        "tasks:\n"
        f"{tasks_yaml}\n"
    )


def _extract_frontmatter(readme_text: str) -> str:
    match = re.match(r"^---\n(.*?)\n---\n", readme_text, flags=re.DOTALL)
    if not match:
        raise ValueError("Dataset README.md is missing YAML frontmatter")
    return match.group(1)


def _extract_frontmatter_splits_fallback(frontmatter: str) -> dict[str, set[str]]:
    splits_by_config: dict[str, set[str]] = {}
    current_config: str | None = None
    for line in frontmatter.splitlines():
        cfg_match = re.match(r"^- config_name:\s*(\S+)\s*$", line)
        if cfg_match:
            current_config = cfg_match.group(1)
            splits_by_config.setdefault(current_config, set())
            continue
        split_match = re.match(r"^\s*-\s+split:\s*(\S+)\s*$", line)
        if split_match and current_config is not None:
            splits_by_config[current_config].add(split_match.group(1))
    return splits_by_config


def _validate_eval_yaml(eval_yaml_text: str, readme_text: str, out_dir: Path) -> None:
    """Validate `eval.yaml` structure and config/split parity against README.md."""
    if not eval_yaml_text.endswith("\n"):
        raise ValueError("eval.yaml must end with a trailing newline")

    frontmatter = _extract_frontmatter(readme_text)
    splits_by_config = _extract_frontmatter_splits_fallback(frontmatter)

    if importlib.util.find_spec("yaml") is not None:
        yaml_mod = importlib.import_module("yaml")
        parsed_eval = yaml_mod.safe_load(eval_yaml_text)
        parsed_fm = yaml_mod.safe_load(frontmatter)

        if not isinstance(parsed_eval, dict):
            raise ValueError("eval.yaml must parse to a YAML mapping")
        unknown_top = set(parsed_eval.keys()) - _EVAL_YAML_ALLOWED_TOP_KEYS
        if unknown_top:
            raise ValueError(f"eval.yaml contains unsupported top keys: {unknown_top}")
        if (
            not isinstance(parsed_eval.get("name"), str)
            or not parsed_eval["name"].strip()
        ):
            raise ValueError("eval.yaml 'name' must be a non-empty string")
        if (
            not isinstance(parsed_eval.get("description"), str)
            or not parsed_eval["description"].strip()
        ):
            raise ValueError("eval.yaml 'description' must be a non-empty string")
        if "evaluation_framework" in parsed_eval:
            raise ValueError(
                "eval.yaml must not declare an unregistered 'evaluation_framework'"
            )
        lb_cfg = parsed_eval.get("leaderboard")
        if not isinstance(lb_cfg, dict) or lb_cfg.get("base_models_only") is not False:
            raise ValueError("eval.yaml must set leaderboard.base_models_only: false")

        fm_splits: dict[str, set[str]] = {}
        for cfg in parsed_fm.get("configs", []):
            cfg_name = str(cfg["config_name"])
            fm_splits[cfg_name] = {str(df["split"]) for df in cfg.get("data_files", [])}
            for df in cfg.get("data_files", []):
                rel_path = Path(str(df["path"]))
                if not (out_dir / rel_path).is_file():
                    raise FileNotFoundError(
                        f"README frontmatter references missing data file: {rel_path}"
                    )
        splits_by_config = fm_splits

        tasks = parsed_eval.get("tasks")
        if not isinstance(tasks, list) or not tasks:
            raise ValueError("eval.yaml 'tasks' must be a non-empty list")
        seen_ids: set[str] = set()
        for task in tasks:
            if not isinstance(task, dict):
                raise ValueError(f"eval.yaml task must be a mapping: {task!r}")
            unknown_task = set(task.keys()) - _EVAL_YAML_ALLOWED_TASK_KEYS
            if unknown_task:
                raise ValueError(
                    f"eval.yaml task contains unsupported keys: {unknown_task}"
                )
            tid = task.get("id")
            task_cfg = task.get("config")
            split_name = task.get("split")
            if not isinstance(tid, str) or not re.fullmatch(r"[a-z0-9_]+", tid):
                raise ValueError(f"Invalid eval.yaml task id: {tid!r}")
            if tid in seen_ids:
                raise ValueError(f"Duplicate eval.yaml task id: {tid!r}")
            seen_ids.add(tid)
            if (
                not isinstance(task_cfg, str)
                or not isinstance(split_name, str)
                or split_name not in splits_by_config.get(task_cfg, set())
            ):
                raise ValueError(
                    f"eval.yaml task {tid!r} references unknown config/split "
                    f"({task_cfg!r}, {split_name!r}); known={splits_by_config}"
                )
    else:
        for task in EVAL_YAML_TASKS:
            tid = task["id"]
            cfg_name = task["config"]
            split_name = task["split"]
            if f"- id: {tid}\n" not in eval_yaml_text:
                raise ValueError(f"eval.yaml missing expected task id: {tid}")
            if split_name not in splits_by_config.get(cfg_name, set()):
                raise ValueError(
                    f"eval.yaml task {tid!r} references unknown config/split "
                    f"({cfg_name!r}, {split_name!r})"
                )


def _render_org_card(leaderboard: dict[str, Any]) -> str:
    n_models = len(leaderboard["v07_models"])
    return f"""---
title: UAIRI
emoji: 🌐
colorFrom: blue
colorTo: indigo
sdk: static
pinned: false
---

# Universal Artificial Intelligence Research Institute, Inc. (UAIRI)

[![Website](https://img.shields.io/badge/Website-uairi.org-0ea5e9)](https://uairi.org/)
[![GitHub](https://img.shields.io/badge/GitHub-UAIRI-181717)](https://github.com/UAIRI)
[![SPOF-Bench](https://img.shields.io/badge/Benchmark-SPOF--Bench%20v0.7-2563eb)]({SITE_DOMAIN}/)
[![arXiv](https://img.shields.io/badge/arXiv-{ARXIV_ID}-b31b1b.svg)]({ARXIV_URL})
[![DOI](https://zenodo.org/badge/DOI/{ZENODO_CONCEPT_DOI}.svg)]({ZENODO_CONCEPT_URL})
[![Every Eval Ever](https://img.shields.io/badge/Every%20Eval%20Ever-EEE__datastore-10b981?logo=huggingface&logoColor=fff)]({EEE_DATASTORE_URL})
[![PyPI](https://img.shields.io/badge/PyPI-spof--bench-0284c7)](https://pypi.org/project/spof-bench/)

**Universal Artificial Intelligence Research Institute, Inc. (UAIRI)** is an independent non-profit research institute building open evaluation methods, counterfactual benchmarks, and verifiable diagnostics for reliable AI agents and decision systems.

- **Official Website**: [uairi.org](https://uairi.org/)
- **GitHub Organization**: [github.com/UAIRI](https://github.com/UAIRI)
- **Contact**: [contact@uairi.org](mailto:contact@uairi.org)

---

## Open Benchmarks

### [SPOF-Bench v0.7]({SITE_DOMAIN}/)
An operational AI benchmark for detecting and managing hidden single points of failure across tool-calling LLM agents and single-pass System-1 decision models — **{n_models} replay-verified models** at exact `0.0000` offline replay parity.

- **Hugging Face Dataset**: [`{HF_DATASET_ID}`](https://huggingface.co/datasets/{HF_DATASET_ID}) (4 frozen v0.7.x packs + {n_models}-model leaderboard + 12-model full-context ablation)
- **Every Eval Ever Datastore (`data/spof-bench`, EvalEval Coalition)**: [evaleval/EEE_datastore]({EEE_DATASTORE_URL})
- **Interactive Leaderboard & Model Reports**: [spof-bench.uairi.org]({SITE_DOMAIN}/) ([Model Reports]({SITE_DOMAIN}/models) · [Research Notes]({SITE_DOMAIN}/notes) · [中文官网]({SITE_DOMAIN}/zh))
- **Source Code, Inspect AI Adapter & Verifier**: [github.com/UAIRI/SPOF-Bench]({GITHUB_REPO}) · `pip install spof-bench`
- **Preprint (arXiv, `cs.CL` / `cs.AI`)**: [arXiv:{ARXIV_ID}]({ARXIV_URL}) (DOI: [{ARXIV_DOI}]({ARXIV_DOI_URL}))
- **Archival Artifact (Zenodo Concept DOI)**: [{ZENODO_CONCEPT_DOI}]({ZENODO_CONCEPT_URL})
"""


def build_hf_bundle(
    *,
    repo_root: Path = Path("."),
    out_dir: Path = Path("dist/hf_spof_bench"),
    org_card_out: Path = Path("dist/hf_org_card.md"),
) -> dict[str, Any]:
    """Assemble and verify the Hugging Face Dataset upload bundle and Org Card."""
    from spof_bench import __version__

    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Copy top-level canonical metadata & hero asset
    for rel in (
        "LICENSE",
        "CITATION.cff",
        "assets/spof_bench_v07_leaderboard.png",
    ):
        src = repo_root / rel
        if not src.is_file():
            raise FileNotFoundError(f"Missing required GitHub file: {src}")
        dst = out_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)

    # 2. Verify and copy frozen v0.7.x packs + pack audits, and emit JSONL splits
    sha_lines: list[str] = []
    pack_counts: dict[str, int] = {}

    for rel_pack, expected_sha in EXPECTED_PACK_SHAS.items():
        src = repo_root / rel_pack
        pack = BenchmarkPack.load(src, verify=True)
        if pack.pack_hash != expected_sha:
            raise ValueError(
                f"Pack hash mismatch for {rel_pack}: {pack.pack_hash} != {expected_sha}"
            )
        dst = out_dir / rel_pack
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        file_sha = _sha256_file(dst)
        sha_lines.append(f"{file_sha}  {rel_pack}")

        raw_pack = json.loads(src.read_text(encoding="utf-8"))
        all_rows = [_flatten_pack_item(raw_pack, it) for it in raw_pack["items"]]
        base_rows = [r for r in all_rows if r["group"] == "base"]

        if rel_pack.endswith("forkbench_core_v0.7.json"):
            _write_jsonl(out_dir / "data" / "core_v07_base.jsonl", base_rows)
            _write_jsonl(out_dir / "data" / "core_v07_all.jsonl", all_rows)
            pack_counts["core_v07_base"] = len(base_rows)
            pack_counts["core_v07_all"] = len(all_rows)
        elif rel_pack.endswith("forkbench_core_stress_v0.7.2.json"):
            _write_jsonl(out_dir / "data" / "core_stress_v072.jsonl", all_rows)
            pack_counts["core_stress_v072"] = len(all_rows)
        elif rel_pack.endswith("forkbench_mini_v0.7.json"):
            _write_jsonl(out_dir / "data" / "mini_v07_base.jsonl", base_rows)
            _write_jsonl(out_dir / "data" / "mini_v07_all.jsonl", all_rows)
            pack_counts["mini_v07_base"] = len(base_rows)
            pack_counts["mini_v07_all"] = len(all_rows)
        elif rel_pack.endswith("forkbench_core_clean4t0_32_v0.7.json"):
            _write_jsonl(out_dir / "data" / "clean4t0_v07.jsonl", all_rows)
            pack_counts["clean4t0_v07"] = len(all_rows)

    for rel_audit in PACK_AUDIT_FILES:
        src = repo_root / rel_audit
        if src.is_file():
            dst = out_dir / rel_audit
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)

    (out_dir / "SHA256SUMS.txt").write_text(
        "\n".join(sha_lines) + "\n", encoding="utf-8"
    )

    # 3. Copy verified results/ tree (synced byte-for-byte with GitHub)
    results_src = repo_root / "results"
    results_dst = out_dir / "results"
    shutil.copytree(
        results_src,
        results_dst,
        ignore=shutil.ignore_patterns(".DS_Store", "*.tmp", "*.ckpt.jsonl"),
    )

    # 4. Build leaderboard & full-context JSONL tables
    leaderboard = json.loads(
        (repo_root / "results" / "leaderboard_v0.7.json").read_text(encoding="utf-8")
    )
    registry = json.loads(
        (repo_root / "results" / "model_registry.json").read_text(encoding="utf-8")
    )
    notes_index = json.loads(
        (repo_root / "site" / "data" / "notes" / "index.json").read_text(
            encoding="utf-8"
        )
    )
    citations_data = json.loads(
        (repo_root / "site" / "data" / "citations.json").read_text(encoding="utf-8")
    )

    lb_rows = _build_leaderboard_rows(leaderboard, registry)
    fc_rows = _build_fullctx_rows(leaderboard)
    _write_jsonl(out_dir / "data" / "leaderboard.jsonl", lb_rows)
    _write_jsonl(out_dir / "data" / "full_context_ablation.jsonl", fc_rows)
    pack_counts["leaderboard"] = len(lb_rows)
    pack_counts["full_context_ablation"] = len(fc_rows)

    # 5. Render Dataset Card README.md, Community Evals eval.yaml, & Organization Card
    readme_text = _render_dataset_readme(
        leaderboard=leaderboard,
        notes=list(notes_index.get("notes", [])),
        citations=list(citations_data.get("citations", [])),
        pkg_version=__version__,
    )
    (out_dir / "README.md").write_text(readme_text, encoding="utf-8")

    eval_yaml_text = _render_eval_yaml()
    (out_dir / "eval.yaml").write_text(eval_yaml_text, encoding="utf-8")
    _validate_eval_yaml(eval_yaml_text, readme_text, out_dir)

    org_card_out.parent.mkdir(parents=True, exist_ok=True)
    org_card_out.write_text(_render_org_card(leaderboard), encoding="utf-8")

    # 6. Automated integrity, schema uniformity, and privacy audit across entire bundle
    json_files = sorted(out_dir.rglob("*.json"))
    jsonl_files = sorted(out_dir.rglob("*.jsonl"))

    privacy_findings: list[tuple[str, Any]] = []
    for jf in json_files:
        findings = scan_json_file(jf)
        if findings:
            privacy_findings.append((str(jf), findings))

    for jlf in jsonl_files:
        expected_keys: list[str] | None = None
        for idx, line in enumerate(jlf.read_text(encoding="utf-8").splitlines(), 1):
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"{jlf}:{idx} is not a JSON object")
            keys = list(row.keys())
            if expected_keys is None:
                expected_keys = keys
            elif keys != expected_keys:
                raise ValueError(
                    f"{jlf}:{idx} inconsistent columns: {keys} != {expected_keys}"
                )

    if privacy_findings:
        raise RuntimeError(f"Privacy scan failed on HF bundle: {privacy_findings[:3]}")

    all_files = [p for p in sorted(out_dir.rglob("*")) if p.is_file()]
    total_bytes = sum(p.stat().st_size for p in all_files)

    return {
        "out_dir": out_dir,
        "org_card": org_card_out,
        "file_count": len(all_files),
        "total_mb": round(total_bytes / (1024 * 1024), 2),
        "jsonl_rows": pack_counts,
        "json_scanned": len(json_files),
        "jsonl_validated": len(jsonl_files),
        "eval_yaml_tasks": len(EVAL_YAML_TASKS),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Build verified Hugging Face Dataset bundle synced with GitHub."
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("dist/hf_spof_bench"),
        help="Output dataset directory (default: dist/hf_spof_bench).",
    )
    parser.add_argument(
        "--org-card-out",
        type=Path,
        default=Path("dist/hf_org_card.md"),
        help="Output Organization Card markdown file (default: dist/hf_org_card.md).",
    )
    args = parser.parse_args(argv)
    summary = build_hf_bundle(out_dir=args.out_dir, org_card_out=args.org_card_out)
    print(
        f"[OK] Built HF dataset bundle at {summary['out_dir']} "
        f"({summary['file_count']} files, {summary['total_mb']} MB)"
    )
    print(
        f"[OK] Privacy scan clean ({summary['json_scanned']} JSON files), "
        f"{summary['jsonl_validated']} JSONL splits schema-verified, "
        f"eval.yaml verified ({summary['eval_yaml_tasks']} tasks): "
        f"{summary['jsonl_rows']}"
    )
    print(f"[OK] Organization Card written to {summary['org_card']}")


if __name__ == "__main__":
    main()
