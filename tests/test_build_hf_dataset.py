"""Tests for scripts/build_hf_dataset.py and HF Community Evals eval.yaml generation."""

from __future__ import annotations

import importlib
import importlib.util
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import build_hf_dataset  # noqa: E402


def test_build_hf_bundle_emits_valid_eval_yaml(tmp_path: Path) -> None:
    out_dir = tmp_path / "hf_spof_bench"
    org_card = tmp_path / "hf_org_card.md"

    summary = build_hf_dataset.build_hf_bundle(
        repo_root=REPO_ROOT,
        out_dir=out_dir,
        org_card_out=org_card,
    )

    eval_yaml_path = out_dir / "eval.yaml"
    readme_path = out_dir / "README.md"
    assert eval_yaml_path.is_file()
    assert readme_path.is_file()
    assert org_card.is_file()
    assert summary["eval_yaml_tasks"] == len(build_hf_dataset.EVAL_YAML_TASKS)

    eval_text = eval_yaml_path.read_text(encoding="utf-8")
    readme_text = readme_path.read_text(encoding="utf-8")
    org_card_text = org_card.read_text(encoding="utf-8")

    # Root README structure lists eval.yaml
    assert "eval.yaml" in readme_text

    # Dataset Card frontmatter & badges parity with GitHub + HF Paper Page linking
    frontmatter = build_hf_dataset._extract_frontmatter(readme_text)
    assert "- arxiv:2612.46406" in frontmatter
    assert "img.shields.io/badge/arXiv-2612.46406-b31b1b.svg" in readme_text
    assert (
        "img.shields.io/badge/Every%20Eval%20Ever-EEE__datastore-10b981" in readme_text
    )
    assert "img.shields.io/badge/Inspect%20AI-Compatible-a78bfa.svg" in readme_text
    assert (
        "License-MIT-34d399.svg)](https://github.com/UAIRI/SPOF-Bench/blob/main/LICENSE)<br>"
        in readme_text
    )
    assert "By-UAIRI" not in readme_text
    assert "https://huggingface.co/datasets/evaleval/EEE_datastore" in readme_text
    assert "Archival Artifact (Zenodo Concept DOI)" in readme_text
    assert "Preprint & Archival Artifact (Zenodo Concept DOI)" not in readme_text
    bib_match = re.search(r"```bibtex\n(.*?)\n```", readme_text, flags=re.S)
    assert bib_match is not None
    bib_text = bib_match.group(1)
    assert "author        = {Zidan Zhu}," in bib_text
    assert "eprint        = {2612.46406}," in bib_text
    assert "doi           = {10.48550/arXiv.2612.46406}," in bib_text
    assert "10.5281/zenodo.25221039" not in bib_text

    # Org Card badges & deduplicated links parity
    assert "img.shields.io/badge/arXiv-2612.46406-b31b1b.svg" in org_card_text
    assert (
        "img.shields.io/badge/Every%20Eval%20Ever-EEE__datastore-10b981"
        in org_card_text
    )
    assert "By-UAIRI" not in org_card_text
    assert "https://huggingface.co/datasets/evaleval/EEE_datastore" in org_card_text
    assert "Archival Artifact (Zenodo Concept DOI)" in org_card_text
    assert "Preprint & Archival Artifact (Zenodo Concept DOI)" not in org_card_text

    # Unregistered evaluation_framework must not be emitted (fails HF push hook)
    assert "\nevaluation_framework:" not in eval_text
    assert "name: SPOF-Bench v0.7\n" in eval_text
    assert "leaderboard:\n  base_models_only: false\n" in eval_text

    # Primary headline task must be listed first for default leaderboard selection
    task_ids = re.findall(r"^\s*-\s+id:\s*(\S+)\s*$", eval_text, flags=re.MULTILINE)
    assert task_ids == [
        "core_v07_delta_v",
        "core_v07_d2_delta_v",
        "core_v07_d3_delta_v",
        "core_v07_backup_selectivity",
        "core_v07_loss_cut_recall",
    ]

    # Every task references an existing README frontmatter config/split and JSONL file
    splits = build_hf_dataset._extract_frontmatter_splits_fallback(frontmatter)
    for task in build_hf_dataset.EVAL_YAML_TASKS:
        assert task["split"] in splits.get(task["config"], set())
    assert (out_dir / "data" / "core_v07_base.jsonl").is_file()

    # Full YAML parse check whenever PyYAML is installed
    if importlib.util.find_spec("yaml") is not None:
        yaml_mod = importlib.import_module("yaml")
        parsed_fm = yaml_mod.safe_load(frontmatter)
        assert "arxiv:2612.46406" in parsed_fm["tags"]
        parsed = yaml_mod.safe_load(eval_text)
        assert parsed["name"] == "SPOF-Bench v0.7"
        assert parsed["leaderboard"] == {"base_models_only": False}
        assert [t["id"] for t in parsed["tasks"]] == task_ids
        assert all(
            t["config"] == "core_v07" and t["split"] == "base" for t in parsed["tasks"]
        )


def test_sync_hf_workflow_includes_eval_yaml() -> None:
    workflow_text = (
        REPO_ROOT / ".github" / "workflows" / "sync-hf-dataset.yml"
    ).read_text(encoding="utf-8")
    assert '"eval.yaml"' in workflow_text
    assert "dist/hf_spof_bench/eval.yaml" in workflow_text
