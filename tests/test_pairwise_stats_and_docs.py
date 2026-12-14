"""Regression tests for shared pairwise_stats computation and submission guide doc parity."""

from __future__ import annotations

import json
import math
from pathlib import Path

from spof_bench.pairwise_stats import (
    holm_adjust,
    rebuild_pairwise_choice_a_from_submissions,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
LEADERBOARD_PATH = REPO_ROOT / "results" / "leaderboard_v0.7.json"
SUBMISSIONS_DIR = REPO_ROOT / "results" / "submissions"

PUBLIC_SUBMISSION_GUIDES: tuple[str, ...] = (
    "README.md",
    "README.zh-CN.md",
    "README.ja.md",
    "README.fr.md",
    "CONTRIBUTING.md",
    "docs/submission_guide.md",
    "site/submit.html",
    "site/llms-full.txt",
    ".github/PULL_REQUEST_TEMPLATE.md",
)

SUBMISSION_WORKFLOWS: tuple[str, ...] = (
    ".github/workflows/ci.yml",
    ".github/workflows/release.yml",
)

METHODOLOGY_JS_REQUIRED_FIELDS: tuple[str, ...] = (
    "pair_key",
    "pair_kind",
    "model_a",
    "model_b",
    "dv_diff",
    "dv_se",
    "dv_t",
    "dv_p",
    "dv_p_holm_m2",
    "trapsel_diff_pp",
    "trapsel_p",
    "trapsel_p_holm_m2",
    "dv_p_holm_all_pairs",
    "trapsel_p_holm_all_pairs",
    "dv_p_holm_all",
    "dv_p_holm_6pairs",
    "trapsel_p_holm_6pairs",
    "dv_p_holm_family",
    "trapsel_p_holm_family",
)


def test_all_public_guides_and_workflows_document_strict_submission() -> None:
    """Every public submission guide and CI/release workflow must reference --strict-submission."""
    for rel_path in PUBLIC_SUBMISSION_GUIDES + SUBMISSION_WORKFLOWS:
        path = REPO_ROOT / rel_path
        assert path.is_file(), f"Expected file {rel_path} to exist"
        text = path.read_text(encoding="utf-8")
        assert "--strict-submission" in text, (
            f"{rel_path} must document/use --strict-submission"
        )

    for rel_path in ("docs/submission_guide.md", ".github/PULL_REQUEST_TEMPLATE.md"):
        text = (REPO_ROOT / rel_path).read_text(encoding="utf-8").lower()
        assert "privacy" in text, (
            f"{rel_path} must note that --strict-submission runs privacy scanning"
        )

    for rel_path in SUBMISSION_WORKFLOWS:
        text = (REPO_ROOT / rel_path).read_text(encoding="utf-8")
        assert "spof-bench-privacy-check" in text, (
            f"{rel_path} must retain standalone spof-bench-privacy-check step"
        )
        assert "site/data/**/*.json" in text
        assert "results/leaderboard_v0.7.json" in text
        assert 'spof-bench-verify --pack core --eval "$f" --strict-submission' in text


def test_holm_adjust_properties() -> None:
    """holm_adjust preserves length, monotonicity, and [p_raw, 1.0] bounds."""
    assert holm_adjust([]) == []
    raw = [0.001, 0.04, 0.03, 0.5]
    adj = holm_adjust(raw)
    assert len(adj) == len(raw)
    for r, a in zip(raw, adj, strict=True):
        assert r - 1e-5 <= a <= 1.0
    # Smallest p=0.001 * 4 = 0.004; second smallest p=0.03 * 3 = 0.09; third p=0.04 * 2 = 0.08 -> clamped to 0.09
    assert adj == [0.004, 0.09, 0.09, 0.5]


def test_pairwise_choice_a_completeness_determinism_and_parity() -> None:
    """rebuild_pairwise_choice_a_from_submissions produces deterministic N*(N-1)/2 rows covering all v07_models."""
    lb = json.loads(LEADERBOARD_PATH.read_text(encoding="utf-8"))
    models = lb["v07_models"]
    n_models = len(models)
    expected_pairs = n_models * (n_models - 1) // 2

    # Existing leaderboard pairwise_choice_a must cover all v07_models
    existing_rows = lb["pairwise_choice_a"]
    assert len(existing_rows) == expected_pairs

    rebuilt_1 = rebuild_pairwise_choice_a_from_submissions(
        models, submissions_dir=SUBMISSIONS_DIR
    )
    rebuilt_2 = rebuild_pairwise_choice_a_from_submissions(
        models, submissions_dir=SUBMISSIONS_DIR
    )
    assert rebuilt_1 == rebuilt_2, "Pairwise stats computation must be deterministic"
    assert len(rebuilt_1) == expected_pairs

    # Every model in v07_models must appear in exactly N-1 pairs
    counts: dict[str, int] = {m["key"]: 0 for m in models}
    seen_pairs: set[str] = set()
    existing_by_key = {r["pair_key"]: r for r in existing_rows}

    for row in rebuilt_1:
        for field in METHODOLOGY_JS_REQUIRED_FIELDS:
            assert field in row, (
                f"Missing required field {field!r} in {row['pair_key']}"
            )
        pk = row["pair_key"]
        assert pk not in seen_pairs
        seen_pairs.add(pk)
        ka, kb = pk.split("__vs__")
        counts[ka] += 1
        counts[kb] += 1
        assert row["pair_kind"] in ("llm", "dm", "cross")

        # Finite values and valid p-value bounds
        for num_field in (
            "dv_diff",
            "dv_se",
            "dv_t",
            "dv_p",
            "dv_p_holm_m2",
            "trapsel_diff_pp",
            "trapsel_p",
            "trapsel_p_holm_m2",
            "dv_p_holm_all_pairs",
            "trapsel_p_holm_all_pairs",
            "dv_p_holm_family",
            "trapsel_p_holm_family",
        ):
            val = float(row[num_field])
            assert math.isfinite(val), f"Non-finite {num_field} in {pk}: {val!r}"

        assert 0.0 <= row["dv_p"] <= 1.0
        assert 0.0 <= row["trapsel_p"] <= 1.0
        assert row["dv_p"] - 1e-5 <= row["dv_p_holm_all_pairs"] <= 1.0
        assert row["dv_p"] - 1e-5 <= row["dv_p_holm_family"] <= 1.0
        assert row["trapsel_p"] - 1e-5 <= row["trapsel_p_holm_all_pairs"] <= 1.0
        assert row["trapsel_p"] - 1e-5 <= row["trapsel_p_holm_family"] <= 1.0

        # Exact parity with existing paired t-test statistics in leaderboard_v0.7.json
        if pk in existing_by_key:
            ref = existing_by_key[pk]
            assert row["dv_diff"] == ref["dv_diff"]
            assert row["dv_se"] == ref["dv_se"]
            assert abs(row["dv_t"] - ref["dv_t"]) <= 0.011
            assert abs(row["dv_p"] - ref["dv_p"]) <= 1e-5
            assert abs(row["trapsel_diff_pp"] - ref["trapsel_diff_pp"]) <= 0.11

    assert all(c == n_models - 1 for c in counts.values()), counts
