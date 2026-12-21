"""Regression tests for --strict-submission documentation and workflow parity."""

from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

PUBLIC_SUBMISSION_GUIDES: tuple[str, ...] = (
    "README.md",
    "README.zh-CN.md",
    "README.ja.md",
    "README.fr.md",
    "CONTRIBUTING.md",
    "AGENTS.md",
    "docs/submission_guide.md",
    "site/submit.html",
    "site/llms-full.txt",
    ".github/PULL_REQUEST_TEMPLATE.md",
)

SUBMISSION_WORKFLOWS: tuple[str, ...] = (
    ".github/workflows/ci.yml",
    ".github/workflows/release.yml",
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
        assert "results/baselines/*.json" in text
        assert "subs=(results/submissions/*.submission.json)" in text
        assert "fullctx_subs=(results/submissions_fullctx/*.submission.json)" in text
        assert (
            'spof-bench-verify --pack core --eval "${subs[@]}" --strict-submission --workers 4'
            in text
        )
        assert (
            'spof-bench-verify --pack core --eval "${fullctx_subs[@]}" '
            "--strict-submission --allow-full-context --workers 4" in text
        )
