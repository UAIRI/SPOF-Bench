"""Tests for scripts/check_release_version.py, .github/workflows/release.yml, and AGENTS.md."""

from __future__ import annotations

import importlib.util
import re
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "scripts" / "check_release_version.py"
RELEASE_WORKFLOW_PATH = REPO_ROOT / ".github" / "workflows" / "release.yml"
AGENTS_MD_PATH = REPO_ROOT / "AGENTS.md"

SHA_PIN_RE = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+@[0-9a-f]{40}$")


def _load_version_checker():
    spec = importlib.util.spec_from_file_location("check_release_version", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_mock_repo(
    tmp_path: Path,
    *,
    pyproject_version: str = "0.7.2",
    citation_version: str = "0.7.2",
    spof_init_content: str | None = None,
    forkbench_init_content: str | None = "from spof_bench import __version__\n",
) -> Path:
    tmp_path.mkdir(parents=True, exist_ok=True)
    (tmp_path / "pyproject.toml").write_text(
        f'[project]\nname = "spof-bench"\nversion = "{pyproject_version}"\n',
        encoding="utf-8",
    )
    (tmp_path / "CITATION.cff").write_text(
        f'cff-version: 1.2.0\ntitle: "SPOF-Bench"\nversion: "{citation_version}"\n',
        encoding="utf-8",
    )
    spof_dir = tmp_path / "src" / "spof_bench"
    spof_dir.mkdir(parents=True, exist_ok=True)
    if spof_init_content is None:
        spof_init_content = f'__version__ = "{pyproject_version}"\n'
    (spof_dir / "__init__.py").write_text(spof_init_content, encoding="utf-8")

    if forkbench_init_content is not None:
        fb_dir = tmp_path / "src" / "forkbench"
        fb_dir.mkdir(parents=True, exist_ok=True)
        (fb_dir / "__init__.py").write_text(forkbench_init_content, encoding="utf-8")
    return tmp_path


def test_check_release_version_passes_on_repository() -> None:
    """check_release_version.py must pass on the real repository with and without a matching tag."""
    checker = _load_version_checker()
    version = checker.read_pyproject_version(REPO_ROOT)

    assert checker.check_release_versions(root=REPO_ROOT) == []
    assert checker.check_release_versions(root=REPO_ROOT, tag=f"v{version}") == []

    proc = subprocess.run(
        [sys.executable, str(SCRIPT_PATH), "--tag", f"v{version}"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout}"
    assert "[OK]" in proc.stdout


def test_check_release_version_fails_on_citation_mismatch(tmp_path: Path) -> None:
    checker = _load_version_checker()
    repo = _write_mock_repo(
        tmp_path, pyproject_version="0.7.2", citation_version="0.7.0"
    )
    errors = checker.check_release_versions(
        root=repo, tag="v0.7.2", check_runtime_import=False
    )
    assert any("CITATION.cff" in err for err in errors), errors


def test_check_release_version_fails_on_spof_bench_init_issues(tmp_path: Path) -> None:
    checker = _load_version_checker()

    repo_mismatch = _write_mock_repo(
        tmp_path / "mismatch",
        pyproject_version="0.7.2",
        citation_version="0.7.2",
        spof_init_content='__version__ = "0.7.1"\n',
    )
    errors = checker.check_release_versions(
        root=repo_mismatch, tag="v0.7.2", check_runtime_import=False
    )
    assert any("src/spof_bench/__init__.py" in err for err in errors), errors

    repo_missing_attr = _write_mock_repo(
        tmp_path / "missing_attr",
        pyproject_version="0.7.2",
        citation_version="0.7.2",
        spof_init_content="x = 1\n",
    )
    errors = checker.check_release_versions(
        root=repo_missing_attr, tag="v0.7.2", check_runtime_import=False
    )
    assert any("src/spof_bench/__init__.py" in err for err in errors), errors

    repo_missing_file = _write_mock_repo(
        tmp_path / "missing_file",
        pyproject_version="0.7.2",
        citation_version="0.7.2",
    )
    (repo_missing_file / "src" / "spof_bench" / "__init__.py").unlink()
    errors = checker.check_release_versions(
        root=repo_missing_file, tag="v0.7.2", check_runtime_import=False
    )
    assert any("src/spof_bench/__init__.py" in err for err in errors), errors


def test_check_release_version_fails_on_forkbench_shim_mismatch_or_missing_reexport(
    tmp_path: Path,
) -> None:
    checker = _load_version_checker()

    repo_mismatch = _write_mock_repo(
        tmp_path / "fb_mismatch",
        pyproject_version="0.7.2",
        citation_version="0.7.2",
        forkbench_init_content='__version__ = "0.7.1"\n',
    )
    errors = checker.check_release_versions(
        root=repo_mismatch, tag="v0.7.2", check_runtime_import=False
    )
    assert any("src/forkbench/__init__.py" in err for err in errors), errors

    repo_broken = _write_mock_repo(
        tmp_path / "fb_broken",
        pyproject_version="0.7.2",
        citation_version="0.7.2",
        forkbench_init_content="import spof_bench\n",
    )
    errors = checker.check_release_versions(
        root=repo_broken, tag="v0.7.2", check_runtime_import=False
    )
    assert any("src/forkbench/__init__.py" in err for err in errors), errors


def test_check_release_version_fails_on_tag_mismatch_and_invalid_tag(
    tmp_path: Path,
) -> None:
    checker = _load_version_checker()
    repo = _write_mock_repo(
        tmp_path, pyproject_version="0.7.2", citation_version="0.7.2"
    )

    mismatch_errors = checker.check_release_versions(
        root=repo, tag="v0.7.3", check_runtime_import=False
    )
    assert any("Git tag" in err for err in mismatch_errors), mismatch_errors

    invalid_errors = checker.check_release_versions(
        root=repo, tag="0.7.2", check_runtime_import=False
    )
    assert any("SemVer" in err for err in invalid_errors), invalid_errors

    proc = subprocess.run(
        [sys.executable, str(SCRIPT_PATH), "--root", str(repo), "--tag", "v0.7.3"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode != 0


@pytest.mark.parametrize(
    "version",
    [
        "0.7.3-rc.1",
        "0.7.3rc1",
        "0.7.3a1",
        "0.7.3b2",
        "0.7.3.dev1",
        "0.7.3rc1.dev0",
    ],
)
def test_check_release_version_supports_semver_and_pep440_prerelease(
    tmp_path: Path, version: str
) -> None:
    checker = _load_version_checker()
    repo = _write_mock_repo(
        tmp_path, pyproject_version=version, citation_version=version
    )
    errors = checker.check_release_versions(
        root=repo, tag=f"v{version}", check_runtime_import=False
    )
    assert errors == []


def test_release_workflow_security_and_structure() -> None:
    """Validate .github/workflows/release.yml permissions, SHA pinning, job order, and injection safety."""
    text = RELEASE_WORKFLOW_PATH.read_text(encoding="utf-8")
    lines = text.splitlines()

    # 1. Verify no static PyPI secrets are referenced
    assert "secrets." not in text
    assert "PYPI_API_TOKEN" not in text
    assert "TWINE_PASSWORD" not in text

    # 2. Verify every third-party action is pinned to a 40-char commit SHA
    uses_matches = re.findall(r"^\s*-?\s*uses:\s*([^\s#]+)", text, flags=re.MULTILINE)
    assert len(uses_matches) >= 6, (
        f"Expected pinned actions in release.yml, found {uses_matches}"
    )
    for ref in uses_matches:
        assert SHA_PIN_RE.match(ref), (
            f"Action {ref!r} must be pinned to a full 40-char commit SHA"
        )

    # 3. Verify every actions/checkout sets persist-credentials: false
    for idx, line in enumerate(lines):
        if "uses: actions/checkout@" in line:
            block = "\n".join(lines[idx : idx + 5])
            assert "persist-credentials: false" in block, (
                "actions/checkout must set persist-credentials: false"
            )

    # 4. Verify zero ${{ ... }} interpolation inside any run: block
    in_run_block = False
    run_indent = 0
    for lineno, line in enumerate(lines, start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        indent = len(line) - len(line.lstrip(" "))
        if in_run_block:
            if indent > run_indent:
                assert "${{" not in line, (
                    f"Disallowed inline expression in run block at line {lineno}: {line}"
                )
                continue
            in_run_block = False
        run_match = re.match(r"^(\s*)(?:-\s*)?run:\s*(.*)$", line)
        if run_match:
            inline_cmd = run_match.group(2).strip()
            if inline_cmd in {"|", "|-", "|+", ">", ">-", ">+"}:
                in_run_block = True
                run_indent = indent
            else:
                assert "${{" not in inline_cmd, (
                    f"Disallowed inline expression in run command at line {lineno}: {line}"
                )

    # 5. Verify strict job dependency chain and least-privilege permissions
    def _extract_job_block(job_name: str) -> str:
        pattern = rf"^  {re.escape(job_name)}:\n((?:    .*\n|\n)*)"
        match = re.search(pattern, text, flags=re.MULTILINE)
        assert match is not None, f"Missing job {job_name!r} in release.yml"
        return match.group(1)

    # Top-level workflow permissions must be read-only contents
    top_perm_match = re.search(
        r"^permissions:\n((?:  .*\n)+)", text, flags=re.MULTILINE
    )
    assert top_perm_match is not None
    assert top_perm_match.group(1).strip() == "contents: read"

    validate_block = _extract_job_block("validate-and-build")
    attest_block = _extract_job_block("attest-build-provenance")
    publish_block = _extract_job_block("publish-pypi")
    release_block = _extract_job_block("github-release")

    assert "permissions:" not in validate_block, (
        "validate-and-build should inherit read-only workflow permissions"
    )
    assert "actions/setup-node@" in validate_block
    assert 'node-version: "22"' in validate_block
    assert "scripts/check_release_version.py" in validate_block
    assert "pytest -q" in validate_block
    assert "spof-bench-privacy-check" in validate_block
    assert "site/data/**/*.json" in validate_block
    assert "results/submissions/*.submission.json" in validate_block
    assert "results/leaderboard_v0.7.json" in validate_block
    assert "from spof_bench.benchmark_pack import BenchmarkPack" in validate_block
    assert "from forkbench.benchmark_pack" not in validate_block
    assert "spof_bench/packs/forkbench_core_v0.7.json" in validate_block
    assert "forkbench/packs/forkbench_" not in validate_block
    assert "python -m build" in validate_block
    assert "twine check --strict dist/*" in validate_block
    assert "SHA256SUMS.txt" in validate_block
    assert (
        "spof-bench-dist-${{ github.ref_name }}-${{ github.run_id }}" in validate_block
    )

    assert "needs: validate-and-build" in attest_block
    assert "id-token: write" in attest_block
    assert "attestations: write" in attest_block
    assert "contents: write" not in attest_block
    assert "actions/attest-build-provenance@" in attest_block

    assert "needs: attest-build-provenance" in publish_block
    assert "name: pypi" in publish_block
    assert "id-token: write" in publish_block
    assert "contents: write" not in publish_block
    assert "attestations: write" not in publish_block
    assert "pypa/gh-action-pypi-publish@" in publish_block

    assert "needs: publish-pypi" in release_block
    assert "contents: write" in release_block
    assert "id-token: write" not in release_block
    assert "attestations: write" not in release_block
    assert "gh release create" in release_block
    assert '--repo "$GITHUB_REPOSITORY"' in release_block
    assert "SHA256SUMS.txt" in release_block
    assert "gh attestation verify" in release_block


@pytest.mark.parametrize(
    ("tag", "expected_prerelease"),
    [
        ("v0.7.2", False),
        ("v1.0.0", False),
        ("v0.7.2.post1", False),
        ("v0.7.3-rc.1", True),
        ("v0.7.3-alpha.1", True),
        ("v0.7.3rc1", True),
        ("v0.7.3a1", True),
        ("v0.7.3b2", True),
        ("v0.7.3.dev1", True),
        ("v0.7.3rc1.dev0", True),
    ],
)
def test_release_workflow_prerelease_tag_detection_pep440(
    tag: str, expected_prerelease: bool
) -> None:
    """Verify the exact bash prerelease check in release.yml detects PEP-440 and SemVer pre-releases."""
    text = RELEASE_WORKFLOW_PATH.read_text(encoding="utf-8")
    match = re.search(r'if \[\[ "\$RELEASE_TAG" =~ .+ \]\]; then', text)
    assert match is not None, (
        "release.yml must use bash regex matching for PEP-440 pre-release tag detection"
    )
    condition_line = match.group(0)

    bash_script = (
        f'RELEASE_TAG="{tag}"\n'
        f"{condition_line}\n"
        "  echo prerelease\n"
        "else\n"
        "  echo stable\n"
        "fi\n"
    )
    proc = subprocess.run(
        ["bash", "-c", bash_script],
        capture_output=True,
        text=True,
        check=True,
    )
    actual = proc.stdout.strip() == "prerelease"
    assert actual is expected_prerelease, (
        f"Tag {tag!r}: expected prerelease={expected_prerelease}, got {actual}"
    )


def test_agents_md_documents_local_release_checks() -> None:
    """AGENTS.md must exist and document all local commands mirroring release validation."""
    assert AGENTS_MD_PATH.is_file(), "AGENTS.md must exist at repository root"
    content = AGENTS_MD_PATH.read_text(encoding="utf-8")
    for required in (
        "scripts/check_release_version.py",
        "pytest -q",
        "spof-bench-privacy-check",
        "from spof_bench.benchmark_pack import BenchmarkPack",
        "BenchmarkPack.load",
        "spof-bench-verify",
        "python -m build",
        "twine check --strict dist/*",
        "spof_bench/packs/forkbench_core_v0.7.json",
        "SHA256SUMS.txt",
        "sha256sum -c",
        "gh attestation verify",
    ):
        assert required in content, f"AGENTS.md must document {required!r}"
    assert "from forkbench.benchmark_pack" not in content
    assert "forkbench/packs/forkbench_" not in content


def test_release_workflow_uses_strict_submission_parity() -> None:
    """release.yml submission replay gate must use --strict-submission matching ci.yml."""
    release_text = RELEASE_WORKFLOW_PATH.read_text(encoding="utf-8")
    assert (
        'spof-bench-verify --pack core --eval "$f" --strict-submission' in release_text
    )
    assert "--require-group base --expected-runoff-samples 1500" not in release_text


def test_ci_wheel_smoke_test_and_documented_verify_flags() -> None:
    """ci.yml wheel smoke test must check documented spof-bench-verify flags and all must exist in --help."""
    ci_path = REPO_ROOT / ".github" / "workflows" / "ci.yml"
    ci_text = ci_path.read_text(encoding="utf-8")
    assert "submission_guide.md" in ci_text
    assert "PULL_REQUEST_TEMPLATE.md" in ci_text
    assert "spof-bench-verify" in ci_text

    proc = subprocess.run(
        [sys.executable, "-m", "spof_bench.verify_replay", "--help"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    help_text = proc.stdout + "\n" + proc.stderr

    doc_files = [
        REPO_ROOT / "docs" / "submission_guide.md",
        REPO_ROOT / ".github" / "PULL_REQUEST_TEMPLATE.md",
    ]
    documented_flags: set[str] = set()
    for doc_path in doc_files:
        text = re.sub(r"\\\n\s*", " ", doc_path.read_text(encoding="utf-8"))
        invocations = re.findall(r"spof-bench-verify[^\n`]*", text)
        file_flags = {
            flag
            for inv in invocations
            for flag in re.findall(r"(?<!\S)(--[a-z0-9][a-z0-9-]*)", inv)
        }
        assert file_flags, f"No spof-bench-verify flags found in {doc_path}"
        documented_flags.update(file_flags)

    assert "--strict-submission" in documented_flags
    assert "--export-submission" in documented_flags
    missing = sorted(
        flag
        for flag in documented_flags
        if not re.search(rf"(?<!\S){re.escape(flag)}(?=[,\s]|$)", help_text)
    )
    assert not missing, f"spof-bench-verify --help missing documented flags: {missing}"


def test_ci_release_drift_check_is_non_blocking_and_offline() -> None:
    """ci.yml must include a non-blocking, offline release-drift-check job comparing src/ against latest v*.*.* tag."""
    ci_path = REPO_ROOT / ".github" / "workflows" / "ci.yml"
    ci_text = ci_path.read_text(encoding="utf-8")
    match = re.search(
        r"^  release-drift-check:\n((?:    .*\n|\n)*)", ci_text, flags=re.MULTILINE
    )
    assert match is not None, "Missing release-drift-check job in ci.yml"
    drift_block = match.group(1)

    assert "persist-credentials: false" in drift_block
    assert "fetch-depth: 0" in drift_block
    assert "pypi.org" not in drift_block
    assert "curl" not in drift_block
    assert "urllib" not in drift_block
    assert "::warning" in drift_block
    assert "-- src/" in drift_block
    assert "exit 0" in drift_block
    assert "exit 1" not in drift_block
    assert "${{" not in drift_block

    uses_matches = re.findall(
        r"^\s*-?\s*uses:\s*([^\s#]+)", drift_block, flags=re.MULTILINE
    )
    assert uses_matches, "release-drift-check must check out repository"
    for ref in uses_matches:
        assert SHA_PIN_RE.match(ref), (
            f"Action {ref!r} in release-drift-check must be pinned to a 40-char SHA"
        )


def test_submission_guide_documents_minimum_version_upgrade() -> None:
    """docs/submission_guide.md must instruct users to upgrade to spof-bench>=0.7.4."""
    guide_text = (REPO_ROOT / "docs" / "submission_guide.md").read_text(
        encoding="utf-8"
    )
    assert 'pip install -U "spof-bench>=0.7.4"' in guide_text
