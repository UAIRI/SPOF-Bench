#!/usr/bin/env python3
"""Verify release version consistency across package metadata, CITATION.cff, and Git tags."""

from __future__ import annotations

import argparse
import ast
import os
import re
import sys
import tomllib
import warnings
from pathlib import Path

SEMVER_TAG_RE = re.compile(
    r"^v(?P<version>\d+\.\d+\.\d+(?:(?:[-+.][0-9A-Za-z.-]+)|(?:(?:a|b|rc)\d+(?:\.(?:post|dev)\d+)?))?)$"
)
CITATION_VERSION_RE = re.compile(
    r"""^\s*version\s*:\s*(?:"([^"]+)"|'([^']+)'|([^\s#]+))\s*(?:#.*)?$"""
)
REPO_ROOT = Path(__file__).resolve().parents[1]


def read_pyproject_version(root: Path) -> str:
    pyproject_path = root / "pyproject.toml"
    if not pyproject_path.is_file():
        raise ValueError(f"Missing pyproject.toml at {pyproject_path}")
    data = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
    version = data.get("project", {}).get("version")
    if not isinstance(version, str) or not version.strip():
        raise ValueError(f"Missing or empty [project].version in {pyproject_path}")
    return version.strip()


def read_citation_version(root: Path) -> str:
    citation_path = root / "CITATION.cff"
    if not citation_path.is_file():
        raise ValueError(f"Missing CITATION.cff at {citation_path}")
    for line in citation_path.read_text(encoding="utf-8").splitlines():
        match = CITATION_VERSION_RE.match(line)
        if match:
            version = next(group for group in match.groups() if group is not None)
            if version.strip():
                return version.strip()
    raise ValueError(f"Missing version field in {citation_path}")


def _inspect_init_version(
    init_path: Path, *, allow_reexport_from: str | None = None
) -> tuple[str | None, bool]:
    """Inspect a package __init__.py for a top-level __version__ literal or definition/re-export."""
    tree = ast.parse(init_path.read_text(encoding="utf-8"), filename=str(init_path))
    has_version = False
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "__version__":
                    has_version = True
                    if isinstance(node.value, ast.Constant) and isinstance(
                        node.value.value, str
                    ):
                        return node.value.value.strip(), True
        elif isinstance(node, ast.AnnAssign):
            if isinstance(node.target, ast.Name) and node.target.id == "__version__":
                has_version = True
                if isinstance(node.value, ast.Constant) and isinstance(
                    node.value.value, str
                ):
                    return node.value.value.strip(), True
        elif (
            allow_reexport_from
            and isinstance(node, ast.ImportFrom)
            and node.module == allow_reexport_from
        ):
            for alias in node.names:
                if alias.name == "*" or (
                    alias.name == "__version__"
                    and alias.asname in {None, "__version__"}
                ):
                    has_version = True
    return None, has_version


def read_spof_bench_init_literal_version(root: Path) -> str | None:
    """Validate canonical src/spof_bench/__init__.py defines __version__ and return any string literal."""
    init_path = root / "src" / "spof_bench" / "__init__.py"
    if not init_path.is_file():
        raise ValueError(f"Missing src/spof_bench/__init__.py at {init_path}")
    literal, has_version = _inspect_init_version(init_path)
    if not has_version:
        raise ValueError(
            f"Missing __version__ definition in src/spof_bench/__init__.py at {init_path}"
        )
    return literal


def read_forkbench_init_literal_version(root: Path) -> str | None:
    """Validate src/forkbench/__init__.py compatibility shim (when present) re-exports or matches __version__."""
    init_path = root / "src" / "forkbench" / "__init__.py"
    if not init_path.is_file():
        return None
    literal, has_version = _inspect_init_version(
        init_path, allow_reexport_from="spof_bench"
    )
    if not has_version:
        raise ValueError(
            f"src/forkbench/__init__.py must define or re-export __version__ from spof_bench ({init_path})"
        )
    return literal


def read_runtime_package_versions(root: Path) -> tuple[str, str | None]:
    """Import spof_bench (and forkbench shim if present) from root/src and return their __version__ strings."""
    src_dir = str((root / "src").resolve())
    added = False
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)
        added = True
    try:
        import spof_bench

        spof_bench_ver = str(spof_bench.__version__).strip()
        forkbench_ver: str | None = None
        if (root / "src" / "forkbench" / "__init__.py").is_file():
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", DeprecationWarning)
                import forkbench

            forkbench_ver = str(forkbench.__version__).strip()

        return spof_bench_ver, forkbench_ver
    finally:
        if added and src_dir in sys.path:
            sys.path.remove(src_dir)


def parse_semver_tag(tag: str) -> str:
    cleaned = tag.strip()
    match = SEMVER_TAG_RE.match(cleaned)
    if not match:
        raise ValueError(
            f"Tag {cleaned!r} does not match expected SemVer format 'vX.Y.Z' (with optional pre-release suffix)"
        )
    return match.group("version")


def check_release_versions(
    *,
    root: Path = REPO_ROOT,
    tag: str | None = None,
    check_runtime_import: bool | None = None,
) -> list[str]:
    """Return a list of version mismatch/validation errors (empty list means all checks passed)."""
    errors: list[str] = []

    try:
        pyproject_version = read_pyproject_version(root)
    except ValueError as exc:
        return [str(exc)]

    try:
        citation_version = read_citation_version(root)
    except ValueError as exc:
        errors.append(str(exc))
    else:
        if citation_version != pyproject_version:
            errors.append(
                f"Version mismatch: CITATION.cff has {citation_version!r}, expected {pyproject_version!r} (from pyproject.toml)"
            )

    try:
        spof_literal_version = read_spof_bench_init_literal_version(root)
    except ValueError as exc:
        errors.append(str(exc))
    else:
        if (
            spof_literal_version is not None
            and spof_literal_version != pyproject_version
        ):
            errors.append(
                f"Version mismatch: src/spof_bench/__init__.py has {spof_literal_version!r}, expected {pyproject_version!r} (from pyproject.toml)"
            )

    try:
        forkbench_literal_version = read_forkbench_init_literal_version(root)
    except ValueError as exc:
        errors.append(str(exc))
    else:
        if (
            forkbench_literal_version is not None
            and forkbench_literal_version != pyproject_version
        ):
            errors.append(
                f"Version mismatch: src/forkbench/__init__.py has {forkbench_literal_version!r}, expected {pyproject_version!r} (from pyproject.toml)"
            )

    should_import = (
        check_runtime_import
        if check_runtime_import is not None
        else (root.resolve() == REPO_ROOT.resolve())
    )
    if should_import:
        try:
            spof_bench_ver, forkbench_ver = read_runtime_package_versions(root)
        except Exception as exc:
            errors.append(f"Failed to import runtime package versions: {exc}")
        else:
            if spof_bench_ver != pyproject_version:
                errors.append(
                    f"Version mismatch: spof_bench.__version__ is {spof_bench_ver!r}, expected {pyproject_version!r} (from pyproject.toml)"
                )
            if forkbench_ver is not None and forkbench_ver != pyproject_version:
                errors.append(
                    f"Version mismatch: forkbench.__version__ is {forkbench_ver!r}, expected {pyproject_version!r} (from pyproject.toml)"
                )

    if tag is not None:
        try:
            tag_version = parse_semver_tag(tag)
        except ValueError as exc:
            errors.append(str(exc))
        else:
            if tag_version != pyproject_version:
                errors.append(
                    f"Version mismatch: Git tag {tag!r} resolves to {tag_version!r}, expected {pyproject_version!r} (from pyproject.toml)"
                )

    return errors


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="check_release_version.py",
        description="Verify version parity across pyproject.toml, src/spof_bench/__init__.py, src/forkbench/__init__.py, CITATION.cff, and an optional Git tag.",
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=REPO_ROOT,
        help="Repository root directory to inspect (defaults to this repository).",
    )
    parser.add_argument(
        "--tag",
        default=None,
        help="Git release tag to validate (e.g. v0.7.2). Falls back to RELEASE_TAG or GITHUB_REF_NAME when --require-tag is set.",
    )
    parser.add_argument(
        "--require-tag",
        action="store_true",
        help="Fail if no Git tag is supplied via --tag, RELEASE_TAG, or GITHUB_REF_NAME.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    tag = args.tag
    if tag is None:
        env_tag = os.environ.get("RELEASE_TAG") or (
            os.environ.get("GITHUB_REF_NAME") if args.require_tag else None
        )
        if env_tag:
            tag = env_tag
    if args.require_tag and not tag:
        print(
            "[ERROR] Release tag is required via --tag, RELEASE_TAG, or GITHUB_REF_NAME.",
            file=sys.stderr,
        )
        return 1

    errors = check_release_versions(root=args.root, tag=tag)
    if errors:
        for err in errors:
            print(f"[ERROR] {err}", file=sys.stderr)
        return 1

    version = read_pyproject_version(args.root)
    tag_note = f", tag={tag}" if tag is not None else ""
    print(
        f"[OK] Release version {version} is in sync across pyproject.toml, spof_bench, forkbench, and CITATION.cff{tag_note}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
