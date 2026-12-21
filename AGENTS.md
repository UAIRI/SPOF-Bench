# SPOF-Bench Agent & Release Verification Guide

This file documents the exact local commands that mirror the repository's CI and tag-triggered release validation pipeline (`.github/workflows/ci.yml` and `.github/workflows/release.yml`).

CI runs seven split jobs in parallel:
- `lint-and-format`: strict `ruff check src scripts tests`, `ruff format --check src scripts tests`, and offline `.pre-commit-config.yaml` repository hygiene checks on Python 3.12.
- `typecheck`: strict `mypy src scripts` on Python 3.11.
- `test-and-verify-packs`: `pytest -q` across Python 3.11, 3.12, and 3.13 (with Node.js 22 for site tests).
- `js-syntax-check`: `node --check` on `site/assets/*.js`.
- `verify-packs-and-replays`: privacy scan (including `results/baselines/*.json`), frozen v0.7.x pack SHA-256 verification, batched submission replay verification, BayesHMM-EV baseline replay verification, offline paper table reproduction (`scripts/reproduce_tables.py`), leaderboard/site JSON parity, and full non-PNG static site rebuild parity.
- `inspect-and-packaging`: Inspect AI adapter & live editable/wheel checks, `python -m build`, `twine check --strict`, wheel + sdist archive verification, and isolated wheel smoke tests.
- `release-drift-check`: non-blocking warning check for unreleased `src/` changes ahead of the latest `v*.*.*` tag.

## 1. Environment Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e ".[inspect,dev]" build twine
pre-commit install
```

## 2. Pre-Commit, Linting/Formatting (`ruff`), Static Type Checking (`mypy`), & Version Consistency

Run configured pre-commit hooks (large-file guard, private-key check, JSON/YAML validation, whitespace/EOF checks, and Ruff lint/format hooks):

```bash
pre-commit run --all-files
```

Run strict Ruff linting and formatting verification across `src/`, `scripts/`, and `tests/` (configured in `[tool.ruff]` in `pyproject.toml`):

```bash
ruff check src scripts tests
ruff format --check src scripts tests
```

To auto-format Python files locally before committing:

```bash
ruff format src scripts tests
```

Run strict static type checking across canonical `src/spof_bench/`, deprecated `src/forkbench/` shims, and `scripts/` (configured in `[tool.mypy]` in `pyproject.toml`; do not mask errors with blanket `# type: ignore` comments):

```bash
mypy src scripts
```

Verify that `pyproject.toml`, canonical `src/spof_bench/__init__.py` (`spof_bench.__version__`), compatibility shim `src/forkbench/__init__.py` (`forkbench.__version__`), and `CITATION.cff` report the same version:

```bash
python scripts/check_release_version.py
```

Before pushing a release tag (for example `v0.7.2`), validate the target SemVer tag as well:

```bash
python scripts/check_release_version.py --tag v0.7.2
```

## 3. Run the Test Suite, JS Syntax Check, Privacy Gate, & Leaderboard Sync

```bash
pytest -q
for f in site/assets/*.js; do node --check "$f"; done
shopt -s nullglob globstar
spof-bench-privacy-check site/data/**/*.json results/submissions/*.submission.json results/submissions_fullctx/*.submission.json results/baselines/*.json results/leaderboard_v0.7.json results/model_registry.json
diff -u results/leaderboard_v0.7.json site/data/benchmark_data.json
```

## 4. Verify Frozen Pack SHA-256 Hashes

```bash
PYTHONPATH=src python - <<'PY'
from spof_bench.benchmark_pack import BenchmarkPack

expected = {
    "artifacts/forkbench_core_v0.7.json": "bbfaae6ae5823061fce68b4a6fc10dc7e08c71a305e92c1c919ece2cba7f1b07",
    "artifacts/forkbench_core_stress_v0.7.2.json": "9d67d3c646548a5862c68d4958ae2d6962eee2fdaf90fb1efc6e78968abc7187",
    "artifacts/forkbench_mini_v0.7.json": "b9cf9a011101c9d0a79c98b1d5e4423daadf5f4e89a42f465b12789d2109312f",
    "artifacts/forkbench_core_clean4t0_32_v0.7.json": "20c0e1844ea3557e9a0e95abba055951204af60351c39cd4cd04d6fb18777c18",
}
for path, sha in expected.items():
    pack = BenchmarkPack.load(path, verify=True)
    assert pack.pack_hash == sha, f"Hash mismatch for {path}: {pack.pack_hash} != {sha}"
    print(f"[OK] {path} ({len(pack.items)} items, sha256={sha[:12]}...)")
PY
```

## 5. Replay-Verify Submitted Leaderboard Runs, Baselines, & Paper Tables (0.0000 Parity Gate)

```bash
shopt -s nullglob
subs=(results/submissions/*.submission.json results/submissions_fullctx/*.submission.json)
if [ ${#subs[@]} -gt 0 ]; then
  spof-bench-verify --pack core --eval "${subs[@]}" --strict-submission --workers 4
fi
spof-bench-verify --pack core \
  --eval results/baselines/bayes_hmm_ev.submission.json \
  --groups base \
  --expected-runoff-samples 1500 \
  --tol 1e-4
python scripts/reproduce_tables.py
```

## 6. Build Wheel & Sdist, Validate Metadata, Verify Archives, & Smoke-Test Wheel

```bash
rm -rf dist
python -m build
twine check --strict dist/*
python - <<'PY'
import glob
import tarfile
import zipfile

wheels = glob.glob("dist/*.whl")
sdists = glob.glob("dist/*.tar.gz")
assert len(wheels) == 1, f"Expected 1 wheel, found {wheels}"
assert len(sdists) == 1, f"Expected 1 sdist, found {sdists}"
expected_packs = {
    "spof_bench/packs/forkbench_core_v0.7.json",
    "spof_bench/packs/forkbench_core_stress_v0.7.2.json",
    "spof_bench/packs/forkbench_mini_v0.7.json",
    "spof_bench/packs/forkbench_core_clean4t0_32_v0.7.json",
}
with zipfile.ZipFile(wheels[0]) as zf:
    wheel_names = set(zf.namelist())
missing = expected_packs - wheel_names
assert not missing, f"Missing bundled packs in wheel: {missing}"

with tarfile.open(sdists[0], "r:gz") as tf:
    sdist_files = {
        m.name.split("/", 1)[1]
        for m in tf.getmembers()
        if m.isfile() and "/" in m.name
    }
expected_sdist_files = {
    "pyproject.toml",
    "LICENSE",
    "CITATION.cff",
    "README.md",
    "README.zh-CN.md",
    "README.ja.md",
    "README.fr.md",
    "artifacts/forkbench_core_v0.7.json",
    "artifacts/forkbench_core_stress_v0.7.2.json",
    "artifacts/forkbench_mini_v0.7.json",
    "artifacts/forkbench_core_clean4t0_32_v0.7.json",
}
missing_sdist = expected_sdist_files - sdist_files
assert not missing_sdist, f"Missing required files in sdist: {missing_sdist}"
for prefix in ("src/forkbench/", "src/spof_bench/", "tests/"):
    assert any(name.startswith(prefix) for name in sdist_files), f"Missing directory contents in sdist: {prefix}"
print(f"[OK] Wheel {wheels[0]} bundles all {len(expected_packs)} frozen packs and sdist {sdists[0]} is verified")
PY
```

Smoke-test the built wheel from a temporary directory outside the checkout (verifying bundled packs resolve from `site-packages/spof_bench/packs/`, Inspect AI entry points are registered, and all CLI `--help` commands work):

```bash
set -euo pipefail
WHEEL_PATH=$(python -c 'import glob, os; w = glob.glob("dist/*.whl"); assert len(w) == 1, w; print(os.path.abspath(w[0]))')
SMOKE_DIR=$(mktemp -d)
trap 'rm -rf "$SMOKE_DIR"' EXIT
python -m venv "$SMOKE_DIR/venv"
"$SMOKE_DIR/venv/bin/pip" install --upgrade pip
"$SMOKE_DIR/venv/bin/pip" install "$WHEEL_PATH"
cd "$SMOKE_DIR"
"$SMOKE_DIR/venv/bin/python" - <<'PY'
import importlib.metadata
from pathlib import Path
import forkbench
import spof_bench
from spof_bench.benchmark_pack import resolve_pack_path

for mod in (forkbench, spof_bench):
    mod_path = Path(mod.__file__).resolve()
    assert "site-packages" in mod_path.parts, f"{mod.__name__} not loaded from site-packages: {mod_path}"

for alias in ("core", "core_stress", "mini", "clean4t0"):
    resolved = resolve_pack_path(alias).resolve()
    assert resolved.is_file(), f"Resolved pack does not exist: {resolved}"
    assert (
        "site-packages" in resolved.parts
        and resolved.parent.name == "packs"
        and resolved.parent.parent.name == "spof_bench"
    ), f"Pack '{alias}' did not resolve inside site-packages/spof_bench/packs/: {resolved}"
    print(f"[OK] {alias} -> {resolved}")

eps = {ep.name: ep.value for ep in importlib.metadata.entry_points(group="inspect_ai")}
assert eps.get("spof_bench") == "spof_bench._registry", f"Missing/invalid spof_bench entry point: {eps}"
assert eps.get("forkbench") == "forkbench.inspect_adapter", f"Missing/invalid forkbench entry point: {eps}"
print(f"[OK] inspect_ai entry points: {eps}")
PY
for cmd in spof-bench spof-bench-dm spof-bench-verify spof-bench-report spof-bench-privacy-check forkbench-eval; do
  "$SMOKE_DIR/venv/bin/$cmd" --help >/dev/null
  echo "[OK] $cmd --help"
done
```

## 7. Generate and Verify `SHA256SUMS.txt`

```bash
(cd dist && sha256sum *.whl *.tar.gz) > SHA256SUMS.txt
(cd dist && sha256sum -c ../SHA256SUMS.txt)
```

## 8. Publishing a Release & Guardrails

- Preserve deterministic `0.0000` replay parity on all frozen v0.7.x benchmark packs (`artifacts/forkbench_*.json`).
- Never commit API keys, `.env` files, raw `.ckpt.jsonl` files, or full verbose transcripts.
- Keep canonical `src/spof_bench/`, deprecated `src/forkbench/` shims, `scripts/`, and `tests/` clean under `ruff check src scripts tests`, `ruff format --check src scripts tests`, and `mypy src scripts`.

Release steps:
1. Update version metadata in `pyproject.toml` and `CITATION.cff` (`spof_bench.__version__` resolves dynamically from package metadata / `pyproject.toml`, and `forkbench.__version__` re-exports it).
2. Run all checks in Sections 2–7 locally.
3. Push a SemVer tag (e.g., `git tag v0.7.3 && git push origin v0.7.3`).
4. `.github/workflows/release.yml` runs `validate-and-build` → `attest-build-provenance` → `publish-pypi` (via OIDC Trusted Publishing in the `pypi` GitHub Environment) → `github-release`.
5. Evaluators can verify released artifacts with:
   ```bash
   sha256sum -c SHA256SUMS.txt
   gh attestation verify spof_bench-*.whl --repo UAIRI/SPOF-Bench
   gh attestation verify spof_bench-*.tar.gz --repo UAIRI/SPOF-Bench
   ```
