# SPOF-Bench Agent & Release Verification Guide

This file documents the exact local commands that mirror the repository's CI and tag-triggered release validation pipeline (`.github/workflows/ci.yml` and `.github/workflows/release.yml`). Run the relevant checks before opening or updating a pull request or cutting a release.

## 1. Environment Setup

For standard development and unit tests:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e ".[dev]"
```

For Inspect AI adapter tests, packaging, and release validation:

```bash
python -m pip install --upgrade pip
pip install -e ".[inspect,dev]" build twine
```

## 2. Static Type Checking (`mypy`) & Version Consistency

Run strict static type checking across canonical `src/spof_bench/` and deprecated `src/forkbench/` shims (configured in `[tool.mypy]` in `pyproject.toml`; do not mask errors with blanket `# type: ignore` comments):

```bash
mypy src
```

Verify that `pyproject.toml`, canonical `src/spof_bench/__init__.py` (`spof_bench.__version__`), compatibility shim `src/forkbench/__init__.py` (`forkbench.__version__`), and `CITATION.cff` report the same version:

```bash
python scripts/check_release_version.py
```

Before pushing a release tag (for example `v0.7.2`), validate the target SemVer tag as well:

```bash
python scripts/check_release_version.py --tag v0.7.2
```

## 3. Python Test Suite (`test-and-verify-packs`)

Runs across Python 3.11, 3.12, and 3.13 in CI:

```bash
pytest -q
```

## 4. Site JavaScript Syntax Check (`js-syntax-check`)

Requires Node.js 22+:

```bash
for f in site/assets/*.js; do
  node --check "$f"
done
```

## 5. Privacy Gate, Frozen Pack Hashes, Submission Replays, and Leaderboard Sync (`verify-packs-and-replays`)

### Privacy scan on published datasets and submissions

```bash
shopt -s nullglob globstar
spof-bench-privacy-check site/data/**/*.json results/submissions/*.submission.json results/leaderboard_v0.7.json
```

### Verify frozen v0.7.x pack SHA-256 hashes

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

### Replay-verify submitted leaderboard runs (0.0000 parity gate)

```bash
shopt -s nullglob
subs=(results/submissions/*.submission.json)
for f in "${subs[@]}"; do
  echo "Verifying $f ..."
  spof-bench-verify --pack core --eval "$f" --tol 1e-4 --require-group base --expected-runoff-samples 1500
done
```

### Verify leaderboard and site `benchmark_data.json` stay synchronized

```bash
diff -u results/leaderboard_v0.7.json site/data/benchmark_data.json
```

## 6. Inspect AI Adapter Tests, Wheel/Sdist Build, Metadata Validation, and Bundled Frozen Packs (`inspect-and-packaging`)

### Inspect AI adapter tests

```bash
pytest -q tests/test_inspect_adapter.py
```

### Build wheel & sdist, validate metadata, and verify bundled frozen packs

```bash
rm -rf dist
python -m build
twine check --strict dist/*
python - <<'PY'
import glob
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
    names = set(zf.namelist())
missing = expected_packs - names
assert not missing, f"Missing bundled packs in wheel: {missing}"
print(f"[OK] Wheel {wheels[0]} bundles all {len(expected_packs)} frozen packs")
PY
```

## 7. Generate and Verify `SHA256SUMS.txt`

```bash
(cd dist && sha256sum *.whl *.tar.gz) > SHA256SUMS.txt
(cd dist && sha256sum -c ../SHA256SUMS.txt)
```

## 8. Publishing a Release & Guardrails

- Preserve deterministic `0.0000` replay parity on all frozen v0.7.x benchmark packs (`artifacts/forkbench_*.json`).
- Never commit API keys, `.env` files, raw `.ckpt.jsonl` files, or full verbose transcripts.
- Keep canonical `src/spof_bench/` and deprecated `src/forkbench/` shims clean under `mypy src`.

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
