# AGENTS.md

This file documents the local verification commands that mirror `.github/workflows/ci.yml` for `UAIRI/SPOF-Bench`. Run the relevant checks before opening or updating a pull request.

## Environment Setup

For standard development and unit tests:

```bash
pip install -e ".[dev]"
```

For Inspect AI adapter tests and wheel/sdist packaging:

```bash
pip install -e ".[inspect,dev]" build
```

## CI Verification Commands

### 1. Python Test Suite (`test-and-verify-packs`)

Runs across Python 3.11, 3.12, and 3.13 in CI:

```bash
pytest -q
```

### 2. Site JavaScript Syntax Check (`js-syntax-check`)

Requires Node.js 22+:

```bash
for f in site/assets/*.js; do
  node --check "$f"
done
```

### 3. Privacy Scan, Frozen Pack Hashes, and Submission Replays (`verify-packs-and-replays`)

#### Privacy scan on published datasets and submissions

```bash
shopt -s nullglob globstar
spof-bench-privacy-check site/data/**/*.json results/submissions/*.submission.json results/leaderboard_v0.7.json
```

#### Verify frozen v0.7.x pack SHA-256 hashes

```bash
PYTHONPATH=src python - <<'PY'
from forkbench.benchmark_pack import BenchmarkPack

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

#### Replay-verify submitted leaderboard runs (`0.0000` parity gate)

```bash
shopt -s nullglob
for f in results/submissions/*.submission.json; do
  echo "Verifying $f ..."
  spof-bench-verify --pack core --eval "$f" --tol 1e-4 --groups base --expected-runoff-samples 1500
done
```

### 4. Inspect AI Adapter Tests & Packaging (`inspect-and-packaging`)

#### Inspect AI adapter tests

```bash
pytest -q tests/test_inspect_adapter.py
```

#### Build wheel/sdist and verify bundled frozen packs

```bash
python -m build
python - <<'PY'
import glob
import zipfile

wheels = glob.glob("dist/*.whl")
assert len(wheels) == 1, f"Expected 1 wheel, found {wheels}"
expected_packs = {
    "forkbench/packs/forkbench_core_v0.7.json",
    "forkbench/packs/forkbench_core_stress_v0.7.2.json",
    "forkbench/packs/forkbench_mini_v0.7.json",
    "forkbench/packs/forkbench_core_clean4t0_32_v0.7.json",
}
with zipfile.ZipFile(wheels[0]) as zf:
    names = set(zf.namelist())
missing = expected_packs - names
assert not missing, f"Missing bundled packs in wheel: {missing}"
print(f"[OK] Wheel {wheels[0]} bundles all {len(expected_packs)} frozen packs")
PY
```
