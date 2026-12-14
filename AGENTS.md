# Repository Agent Guidelines

## Local Packaging & Wheel Smoke Tests

Before modifying packaging metadata (`pyproject.toml`), bundled packs (`artifacts/`), CLI entry points, or CI packaging steps, run the full packaging verification locally. This mirrors the `inspect-and-packaging` job in `.github/workflows/ci.yml`.

### 1. Build distributions and check PyPI metadata

```bash
pip install build twine
rm -rf dist
python -m build
twine check --strict dist/*
```

### 2. Verify wheel and sdist archive contents

```bash
python - <<'PY'
import glob
import tarfile
import zipfile

wheels = glob.glob("dist/*.whl")
assert len(wheels) == 1, f"Expected 1 wheel, found {wheels}"
expected_packs = {
    "spof_bench/packs/forkbench_core_v0.7.json",
    "spof_bench/packs/forkbench_core_stress_v0.7.2.json",
    "spof_bench/packs/forkbench_mini_v0.7.json",
    "spof_bench/packs/forkbench_core_clean4t0_32_v0.7.json",
}
with zipfile.ZipFile(wheels[0]) as zf:
    wheel_names = set(zf.namelist())
missing_wheel = expected_packs - wheel_names
assert not missing_wheel, f"Missing bundled packs in wheel: {missing_wheel}"

sdists = glob.glob("dist/*.tar.gz")
assert len(sdists) == 1, f"Expected 1 sdist, found {sdists}"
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
    assert any(name.startswith(prefix) for name in sdist_files), (
        f"Missing directory contents in sdist: {prefix}"
    )
print("[OK] Wheel and sdist archives verified")
PY
```

### 3. Smoke-test the built wheel in an isolated venv

Always run the wheel smoke test from a temporary directory **outside** the repository checkout. Running inside the checkout can mask missing bundled packs because `spof_bench.benchmark_pack.resolve_pack_path` falls back to `<repo>/artifacts/`.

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
for cmd in spof-bench spof-bench-dm spof-bench-verify spof-bench-privacy-check forkbench-eval; do
  "$SMOKE_DIR/venv/bin/$cmd" --help >/dev/null
  echo "[OK] $cmd --help"
done
```
