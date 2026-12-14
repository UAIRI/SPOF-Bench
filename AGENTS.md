# AGENTS.md — SPOF-Bench Repository Guidelines

This file provides local development, type-checking, testing, and verification instructions for contributors and coding agents working in `UAIRI/SPOF-Bench`.

## Setup

Install the package in editable mode with development dependencies (`pytest` and `mypy`):

```bash
pip install -e ".[dev]"
```

If modifying or testing the Inspect AI adapter (`src/spof_bench/inspect_adapter.py` or `src/spof_bench/_registry.py`), install the `inspect` extra as well:

```bash
pip install -e ".[inspect,dev]"
```

## Required Local Guardrails

Before pushing changes or opening a pull request, run the same checks enforced in `.github/workflows/ci.yml`:

1. **Static type checking (strict gate on `src/`):**
   ```bash
   mypy src
   ```
   Configuration lives in `[tool.mypy]` in `pyproject.toml` (`python_version = "3.11"`, `mypy_path = "src"`, `warn_unused_ignores = true`, `warn_redundant_casts = true`). Do not mask errors with blanket `# type: ignore` comments or exit-code overrides.

2. **Unit and integration tests:**
   ```bash
   pytest -q
   ```

3. **Privacy scan on published datasets and submissions:**
   ```bash
   spof-bench-privacy-check site/data/**/*.json results/submissions/*.submission.json results/leaderboard_v0.7.json
   ```

4. **Deterministic offline replay verification (`0.0000` parity gate):**
   ```bash
   for f in results/submissions/*.submission.json; do
     spof-bench-verify --pack core --eval "$f" --tol 1e-4 --require-group base --expected-runoff-samples 1500
   done
   ```

## Guardrails

- Preserve deterministic `0.0000` replay parity on all frozen v0.7.x benchmark packs (`artifacts/forkbench_*.json`).
- Never commit API keys, `.env` files, raw `.ckpt.jsonl` files, or full verbose transcripts.
- Keep canonical `src/spof_bench/` and deprecated `src/forkbench/` shims clean under `mypy src`.
