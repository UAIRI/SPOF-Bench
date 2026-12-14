# AGENTS.md

Instructions for coding agents and automated contributors working in **SPOF-Bench**.

## Local Setup

Install the package with development (and optional Inspect AI) dependencies, then enable pre-commit hooks:

```bash
pip install -e ".[dev]"          # or pip install -e ".[inspect,dev]"
pre-commit install
```

## Verification Commands

Run these checks locally before opening or updating a pull request:

```bash
# 1. Pre-commit hooks (large files, private keys, JSON/YAML validity, whitespace, Ruff)
pre-commit run --all-files

# 2. Full Python test suite
pytest -q

# 3. Deterministic offline replay parity check (0.0000 parity gate)
spof-bench-verify --pack core --eval results/submissions/<model-slug>.submission.json --tol 1e-4 --groups base --expected-runoff-samples 1500

# 4. Privacy scan on published datasets and submissions
spof-bench-privacy-check site/data/**/*.json results/submissions/*.submission.json results/leaderboard_v0.7.json

# 5. Syntax-check site JavaScript assets (if editing site/assets/*.js)
for f in site/assets/*.js; do node --check "$f"; done
```

## Repository Guardrails

- **Frozen benchmark packs**: Do not modify `artifacts/forkbench_*.json`. CI enforces strict SHA-256 hashes on all v0.7.x frozen packs.
- **No secrets or oversized transcripts**: Never commit API keys, private keys, raw `.ckpt.jsonl` checkpoints, or multi-megabyte full evaluation transcripts (`eval_*.json`). Compact replayable submissions under `results/submissions/*.submission.json` (~200–400 KB) must be exported via `spof-bench-verify --export-submission`.
- **Packaging invariants**: Preserve runtime `dependencies` and `[tool.hatch.build.*]` wheel/sdist rules in `pyproject.toml` so frozen packs remain bundled in built distributions.
