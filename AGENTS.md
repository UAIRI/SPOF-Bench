# AGENTS.md

Instructions for developers and coding agents working in `UAIRI/SPOF-Bench`.

## Local Setup

Install the package in editable mode with development dependencies (including `pytest` and `ruff`):

```bash
pip install -e ".[dev]"
# Optional: include UK AISI Inspect AI integration
pip install -e ".[inspect,dev]"
```

Optionally install the pre-commit hooks defined in `.pre-commit-config.yaml`:

```bash
pre-commit install
```

## Required Verification Commands

Before committing or opening a pull request, run all lint, format, and test checks locally:

```bash
ruff check src scripts tests
ruff format --check src scripts tests
pytest -q
```

To auto-format Python files locally before re-running checks:

```bash
ruff format src scripts tests
```

## Guardrails

- Keep Ruff checks strict: do not disable rules in `pyproject.toml`, add blanket `# noqa` suppressions, or set `continue-on-error: true` in CI.
- Keep `test-and-verify-packs` and `inspect-and-packaging` jobs and `permissions: contents: read` intact in `.github/workflows/ci.yml`.
- Preserve deterministic `0.0000` replay parity and frozen v0.7.x pack SHA-256 verification.
- Never commit API keys, secrets, raw multi-megabyte transcripts, or `.ckpt.jsonl` files.
