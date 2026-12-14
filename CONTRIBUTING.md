# Contributing to SPOF-Bench

We welcome leaderboard submissions, bug reports, adapter improvements, and documentation updates.

## Submitting a Model to the Leaderboard

1. Configure your provider API key (`OPENAI_API_KEY`, `OPENROUTER_API_KEY`, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY`, or `TYPESAFE_API_KEY`) and run the frozen `core` pack (`--groups base`, 64 games) with `--save-transcripts` enabled (via `spof-bench`, `spof-bench-dm`, or `inspect eval spof_bench/spofbench_core_v07`).
2. Verify deterministic offline replay parity locally and export a compact CI-replayable submission file (~200–400 KB):
   ```bash
   spof-bench-verify \
     --pack core \
     --eval path/to/your_eval.json \
     --tol 1e-4 \
     --export-submission results/submissions/your-model-slug.submission.json
   ```
   Submissions must report `max |ΔV_live - ΔV_replay| == 0.0000`.
3. Open a Pull Request committing `results/submissions/your-model-slug.submission.json` and following `.github/PULL_REQUEST_TEMPLATE.md`:
   - Include exact model identifier, provider, and decoding parameters (`temperature`, `reasoning_effort` / thinking config, `max_tokens`, `max_tool_rounds`).
   - GitHub Actions CI will automatically replay your `results/submissions/*.submission.json` file against the frozen `core` pack to verify `0.0000` parity.
   - Do **not** commit multi-megabyte raw `.ckpt.jsonl` or verbose full-transcript JSON blobs into git; host full raw transcripts as a release attachment or external archive link if desired.

## Held-Out Private-Split Verification

To request evaluation on our contamination-free held-out split (disjoint fictional vendor lexicons and undisclosed seeds), open an issue using the **Held-Out Evaluation Request** template.

## Development & Tests

Install the package with development dependencies (`pytest`, `ruff`, `mypy`, and `pre-commit`):

```bash
pip install -e ".[dev]"
# Optional: include UK AISI Inspect AI integration
pip install -e ".[inspect,dev]"
```

Run the required lint, format, type-check, and test checks locally before opening a PR:

```bash
ruff check src scripts tests
ruff format --check src scripts tests
mypy src
pytest -q
```

You can also enable the pre-commit hooks defined in `.pre-commit-config.yaml` (`pre-commit install` / `pre-commit run --all-files`) to run `ruff-check`, `ruff-format`, and repository hygiene checks automatically before committing.

All PRs modifying simulator, harness, scoring, or adapter code must pass `ruff check`, `ruff format --check`, `mypy src` with zero errors, keep the full `pytest` suite passing, and preserve `0.0000` replay parity on frozen v0.7.x packs.
