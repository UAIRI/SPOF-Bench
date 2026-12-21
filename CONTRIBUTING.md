# Contributing to SPOF-Bench

We welcome leaderboard submissions, bug reports, adapter improvements, and documentation updates.

## Submitting a Model to the Leaderboard

1. Configure your provider API key (`OPENAI_API_KEY`, `OPENROUTER_API_KEY`, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY`, or `TYPESAFE_API_KEY`) and run the frozen `core` pack (`--groups base`, 64 games) via `spof-bench`, `spof-bench-dm --interactive`, or `inspect eval spof_bench/spofbench_core_v07` (transcripts are saved by default, and timestamped outputs/checkpoints or Inspect `.eval` logs are written under `logs/` automatically).
2. Verify deterministic offline replay parity locally with `--strict-submission` (matching PR CI) and export a compact CI-replayable submission file (~200–400 KB). For Inspect AI runs, pass `logs/<run>.eval` together with `--export-submission` so `spof-bench-verify` computes and populates the required `profile` summary from replay:
   ```bash
   # Native CLI / Decision Model JSON log (under logs/ by default)
   spof-bench-verify \
     --pack core \
     --eval logs/<run>/eval_<run>.json \
     --strict-submission \
     --export-submission results/submissions/your-model-slug.submission.json

   # Inspect AI .eval log (under logs/*.eval by default)
   spof-bench-verify \
     --pack core \
     --eval logs/<run>.eval \
     --strict-submission \
     --export-submission results/submissions/your-model-slug.submission.json
   ```
   Submissions must report `max |ΔV_live - ΔV_replay| == 0.0000`.
3. Open a Pull Request committing `results/submissions/your-model-slug.submission.json` and following `.github/PULL_REQUEST_TEMPLATE.md`:
   - Include exact model identifier, provider, and decoding parameters (`temperature`, `reasoning_effort` / thinking config via `--reasoning-effort`, `--thinking-budget`, and `--enable-thinking`, `max_tokens`, `max_tool_rounds`).
   - GitHub Actions CI will automatically replay your `results/submissions/*.submission.json` file against the frozen `core` pack to verify `0.0000` parity.
   - Do **not** commit multi-megabyte raw `.ckpt.jsonl` or verbose full-transcript JSON blobs into git; host full raw transcripts as a release attachment or external archive link if desired.

## Held-Out Private-Split Verification (Planned for v0.8 · Waitlist)

Server-side evaluation on private held-out splits (pluggable disjoint fictional vendor lexicons and undisclosed seeds, issuing a **Held-Out Verified** badge) is **planned for v0.8** and is not yet a live v0.7 badge (see [`docs/protocol.md`](docs/protocol.md)). All live v0.7 leaderboard submissions use the public CI replay-verified track above. To join the v0.8 waitlist or register early interest, open an issue using the **Held-Out Evaluation Request** template.

## Development & Tests

```bash
pip install -e ".[inspect,dev]"
pre-commit install
pre-commit run --all-files
ruff check src scripts tests
ruff format --check src scripts tests
mypy src
pytest -q
```

To auto-format Python source, script, and test files locally before committing:

```bash
ruff format src scripts tests
```

All PRs modifying simulator, harness, scoring, or adapter code must pass `ruff check src scripts tests`, `ruff format --check src scripts tests`, and `mypy src` with zero errors, keep the full `pytest` suite passing, and preserve `0.0000` replay parity on frozen v0.7.x packs.
