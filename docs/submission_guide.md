# Leaderboard Submission Guide

SPOF-Bench currently accepts live v0.7 leaderboard submissions on Track 1 (Self-Reported + CI Replay-Verified), with Track 2 (Private Held-Out Verification) planned for v0.8:

## Track 1: Public CI Replay-Verified Submission (Pull Request)

1. **Configure your provider API key and run the frozen primary split (`Core Base-64`):**

   Set the environment variable matching your provider (`OPENAI_API_KEY`, `OPENROUTER_API_KEY`, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY`, or `TYPESAFE_API_KEY` for TypeSafe Jev decision models). `spof-bench` and `spof-bench-dm` save transcripts by default and write timestamped outputs and checkpoints under `logs/` automatically:

   ```bash
   spof-bench \
     --pack core --groups base \
     --provider openai --model YOUR_MODEL \
     --max-tool-rounds 12 --workers 8
   # Optional reasoning flags: --reasoning-effort {low,medium,high,xhigh}, --thinking-budget <tokens>, --enable-thinking
   # Resume an interrupted run: add --resume (or pass --checkpoint path/to/run.ckpt.jsonl)
   ```
   *(Or via UK AISI Inspect AI: `inspect eval spof_bench/spofbench_core_v07 --model PROVIDER/MODEL`, which saves `.eval` logs with transcripts under `logs/` automatically; or via `spof-bench-dm --interactive` for System-1 decision models.)*

2. **Verify deterministic offline replay, privacy cleanliness, and export a compact CI-replayable submission:**
   ```bash
   # Native CLI / Decision Model JSON log (written under logs/ by default)
   spof-bench-verify --pack core --eval logs/<run>/eval_<run>.json --strict-submission --export-submission results/submissions/<slug>.submission.json

   # Inspect AI .eval log (written to logs/*.eval by default; --export-submission populates required profile)
   spof-bench-verify --pack core --eval logs/<run>.eval --strict-submission --export-submission results/submissions/<slug>.submission.json
   ```
   `--strict-submission` enforces exact `base` group coverage (64 games), `runoff_samples == 1500`, tolerance `<= 1e-4`, non-empty model metadata, non-null `profile`, and privacy scanning (credentials, PII, and local user paths) on the exported submission.

   Confirm the output ends with:
   `[PASS] verified 64 items against forkbench_core_v0.7.json: max |ΔV_live - ΔV_replay| = 0.0000`

   *Why export a submission JSON?* Full raw evaluation logs with chain-of-thought text are typically 15–45 MB each. `--export-submission` strips verbose prose/CoT while retaining the exact deterministic per-period `action_bundles`, `probe_counts`, metadata, `profile`, and verified metrics (~200–400 KB) — and for Inspect AI `.eval` logs (which do not store a precomputed `profile`), `--export-submission` is required under `--strict-submission` so `spof-bench-verify` populates `profile` from deterministic replay. GitHub Actions CI then replays your entire 64-game run automatically in pull requests without bloating git history.

3. **Open a Pull Request on GitHub** committing **only** `results/submissions/<slug>.submission.json` using `.github/PULL_REQUEST_TEMPLATE.md` and include:
   - Exact model identifier, provider, date evaluated, and decoding parameters (`temperature`, `reasoning_effort` / thinking config mapped from `--reasoning-effort`, `--thinking-budget`, and `--enable-thinking`, `max_tokens`, `max_tool_rounds`).
   - Summary metrics (`Base ΔV`, `Backup Selectivity`, `Loss-Cut Rate`, `1-Hop`, `2-Hop`, `Cold`).
   - Optional external link to your full raw transcript archive (do **not** commit multi-megabyte raw transcripts or `.ckpt.jsonl` files directly into git).

   GitHub Actions CI automatically runs `spof-bench-verify --pack core --eval "$f" --strict-submission` on every `results/submissions/*.submission.json` file in your PR. Once CI passes, maintainers ingest the verified entry via `scripts/ingest_submission.py`.

## Track 2: Held-Out Private-Split Verification (Planned for v0.8 · Waitlist)

Track 2 (contamination-free private splits with pluggable disjoint fictional vendor vocabularies and undisclosed random seeds, issuing a **Held-Out Verified** badge) is **planned for v0.8** and is not yet a live v0.7 badge (see [`docs/protocol.md`](protocol.md)). In v0.7, all live leaderboard entries use Track 1 (`0.0000` deterministic offline replay verification on the frozen public `Core Base-64` pack). To join the v0.8 waitlist / register early interest, open an issue via the [Held-Out Evaluation Request](https://github.com/UAIRI/SPOF-Bench/issues/new?template=held_out_eval_request.md) issue template.
