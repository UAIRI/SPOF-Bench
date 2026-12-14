# Leaderboard Submission Guide

SPOF-Bench maintains two verification tracks:

## Track 1: Public CI Replay-Verified Submission (Pull Request)

1. **Run the frozen primary split (`Core Base-64`):**
   ```bash
   spof-bench \
     --pack core --groups base \
     --provider openai --model YOUR_MODEL \
     --max-tool-rounds 12 --workers 8 \
     --checkpoint ckpt_run.jsonl \
     --save-transcripts --out eval_run.json
   ```
   *(Or via UK AISI Inspect AI: `inspect eval forkbench/spofbench_core_v07 --model PROVIDER/MODEL` — or `spof_bench/spofbench_core_v07` — which sets `save_transcripts=True` by default. Then export the `.eval` log to replay-compatible JSON with:)*
   ```bash
   spof-bench-export-inspect --eval logs/YOUR_RUN.eval --out eval_run.json
   ```

2. **Verify deterministic offline replay and pack a compact CI-replayable bundle (< 500 KB):**
   ```bash
   spof-bench-verify \
     --pack core \
     --eval eval_run.json \
     --groups base --strict \
     --tol 1e-4 \
     --pack-bundle results/submissions/your-model-slug.submission.json
   ```
   *(Equivalent standalone command: `spof-bench-bundle --pack core --eval eval_run.json --out results/submissions/your-model-slug.submission.json` — or commit under `submissions/<model_slug>/replay_bundle.json`.)*

   Confirm the output ends with:
   `[PASS] verified 64 items against forkbench_core_v0.7.json: max |ΔV_live - ΔV_replay| = 0.0000`

   *Why pack a compact bundle?* Full raw evaluation logs with chain-of-thought text are typically 15–45 MB each. `--pack-bundle` (alias `--export-submission`) strips verbose prose/CoT while retaining `run_metadata`, `profile`, per-item scores, deterministic per-period `action_bundles`, and minimal `probe_calls` (~300–450 KB, well under the 1 MB CI limit), so GitHub Actions CI replays your entire 64-game run automatically in pull requests without bloating git history.

3. **Open a Pull Request on GitHub** committing **only** your compact submission bundle (`results/submissions/your-model-slug.submission.json` or `submissions/your-model-slug/replay_bundle.json`) using `.github/PULL_REQUEST_TEMPLATE.md` and include:
   - Exact model identifier, provider, date evaluated, and decoding parameters (`temperature`, `reasoning_effort` / thinking config, `max_tokens`, `max_tool_rounds`).
   - Summary metrics (`Base ΔV`, `Backup Selectivity`, `Loss-Cut Rate`, `1-Hop`, `2-Hop`, `Cold`).
   - Optional external link to your full raw transcript archive (do **not** commit multi-megabyte raw transcripts or `.ckpt.jsonl` files directly into git).

   GitHub Actions CI (`.github/workflows/verify-submission.yml`) automatically enforces the 1 MB bundle size limit and runs `scripts/verify_replay.py --pack artifacts/forkbench_core_v0.7.json --groups base --strict --track auto --tol 1e-4` (verifying `pack_hash`, `runoff_samples == 1500`, 64/64 `base` completeness, `full_context_ablation` track compliance, probe-budget compliance, secondary metrics, and `profile` parity). Once CI passes, maintainers ingest the verified entry via `scripts/ingest_submission.py`.

## Track 2: Held-Out Private-Split Verification

To earn the **Held-Out Verified** badge on contamination-free splits (disjoint fictional vendor vocabularies and undisclosed random seeds), submit a request via the [Held-Out Evaluation Request](https://github.com/UAIRI/SPOF-Bench/issues/new?template=held_out_eval_request.md) issue template.
