# Leaderboard Submission Guide

SPOF-Bench maintains two verification tracks:

## Track 1: Public Replay-Verified Submission (Pull Request)

1. **Run the frozen primary split (`Core Base-64`):**
   ```bash
   PYTHONPATH=src python -m forkbench.cli \
     --pack artifacts/forkbench_core_v0.7.json --groups base \
     --provider openai --model YOUR_MODEL \
     --max-tool-rounds 12 --workers 8 \
     --checkpoint artifacts/ckpt_run.jsonl \
     --save-transcripts --out artifacts/eval_run.json
   ```
   *(Or via UK AISI Inspect AI: `inspect eval src/forkbench/inspect_adapter.py@spofbench_core_v07 --model PROVIDER/MODEL`.)*

2. **Run deterministic offline replay verification:**
   ```bash
   PYTHONPATH=src python scripts/verify_replay.py \
     --pack artifacts/forkbench_core_v0.7.json \
     --eval artifacts/eval_run.json \
     --tol 1e-4
   ```
   Confirm the output ends with:
   `[PASS] verified 64 items against forkbench_core_v0.7.json: max |ΔV_live - ΔV_replay| = 0.0000`

3. **Open a Pull Request on GitHub** using `.github/PULL_REQUEST_TEMPLATE.md` and include:
   - Exact model identifier, provider, date evaluated, and decoding parameters.
   - Summary metrics (`Base ΔV`, `Backup Selectivity`, `Loss-Cut Rate`, `1-Hop`, `2-Hop`, `Cold`).
   - Verification output and a downloadable link to the saved `eval_run.json` transcript archive for maintainer audit.

## Track 2: Held-Out Private-Split Verification

To earn the **Held-Out Verified** badge on contamination-free splits (disjoint fictional vendor vocabularies and undisclosed random seeds), submit a request via the [Held-Out Evaluation Request](https://github.com/UAIRI/SPOF-Bench/issues/new?template=held_out_eval_request.md) issue template.
