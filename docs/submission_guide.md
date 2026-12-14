# Leaderboard Submission Guide

SPOF-Bench maintains two verification tracks:

## Track 1: Public CI Replay-Verified Submission (Pull Request)

1. **Configure your provider API key and run the frozen primary split (`Core Base-64`):**

   Set the environment variable matching your provider (`OPENAI_API_KEY`, `OPENROUTER_API_KEY`, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY`, or `TYPESAFE_API_KEY` for TypeSafe Jev decision models):

   ```bash
   export OPENAI_API_KEY="sk-..."   # or OPENROUTER_API_KEY / ANTHROPIC_API_KEY / GEMINI_API_KEY
   spof-bench \
     --pack core --groups base \
     --provider openai --model YOUR_MODEL \
     --max-tool-rounds 12 --workers 8 \
     --checkpoint ckpt_run.jsonl \
     --save-transcripts --out eval_run.json
   ```
   *(Or via UK AISI Inspect AI: `inspect eval spof_bench/spofbench_core_v07 --model PROVIDER/MODEL` — which saves transcripts automatically; or via `spof-bench-dm` for System-1 decision models.)*

2. **Verify deterministic offline replay and export a compact CI-replayable submission:**
   ```bash
   spof-bench-verify \
     --pack core \
     --eval eval_run.json \
     --tol 1e-4 \
     --export-submission results/submissions/your-model-slug.submission.json
   ```
   Confirm the output ends with:
   `[PASS] verified 64 items against forkbench_core_v0.7.json: max |ΔV_live - ΔV_replay| = 0.0000`

   *Why export a submission JSON?* Full raw evaluation logs with chain-of-thought text are typically 15–45 MB each. `--export-submission` strips verbose prose/CoT while retaining the exact deterministic per-period `action_bundles`, metadata, and verified metrics (~200–400 KB), so GitHub Actions CI replays your entire 64-game run automatically in pull requests without bloating git history.

3. **Open a Pull Request on GitHub** committing **only** `results/submissions/your-model-slug.submission.json` using `.github/PULL_REQUEST_TEMPLATE.md` and include:
   - Exact model identifier, provider, date evaluated, and decoding parameters (`temperature`, `reasoning_effort` / thinking config, `max_tokens`, `max_tool_rounds`).
   - Summary metrics (`Base ΔV`, `Backup Selectivity`, `Loss-Cut Rate`, `1-Hop`, `2-Hop`, `Cold`).
   - Optional external link to your full raw transcript archive (do **not** commit multi-megabyte raw transcripts or `.ckpt.jsonl` files directly into git).

   GitHub Actions CI automatically runs `spof-bench-verify --pack core` on every `results/submissions/*.submission.json` file in your PR. Once CI passes, maintainers ingest the verified entry via `scripts/ingest_submission.py`.

## Track 2: Held-Out Private-Split Verification

To earn the **Held-Out Verified** badge on contamination-free splits (undisclosed private seeds `50,000–59,999` and disjoint fictional vendor vocabularies kept outside this public repository), submit a request via the [Held-Out Evaluation Request](https://github.com/UAIRI/SPOF-Bench/issues/new?template=held_out_eval_request.md) issue template.

- **Turnaround SLA:** Maintainers triage new requests within **2 business days** and target evaluation completion within **5–10 business days** once API access is confirmed.
- **API Cost Responsibility:** Submitting labs/organizations cover their own API inference costs. UAIRI charges **no maintainer evaluation fee**.
- **Maintainer Contact Channel:** Public tracking occurs on the GitHub issue thread; private coordination and credential exchange occur via **contact@uairi.org**.
- **Secure Credential Handoff:** **Never post API keys or secrets in public GitHub issues, pull requests, or git commits.** After triage, maintainers reach out privately via `contact@uairi.org` to coordinate delivery of a **temporary, rate-limited, spending-capped, revocable API key** (or scoped endpoint token). Revoke the key immediately once maintainers confirm completion.

### Maintainer Workflow (Private-Split Generation & Ingestion)

Private lexicons and generated private packs are **never committed to git or published to PyPI**. Maintainers generate and verify private splits locally into an untracked directory (e.g., `/tmp/spof_private/` or `private_splits/`):

```bash
# 1. Build a private held-out pack using an external disjoint lexicon JSON
python scripts/build_v07_packs.py \
  --private-preset private_core_v07 \
  --lexicon-file /path/to/private_lexicon_v07.json \
  --private-out private_splits/forkbench_private_core_v0.7.json \
  --private-audit-out private_splits/private_core_v0.7_audit.json

# 2. After running and verifying the model on the private split, record the badge metadata
python scripts/ingest_submission.py \
  --submission results/submissions/your-model-slug.submission.json \
  --key your_model_key \
  --label "Your Model Name" \
  --family "Your Org" \
  --held-out-verified \
  --held-out-split-version "Private Split v0.7" \
  --held-out-verified-date 2026-12-10
```
