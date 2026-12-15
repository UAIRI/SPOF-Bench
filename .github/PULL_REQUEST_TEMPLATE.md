## Submission Type
- [ ] Leaderboard Model Submission (Core Base-64 v0.7.0)
- [ ] Code / Documentation / Bug Fix

## Model & Run Configuration (Required for Leaderboard PRs)
- **Model Display Name:**
- **Exact API Model ID & Provider:**
- **Date Evaluated (UTC):**
- **Decoding Settings:** `temperature=`, `max_tokens=`, `reasoning_effort / thinking=`, `max_tool_rounds=12`
- **Pack & Runner Verified:** `core` (`artifacts/forkbench_core_v0.7.json`, `--groups base`, 64 games) via `spof-bench`, `spof-bench-dm`, or `inspect eval spof_bench/spofbench_core_v07`

## Headline Results
- **Net Gain (`Base ΔV`):** `± SE`
- **Backup Selectivity (`TrapSel Plain`):** `pp`
- **Loss-Cut Rate (`Active Recall`):** `%`
- **Splits (`1-Hop` / `2-Hop` / `Cold`):**

## Verification Checklist
- [ ] Ran `spof-bench-verify --pack core --eval <file> --strict-submission --export-submission results/submissions/<model-slug>.submission.json` (includes replay parity, metadata/profile checks, and privacy scanning)
- [ ] Confirmed `max |ΔV_live - ΔV_replay| == 0.0000`
- [ ] Committed **only** `results/submissions/<model-slug>.submission.json` — zero API keys (`OPENAI_API_KEY`, `OPENROUTER_API_KEY`, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY`, `TYPESAFE_API_KEY`), secrets, raw transcripts, or `.ckpt.jsonl` files committed
- [ ] Attached optional external link to full transcript archive for maintainer audit
