## Submission Type
- [ ] Leaderboard Model Submission (Core Base-64 v0.7.0)
- [ ] Code / Documentation / Bug Fix

## Model & Run Configuration (Required for Leaderboard PRs)
- **Model Display Name:**
- **Exact API Model ID & Provider:**
- **Date Evaluated (UTC):**
- **Decoding Settings:** `temperature=`, `max_tokens=`, `reasoning_effort / thinking=`, `max_tool_rounds=12`
- **Pack Verified:** `artifacts/forkbench_core_v0.7.json` (`--groups base`, 64 games)

## Headline Results
- **Net Gain (`Base ΔV`):** `± SE`
- **Backup Selectivity (`TrapSel Plain`):** `pp`
- **Loss-Cut Rate (`Active Recall`):** `%`
- **Splits (`1-Hop` / `2-Hop` / `Cold`):**

## Verification Checklist
- [ ] Ran `spof-bench-verify --pack core --eval <file> --require-group base --export-submission results/submissions/<model>.submission.json --tol 1e-4`
- [ ] Confirmed `max |ΔV_live - ΔV_replay| == 0.0000`
- [ ] Confirmed zero API keys, secrets, or multi-megabyte raw checkpoint files are committed
- [ ] Attached link to full transcript archive for maintainer audit
