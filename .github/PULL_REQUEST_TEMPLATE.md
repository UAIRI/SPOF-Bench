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
- [ ] Ran `PYTHONPATH=src python scripts/verify_replay.py --pack artifacts/forkbench_core_v0.7.json --eval <file> --groups base --strict --tol 1e-4` (or `spof-bench-verify --pack core --eval <file> --groups base --strict --pack-bundle <bundle.json>`)
- [ ] If evaluated via Inspect AI, exported the `.eval` log via `spof-bench-export-inspect --eval <run.eval> --out <eval.json>` before packing
- [ ] Confirmed `max |ΔV_live - ΔV_replay| == 0.0000` with 64/64 `base` items, `runoff_samples == 1500`, and zero secondary-metric or probe-budget mismatches
- [ ] Confirmed compact submission bundle is under 1 MB and zero API keys, secrets, or multi-megabyte raw checkpoint files are committed
- [ ] Attached optional link to full transcript archive for maintainer audit
