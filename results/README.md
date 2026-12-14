# Verified Evaluation Results (v0.7.0)

This directory stores machine-readable leaderboard summaries and compact CI-replayable action submissions derived from full 64-game Core Base-64 evaluation logs that passed deterministic offline replay verification (`max |ΔV_live - ΔV_replay| == 0.0000`).

- `leaderboard_v0.7.json` — Complete 11-model summary metrics (6 tool-calling LLMs + 5 System-1 decision models across `All / 1-Hop / 2-Hop / Cold Takeover`), non-LLM reference policies, dataset validation checks (including `qc_l2` numeric leakage audits), and all 55 paired Choice A tests.
- `submissions/*.submission.json` — Compact deterministic action-bundle submissions (~320–370 KB per model, exported via `spof-bench-verify --export-submission`) for all 11 published leaderboard entries. GitHub Actions CI replays every file in `submissions/` against `artifacts/forkbench_core_v0.7.json` on every push and pull request to verify `0.0000` parity.

Multi-megabyte raw model transcripts with full chain-of-thought text (14–45 MB per model) are omitted from git history to keep clones lightweight. Curated round-by-round replay traces powering [spof-bench.uairi.org/replays.html](https://spof-bench.uairi.org/replays.html) are stored in `site/data/replays_data.json`.
