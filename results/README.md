# Verified Evaluation Results (v0.7.0)

This directory stores machine-readable leaderboard summaries derived from full 64-game Core Base-64 evaluation logs that passed deterministic offline replay verification (`max |ΔV_live - ΔV_replay| == 0.0000`).

- `leaderboard_v0.7.json` — Complete 10-model summary metrics (5 tool-calling LLMs + 5 System-1 decision models across `All / 1-Hop / 2-Hop / Cold Takeover`), non-LLM reference policies, dataset validation checks, and paired Choice A tests.

Full raw model transcripts (14–41 MB per model) are omitted from git history to keep repository clones lightweight (`< 10 MB`). Curated round-by-round replay traces powering [spof-bench.uairi.org/replays.html](https://spof-bench.uairi.org/replays.html) are stored in `site/data/replays_data.json`.
