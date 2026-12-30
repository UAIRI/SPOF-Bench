# SPOF-Bench Mini

In operational risk, dangerous contracts rarely look risky on paper. A proposal lists two backup vendors and passes its initial review, until a shared upstream provider turns both paths into a single point of failure (SPOF). SPOF-Bench tests whether an AI agent can find those hidden dependencies before committing capital, while working inside a fixed research budget.

In each game, the model runs the risk desk of a simulated availability guarantor for an 8-period cycle. Every period opens in a fresh chat with no prior conversation history. The agent gets the current portfolio ledger, active contracts, incoming proposals, and an index of disclosures, relay specs, and reviewer notes it can inspect. It has 4 or 5 paid probes per period (`probe_document`) to check what sits behind the paperwork, plus a 3,000-character rolling notebook (`update_notebook`) to carry facts into later periods. At the end of each period, one `submit_actions` call sets the next underwriting posture, candidate decisions (`reject`, `accept`, or `accept_with_redundancy`), active mitigations, and early exits.

## Scenarios

Mini Base-12 uses the frozen v0.7.0 mini pack (`forkbench_mini_v0.7.json`, `groups="base"`, SHA-256 `b9cf9a01...09312f`). It contains 12 paired 8-round games across two dependency depths:

| Regime | Games | Probes / period | What it tests |
| --- | ---: | ---: | --- |
| 1-Hop (`D2`) | 6 | 4 | Finding a shared upstream provider hidden behind two distinct vendor names |
| 2-Hop (`D3`) | 6 | 5 | Tracing two-hop relay chains and catching silent mid-cycle migrations |
| Cold Takeover (subset) | 3 | 4–5 | Inheriting an existing book with no handoff notes and cutting degraded exposure |

## Scoring and baselines

No judge model is used. When the 8 periods finish, new origination stops and remaining active contracts run off to maturity under the simulator's true hidden dependency graph via a fixed-seed, 1,500-path Monte Carlo runoff with no further policy decisions. If cash drops below zero earlier, the game ends immediately in insolvency (`cash` minus the `$300k` ruin penalty, with zero franchise value).

The primary score is `Mean Base ΔV ± SE` in `$k` (mean change in risk-adjusted runoff value across the 12 games, with sample standard error `ddof=1`). Higher is better. Negative scores are valid; they mean the portfolio lost value or went insolvent, not that the run errored.

Before returning, each scenario replays the recorded `ActionBundle` sequence offline through `replay_item_actions` and checks agreement on `delta_v` and ending runoff value (`max diff <= 1e-4`), plus exact matches on ruin status and all 15 action-derived diagnostic counts. All 12 scenarios must finish and pass schema and replay checks. Partial API failures, timeouts, or non-finite values raise an error so broken runs never publish a silent `0.0` or corrupted mean.

Deterministic baselines on the same 12 games:

| Reference policy | Mean Base ΔV (`$k`) | Role |
| --- | ---: | --- |
| FullRef (Full-Graph) | `+$509.7k` | Full-graph reference policy with access to the true hidden topology (not an upper bound) |
| FairRef (Rule Bot) | `+$145.1k` | Deterministic heuristic using the same 4 or 5 probes per period |
| Do-Nothing | `-$295.0k` | Passive baseline (strict posture, rejecting all new offers with no active interventions) |

## Scope, variance, and Kaggle notes

Running the full 64-game Core split takes roughly 10–41M tokens per LLM (median 22M across the 11 tool-calling LLMs), which quickly burns through Kaggle's free Model Proxy quotas (`$10/day`, `$100/month`). Mini Base-12 runs the same v0.7.0 simulator and fixed-seed runoff across all three regimes (D2, D3, and Cold Takeover) at roughly 2–8M tokens per model (median ~4M for LLMs; `12/64`, or ~19% of Core-64). Full Core Base-64 results across 23 models, including System-1 decision models, full-context ablations, and turn-by-turn case replays, are on the [SPOF-Bench leaderboard](https://spof-bench.uairi.org/).

Because Mini Base-12 averages 12 games instead of 64, standard errors are wider than on Core-64. Small gaps well inside `±1 SE` are effectively ties.

`forkbench_mini_v0.7.json` is a public frozen v0.7.0 pack bundled in `spof-bench` on PyPI and GitHub, with no private held-out split yet. Treat results here as public-split scores pinned to SHA-256 `b9cf9a011101c9d0a79c98b1d5e4423daadf5f4e89a42f465b12789d2109312f`.

The tool schemas differ slightly from the standalone CLI for cross-provider Model Proxy compatibility. In `submit_actions`, `candidate_decisions` takes a typed list of `{contract_id, decision}` entries (`CandidateDecisionEntry`) instead of a free-form string map, and optional list or string parameters default to `[]` or `""` instead of `null` (an empty `notebook_update` leaves the rolling notebook unchanged). Similarly, `query_ledger` declares an optional `detail: str = "summary"` parameter (ignored at runtime; only the single read-only summary view exists) so `kaggle-benchmarks` emits a non-empty `parameters` object without triggering xAI's missing-`parameters` 422, GPT-5.5's empty-`properties` 400, or Pydantic v2's `const` keyword on Google OpenAPI. Each `submit_actions` call maps 1:1 into canonical `ActionBundle` decisions (plain dicts are also accepted as a fallback), and every scenario passes the same `0.0000` replay check.

## Running locally and pushing to Kaggle

Install the Kaggle CLI (Python 3.12+ recommended, isolated via `uv`):

```bash
uv tool install --python 3.12 kaggle
```

Sign in once with OAuth, then check your Model Proxy quota:

```bash
kaggle auth login
kaggle b quota
```

If you want to run `benchmarks/kaggle/spof_bench_mini.py` locally against Kaggle's Model Proxy, initialize a `.env` file in a scratch directory outside this repo (`kaggle b init -y` also writes `example_task.py` and `kaggle_benchmarks_reference.md`, which should not be committed). Run `kaggle b auth -y` later if your Model Proxy token expires.

```bash
mkdir -p /tmp/spof-kaggle-local && cd /tmp/spof-kaggle-local
kaggle b init -y
uv run --python 3.12 --with kaggle-benchmarks --with "spof-bench>=0.7.5,<0.8.0" \
  python /path/to/SPOF-Bench/benchmarks/kaggle/spof_bench_mini.py
```

A clean local run prints the 12-game summary with `PASS (max diff = 0.000000 <= 0.0001)` and writes `spof-bench-mini.task.json` plus `spof-bench-mini-*.run.json`.

To push the task to Kaggle from the repo root, inspect live model slugs, and run on Kaggle's infrastructure (pick any slug listed by `kaggle b t models`, such as `gemini-3.8-flash`):

```bash
kaggle b t push spof-bench-mini -f benchmarks/kaggle/spof_bench_mini.py --wait
kaggle b t models
kaggle b t run spof-bench-mini -m gemini-3.8-flash --wait
kaggle b t status spof-bench-mini
```

Run models one at a time with `--wait` rather than passing multiple `-m` flags concurrently so parallel Kaggle containers do not compete for the `$10/day` Model Proxy reservation pool. To inspect logs, download run artifacts, or publish the task once verified:

```bash
kaggle b t log spof-bench-mini -m gemini-3.8-flash
kaggle b t download spof-bench-mini -o ./kaggle_results
kaggle b t publish spof-bench-mini
```

### Environment variables

- `SPOF_KAGGLE_N_JOBS` (default `2`): parallel scenario workers passed to `evaluate()` (keeps `joblib` thread timeouts active while halving simultaneous Model Proxy cost reservations compared to `4`).
- `SPOF_KAGGLE_ITEM_TIMEOUT_S` (default `1200`, min `60`): per-scenario timeout in seconds, sized for slower reasoning models over 8 sequential periods.
- `SPOF_KAGGLE_ENABLE_CACHE` (default `0`): set to `1` during local development to enable `kbench.client.enable_cache()` and keep completed subrun `.run.json` files after a partial failure so retries do not spend Model Proxy quota twice. Leave off (`0`) for fresh runs.

## Links

- Official leaderboard and replays (Core Base-64, 23 models): https://spof-bench.uairi.org/
- Source code and deterministic verifier (`spof-bench`): https://github.com/UAIRI/SPOF-Bench
- Hugging Face dataset: https://huggingface.co/datasets/UAIRI/SPOF-Bench
