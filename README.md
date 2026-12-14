# SPOF-Bench

**English** | [简体中文](README.zh-CN.md) | [日本語](README.ja.md) | [Français](README.fr.md)

[![Website](https://img.shields.io/badge/Website-spof--bench.uairi.org-2563eb)](https://spof-bench.uairi.org/)
[![PyPI](https://img.shields.io/badge/PyPI-spof--bench-0284c7)](https://pypi.org/project/spof-bench/)
[![Organization](https://img.shields.io/badge/By-UAIRI-0ea5e9)](https://uairi.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-34d399.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue.svg)](pyproject.toml)
[![Inspect AI](https://img.shields.io/badge/Inspect%20AI-Compatible-a78bfa.svg)](src/spof_bench/inspect_adapter.py)
[![Decision Models](https://img.shields.io/badge/Protocol-LLMs%20%2B%20Decision%20Models-14b8a6.svg)](src/spof_bench/decision_model.py)

**SPOF-Bench** is an eight-round **simulated-operations AI benchmark** maintained by [UAIRI](https://uairi.org/) for evaluating how **tool-calling LLM agents** and **System-1 decision models** detect and manage hidden single points of failure (SPOFs).

Two third-party vendors presented as mutual backups may depend on the same upstream provider, causing one outage to take down both paths at once. Unlike post-incident debugging benchmarks, SPOF-Bench requires models to verify vendor dependencies under a fixed inspection budget before signing, re-assess active contracts as upstream health degrades or relays silently migrate, and trade off adding backup, exiting early, and holding active exposure.

- **Interactive Leaderboard, 3D Topology Lab, 60s Playable Round & Case Replays:** [spof-bench.uairi.org](https://spof-bench.uairi.org/)
- **Evaluation Protocol & Metrics:** [docs/protocol.md](docs/protocol.md)
- **Leaderboard Submission Guide:** [docs/submission_guide.md](docs/submission_guide.md)

---

## Core v0.7.0 Base-64 Leaderboard (18 Verified Models)

Primary split: **64 paired frozen games** (`32` 1-Hop D2 + `32` 2-Hop D3, including `4` no-handoff Cold Takeover games; `8` operating rounds each; `30` degree-symmetric synthetic vendors over `10` hidden Markov cores; fixed-seed, policy-free `1,500`-path Monte Carlo runoff valuation). Every evaluated entry passes deterministic offline replay verification (`max |ΔV_live − ΔV_replay| == 0.0000`). Across all `22` realistic ±20%–30% scoring-parameter perturbations, the 18-model live ranking holds `min Spearman ρ = 0.9856` (`min τ = 0.9346`; all 8 tool-calling LLMs stay in strict `ρ = 1.0000` exact order, the top three `#1 Gemini 4 Neon (Med)`, `#2 Perplexity Decider V1.2`, and `#3 Claude Opus 5.5 (Med)` remain invariant across all 22 perturbations, and `12/23` regimes including extreme cash-only keep exact 18-model order, `min ρ = 0.9422`).

[![SPOF-Bench v0.7.0 Core Base-64 Leaderboard](https://raw.githubusercontent.com/UAIRI/SPOF-Bench/main/assets/spof_bench_v07_leaderboard.png)](https://spof-bench.uairi.org/)

> **Full interactive leaderboard, split filters (`All / 1-Hop / 2-Hop / Cold`), 3D Topology Lab, 60s playable round, and round-by-round case replays:**
> **[https://spof-bench.uairi.org/](https://spof-bench.uairi.org/)**

---

## Decision Model Evaluation Protocol (System-1)

Non-autoregressive **System-1 decision models** (`Perplexity Decider V1.2`, `Liquid d1.3-ultra`, `Clef 2`, `Drex Max Finance`, `Clef Flash`, `Gemini Decision 1`, `Jev-1.14.0`, `Jev-1.13.0`, `Microsoft-Decision-1.1`, `GPT-6 Luna Decisions`) score typed closed-set schemas in a single forward pass (~100–800 ms latency, `$0.12–$1.58` per 64-game run) without chain-of-thought generation.

SPOF-Bench ships a vendor-neutral adapter ([src/spof_bench/decision_model.py](src/spof_bench/decision_model.py)) and installed CLI runner (`spof-bench-dm`, with a compatibility wrapper at [scripts/run_decision_model.py](scripts/run_decision_model.py)) supporting both **OpenRouter Decisions API** (`/api/alpha/decisions`) and **TypeSafe Jev** (`/v1/systemone`) under two protocols:

- **Official Scoreboard Protocol (`Mode A · Full-Context Direct Action Head`, default):** Each round, the model sees the full period state plus all vendor disclosures and relay specs and directly answers closed-set choices (`next_posture`, per-candidate `reject / accept / accept_with_redundancy`, per-active-contract `keep / mitigate / early_exit`) with zero external solvers or heuristics.
- **Diagnostic Calibration Probe (`Mode B · Belief Optimizer`, `--mode belief_optimizer`):** Queries binary risk probabilities (`p_fake`, `p_deg`) interactively or in full-context to separate zero-CoT multi-hop graph perception (AUROC) from rare-event economic calibration (ECE).

> **Protocol Comparability Note:** The overview leaderboard displays all 18 verified models together (8 probe-budgeted LLM agents with 4–5 checks/round alongside 10 full-context Mode A System-1 decision models) for direct side-by-side comparison. Because the two tracks differ in disclosure access, use the website's protocol filter (`Tool-Calling LLMs` / `Decision Models`) or the matched within-protocol Holm-Bonferroni tables on the Methodology page for strict same-protocol comparisons.

### Key Empirical Findings

1. **Frontier LLM 2-hop resilience and 18-model leadership.** All three Western frontier LLMs tie statistically atop tool-calling pre-signing Backup Selectivity (`Gemini 4 Neon +58.0pp`, `GPT-6.3-Astra +56.9pp`, `Claude Opus 5.5 +56.7pp`; all pairwise $p \ge 0.60$), yet diverge by `$218.8k` in net wealth ($p_{\mathrm{Holm}} = 0.0001$). Even under a 4–5 checks/round budget, `Gemini 4 Neon (Med)` holds near-zero 2-Hop decay (`+$534.0k` → `+$516.7k`) to lead all 18 models at `+$525.3k ± 61.7k` (`+$79.5k` over full-context `Perplexity Decider V1.2`, $p = 0.0222$; `+$106.1k` over `Claude Opus 5.5`, $p_{\mathrm{Holm}} = 0.0230$; `+$139.0k` over `Qwen4-Max`, $p_{\mathrm{Holm}} = 0.0013$; `+$218.8k` over `GPT-6.3-Astra`) while leading the 8 tool-calling LLMs in Active Loss-Cut Recall (`46.2%`) and Silent-Switch Re-Probing (`81.6%`).
2. **`Claude Opus 5.5 (Med)` (#3, `+$419.2k`) vs. `GPT-6.3-Astra (Med)` (#9, `+$306.5k`): efficiency vs. aggressive intake pathology.** Using `1.06M` output tokens (`0.52M` thinking, `1/6.8` of `Gemini 4 Neon`), `Claude Opus 5.5` leads all 18 models on True-Dual Capture (`95.5%`) and leads tool-calling LLMs on Cold Takeover (`+$155.1k`, Game #51 `+$727.0k`), before dropping `-$187.5k` on 2-Hop (`+$325.5k`). `GPT-6.3-Astra` leads all 18 models on Active Loss-Cut Precision (`88.0%`, `132/150`) and leads tool-calling LLMs on Primary-Doc Share (`97.7%`) and Safe-Single Capture (`80.6%`) at the lowest LLM token spend (`10.0M`), yet drops to `+$306.5k` because `79.5%` aggressive posture (`407/512` rounds) injects `+18pp` adverse selection (Cold Takeover `-$256.0k`) while parallel tool-batching cuts Layer-1.5 relay follow-ups to `6.2%` (vs. `21.5%–21.7%` for Gemini/Opus).
3. **Massive `$845.4k` bifurcation across 10 System-1 Decision Models (`+$445.8k` to `-$399.6k`).** Under full disclosure context at `$0.12` for 64 games (`425×` cheaper than `Gemini 4 Neon`), open-weight 27B `Perplexity Decider V1.2` takes #2 overall (`+$445.8k ± 58.6k`) while leading all 18 models on Backup Selectivity (`+83.8pp`), Cold Takeover (`+$285.0k`), and Safe-Single Capture (`84.9%`), holding `+$416.6k` on 2-Hop. `Liquid d1.3-ultra` (`+$388.5k`, `$0.26`) ranks #4 overall (#2 Cold Takeover `+$174.8k`, near-zero 2-Hop decay `-$30.7k`), and finance-tuned `Drex Max Finance` (`+$312.1k`, `$0.33`) hits `+80.8pp` selectivity (`7.0%` fake-backup plain intake) with `+$88.3k` Cold Takeover. By contrast, `Clef 2` (`+$382.0k`, `$1.58`) leads 1-Hop (`+$548.9k`, `76.9%` active precision) before plunging `-$333.7k` on 2-Hop (`+$215.2k`), while frontier-lab generalist decision models collapse under extreme risk aversion: `Gemini Decision 1` (`-$40.9k`, `$0.47`, `93.2%` recall at `9.9%` precision across `609` exits) trails `Gemini 4 Neon` by `-$566.3k` ($p < 10^{-10}$), and `GPT-6 Luna Decisions` (`-$399.6k`, `$0.38`, `97.5%` offer rejection, `7.2%` active precision) finishes `-$148.1k` below Do-Nothing.
4. **Diagnosis-to-action gap and generational resolution.** `DeepSeek-V4.1-Flash-1017 (isoquant)` reaches `+50.1pp` selectivity with only `7.4%` active loss-cutting, trailing `Qwen4-Max` (`+$386.3k`, `42.0%` active loss-cutting). In Game #38 (`CORE_V07_038_D3_BASE`), both `Qwen4-Max` and `GLM-5.4` map `Fjord-Ledger-Store` in Round 11, yet after Round 15 failure `Qwen4-Max` clears exposed deals (`+$781.5k`) while `GLM-5.4` executes zero exits (`+$199.1k`). Across the 4 Cold Takeover games, six models finish positive: `Perplexity Decider V1.2` (`+$285.0k`), `Liquid d1.3-ultra` (`+$174.8k`), `Claude Opus 5.5` (`+$155.1k`), `Gemini 4 Neon` (`+$111.3k`), `Drex Max Finance` (`+$88.3k`), and `GLM-5.4` (`+$12.4k`). Within System-1 families, SPOF-Bench cleanly separates `Clef Flash → Clef 2` (`+$286.7k`, $p = 9.4 \times 10^{-9}$) and minor upgrade `Jev-1.13.0 → 1.14.0` (`+$115.5 ± 20.2k`, $p = 3.2 \times 10^{-7}$, `49/64` wins).

---

## Quickstart

### 1. Install (10-Second Quickstart)

Frozen `v0.7.0` benchmark packs (`core`, `mini`, `clean4t0`) are bundled directly inside the PyPI wheel:

```bash
pip install spof-bench
# Optional: include UK AISI Inspect AI integration
pip install "spof-bench[inspect]"

# Zero-cost offline smoke test (runs immediately with bundled mini pack)
spof-bench --pack mini --provider mock --model frontier_multihop --max-items 2
spof-bench-dm --pack mini --provider mock --max-items 2 --out /tmp/dm_smoke.json
```

Or install from source for development:

```bash
git clone https://github.com/UAIRI/SPOF-Bench.git
cd SPOF-Bench
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[inspect,dev]"
pytest -q
```

> **Package Namespace Note:** `spof_bench` is the canonical Python API and Inspect AI task namespace (`spof_bench/spofbench_*`); legacy `forkbench` imports, CLI (`forkbench-eval`), and Inspect aliases remain supported for backward compatibility through v0.7.x.

### 2. Run Evaluation

Set the API key environment variable for your chosen provider before running live evaluations:

| Provider | Environment Variable |
| :--- | :--- |
| OpenAI / OpenAI-compatible | `OPENAI_API_KEY` |
| OpenRouter (LLMs & Decisions API) | `OPENROUTER_API_KEY` |
| Anthropic | `ANTHROPIC_API_KEY` |
| Google Gemini | `GEMINI_API_KEY` |
| TypeSafe Jev (Decision Models) | `TYPESAFE_API_KEY` |

#### Option A — UK AISI Inspect AI (Tool-Calling LLMs, Recommended)

```bash
# Fast 12-game smoke test
inspect eval spof_bench/spofbench_mini_v07 --model openai/your-model

# Full 64-game primary leaderboard run (saves replayable transcripts by default)
inspect eval spof_bench/spofbench_core_v07 --model openai/your-model
# Wheel compatibility alias: inspect eval forkbench/spofbench_core_v07 --model openai/your-model
```

#### Option B — Native CLI (Tool-Calling LLMs with Resumable Checkpoints)

Supports OpenAI-compatible APIs (OpenAI, OpenRouter, DeepSeek, DashScope, etc.), Anthropic, and Google Gemini:

```bash
export OPENAI_API_KEY="sk-..."   # or OPENROUTER_API_KEY / ANTHROPIC_API_KEY / GEMINI_API_KEY
spof-bench \
  --pack core --groups base \
  --provider openai --model your-model \
  --max-tool-rounds 12 --workers 8 \
  --checkpoint ckpt_core_base64.jsonl \
  --save-transcripts --out eval_out.json
```

#### Option C — Decision Model Protocol (System-1 Models)

Runs any supported System-1 decision model under the standardized **Mode A Full-Context Closed-Set Policy** (`$0.12–$1.58` for 64 games):

```bash
# OpenRouter Decisions API (e.g., perplexity/pplx-decider-v1.2, liquid/d1.3-ultra, cloudflare/clef-2, nace-ai/drex-max-finance)
export OPENROUTER_API_KEY="sk-or-..."
spof-bench-dm \
  --provider openrouter --model perplexity/pplx-decider-v1.2 \
  --pack core --groups base --workers 8 \
  --checkpoint ckpt_pplx12.jsonl --save-transcripts --out eval_pplx12_core_base64.json

# TypeSafe Jev System One API (e.g., jev-latest, jev-1.13.0)
export TYPESAFE_API_KEY="..."
spof-bench-dm \
  --provider jev --model jev-latest \
  --pack core --groups base --workers 8 \
  --checkpoint ckpt_jev.jsonl --save-transcripts --out eval_jev_core_base64.json
```

### 3. Verify Deterministic Offline Replay Parity

Before submitting any LLM, Inspect AI, or Decision Model result to the leaderboard, confirm exact `0.0000` valuation parity against the frozen pack and export a compact CI-replayable submission (~300 KB). Do **not** commit multi-megabyte raw transcripts or `.ckpt.jsonl` files into git:

```bash
spof-bench-verify \
  --pack core \
  --eval eval_out.json \
  --tol 1e-4 \
  --export-submission results/submissions/your-model.submission.json
```

---

## Frozen v0.7.x Benchmark Packs

| Split | File Path | Games | SHA-256 |
| :--- | :--- | :--- | :--- |
| **Core v0.7.0** | `artifacts/forkbench_core_v0.7.json` | 200 total (**64 Base primary**) | `bbfaae6ae5823061fce68b4a6fc10dc7e08c71a305e92c1c919ece2cba7f1b07` |
| **Core Stress v0.7.2** | `artifacts/forkbench_core_stress_v0.7.2.json` | 168 counterfactual stress & KPI items | `9d67d3c646548a5862c68d4958ae2d6962eee2fdaf90fb1efc6e78968abc7187` |
| **Mini v0.7.0** | `artifacts/forkbench_mini_v0.7.json` | 42 total (**12 Base smoke**) | `b9cf9a011101c9d0a79c98b1d5e4423daadf5f4e89a42f465b12789d2109312f` |
| **Clean 4×T0 Control** | `artifacts/forkbench_core_clean4t0_32_v0.7.json` | 32 | `20c0e1844ea3557e9a0e95abba055951204af60351c39cd4cd04d6fb18777c18` |

### v0.7 Scope, Known Limitations & v0.8 Roadmap

- **Primary split & stress companion:** The 18-model leaderboard covers the frozen 64-game `Core Base-64` split under IT availability framing (`Skin A`). For optional counterfactual stress, saboteur, and KPI evaluation without the arm confounds present in the legacy `Core-200` non-base arms, use the hardened `Core Stress v0.7.2` companion pack (`--pack core_stress`).
- **Fixed-seed Monte Carlo runoff (single RNG stream in v0.7.x):** In `v0.7.x`, `evaluate_runoff()` draws exogenous upstream transitions and portfolio-dependent contract churn from one shared per-item RNG stream. When two models end with different portfolio sizes, later runoff periods draw from offset RNG positions (increasing paired Monte Carlo variance while remaining unbiased). To preserve exact `0.0000` replay parity across all 18 frozen `v0.7.x` submissions, the single-stream implementation is intentionally kept frozen; decoupled exogenous/portfolio RNG streams (strict multi-period Common Random Numbers) are scheduled for `v0.8`.
- **Planned for v0.8:** Multi-domain physical supply-chain packs (`Skin B`), correlated upstream and backup-path failure topologies beyond the uniform 10-upstream v0.7 graph, decoupled multi-period CRN runoff valuation, and rebuilt D3 pack generation—introduced under a new versioned pack series so all `v0.7.x` results remain permanently reproducible.

---

## Repository Structure

```text
SPOF-Bench/
├── .github/                      # CI workflow, Leaderboard PR template, Held-Out issue template
├── artifacts/                    # Frozen v0.7.0 public packs and automated pack-integrity audit
├── docs/                         # Evaluation protocol & submission guide
├── results/                      # Verified v0.7.0 18-model leaderboard JSON + CI-replayable submissions/
├── scripts/                      # Pack generator, thin CLI compatibility wrappers (eval_model/run_decision_model/verify_replay), submission ingestion, site builder
├── site/                         # Bilingual website (Cloudflare: spof-bench.uairi.org)
├── src/spof_bench/               # Canonical package: simulator, runoff valuation, renderer, harness, Inspect AI, verifier & DM adapters
├── src/forkbench/                # Deprecated v0.7.x compatibility shim re-exporting spof_bench
├── tests/                        # Automated unit, security, replay-parity, and Inspect/DM protocol tests
├── README.md                     # English README (default)
├── README.zh-CN.md               # Simplified Chinese README (简体中文)
├── README.ja.md                  # Japanese README (日本語)
├── README.fr.md                  # French README (Français)
├── CITATION.cff                  # Machine-readable citation metadata
├── CONTRIBUTING.md               # Contribution & leaderboard submission instructions
├── LICENSE                       # MIT License
└── pyproject.toml                # Python package configuration
```

---

## Submitting to the Leaderboard

See [docs/submission_guide.md](docs/submission_guide.md) and [CONTRIBUTING.md](CONTRIBUTING.md):

1. **Public Track (CI Replay-Verified PR):** Run `core` (`--groups base`, 64 games) using `spof-bench`, `spof-bench-dm`, or Inspect AI, run `spof-bench-verify --pack core --eval eval_out.json --export-submission results/submissions/<model>.submission.json` to confirm `0.0000` parity, and open a Pull Request committing that compact submission file (CI replays it automatically).
2. **Held-Out Private Split:** Open an issue using the [Held-Out Evaluation Request](https://github.com/UAIRI/SPOF-Bench/issues/new?template=held_out_eval_request.md) template for contamination-free server-side verification on undisclosed vendor vocabularies and seeds (`50,000–59,999`).

---

## Citation

```bibtex
@misc{spofbench2026uairi,
  title        = {SPOF-Bench: Eight-Round Simulated-Operations AI Benchmark for Detecting and Managing Hidden Single Points of Failure},
  author       = {Universal Artificial Intelligence Research Institute (UAIRI)},
  organization = {UAIRI},
  year         = {2026},
  note         = {v0.7.0 frozen packs, Inspect AI adapter, Decision Model protocol, and deterministic replay suite},
  url          = {https://spof-bench.uairi.org/}
}
```
