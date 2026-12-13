# SPOF-Bench (v0.7.0)

**English** | [简体中文](README.zh-CN.md) | [日本語](README.ja.md) | [Français](README.fr.md)

[![Website](https://img.shields.io/badge/Website-spof--bench.uairi.org-2563eb)](https://spof-bench.uairi.org/)
[![Organization](https://img.shields.io/badge/By-UAIRI-0ea5e9)](https://uairi.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-34d399.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue.svg)](pyproject.toml)
[![Inspect AI](https://img.shields.io/badge/Inspect%20AI-Compatible-a78bfa.svg)](src/forkbench/inspect_adapter.py)
[![Decision Models](https://img.shields.io/badge/Protocol-LLMs%20%2B%20Decision%20Models-14b8a6.svg)](src/forkbench/decision_model.py)

**SPOF-Bench** is an eight-round **simulated-operations AI benchmark** maintained by [UAIRI](https://uairi.org/) for evaluating how **tool-calling LLM agents** and **System-1 decision models** detect and manage hidden single points of failure (SPOFs).

Two third-party vendors presented as mutual backups may depend on the same upstream provider, causing one outage to take down both paths at once. Unlike post-incident debugging benchmarks, SPOF-Bench requires models to verify vendor dependencies under a fixed inspection budget before signing, re-assess active contracts as upstream health degrades or relays silently migrate, and trade off adding backup, exiting early, and holding active exposure.

- **Interactive Leaderboard, 3D Topology Lab, 60s Playable Round & Case Replays:** [spof-bench.uairi.org](https://spof-bench.uairi.org/)
- **Evaluation Protocol & Metrics:** [docs/protocol.md](docs/protocol.md)
- **Leaderboard Submission Guide:** [docs/submission_guide.md](docs/submission_guide.md)

---

## Core v0.7.0 Base-64 Leaderboard (9 Verified Models)

Primary split: **64 paired frozen games** (`32` 1-Hop D2 + `32` 2-Hop D3, including `4` no-handoff Cold Takeover games; `8` operating rounds each; `30` degree-symmetric synthetic vendors over `10` hidden Markov cores; fixed-liquidation `1,500`-path paired Monte Carlo runoff valuation). Every evaluated entry passes deterministic offline replay verification (`max |ΔV_live − ΔV_replay| == 0.0000`). Across all `23` scoring-parameter perturbations (including extreme cash-only valuation), the 9-model ranking maintains exact Spearman $\rho = 1.0000$.

### Evaluated Models (5 Tool-Calling LLMs + 4 System-1 Decision Models)

| Rank | Model | Paradigm | Net Gain `Base ΔV` ($k ± SE) | Backup Selectivity *(Co-Primary)* | Loss-Cut Rate *(Process)* | 1-Hop (32) | 2-Hop (32) | Cold (4) | Primary-Doc / Protocol | Exit / Backup |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | **Qwen4-Max** | Tool LLM | **+$386.3 ± 67.0** | +48.2pp | **42.0%** | **+$428.8** | **+$343.8** | -$53.7 | **93.0%** | 76 / 189 |
| **2** | **`DeepSeek-V4.1-Flash-1017 (isoquant)`** | Tool LLM | **+$353.3 ± 65.6** | **+50.1pp** | 7.4% | +$385.4 | +$321.1 | -$119.5 | 83.2% | 8 / 42 |
| **3** | **GLM-5.4 (high)** | Tool LLM | **+$275.5 ± 71.7** | +34.8pp | 6.0% | +$352.6 | +$198.4 | **+$12.5** | 66.3% | 10 / 38 |
| **4** | **Qwen4-35B-A3B** | Tool LLM | **+$216.9 ± 63.7** | +32.9pp | 3.4% | +$300.8 | +$133.0 | -$197.3 | 77.9% | 0 / 25 |
| **5** | **Clef Flash** *(9B, Apache-2.0)* | **Decision Model** | **+$95.3 ± 47.8** | +33.2pp | 25.0% | +$173.7 | +$16.9 | -$208.5 | Full-Ctx (~$0.20) | 31 / 444 |
| **6** | **Qwen-Max (non-R)** | Tool LLM | **-$20.8 ± 55.3** | +41.2pp | 1.9% | +$1.9 | -$43.4 | -$421.1 | 13.0% | 15 / 124 |
| **7** | **Jev-1.14.0** | **Decision Model** | **-$84.4 ± 35.9** | +15.4pp | **82.2%** | -$74.6 | -$94.1 | -$241.9 | Full-Ctx (~$0.23) | 1 / 327 |
| **8** | **Jev-1.13.0** | **Decision Model** | **-$199.8 ± 29.2** | +4.2pp | 65.8% | -$176.3 | -$223.3 | -$245.8 | Full-Ctx (~$0.21) | 0 / 260 |
| **9** | **Microsoft-Decision-1.1** | **Decision Model** | **-$218.6 ± 32.8** | +4.4pp | 69.7% | -$104.9 | -$332.4 | -$349.3 | Full-Ctx (~$0.22) | 5 / 377 |

### Control & Reference Policies (Non-LLM)

| Policy | Net Gain ($k) | 1-Hop (32) | 2-Hop (32) | Role |
| :--- | :---: | :---: | :---: | :--- |
| *Balanced-Ref* | *+$726.3* | *+$748.7* | *+$704.0* | Full-graph reference policy (not a proven theoretical upper bound) |
| *FullRef* | *+$453.4* | *+$485.0* | *+$421.8* | Full-graph policy under balanced intake |
| *FairRef (Rule Bot)* | *+$265.0* | *+$301.7* | *+$228.3* | Deterministic heuristic under the same probe budget (`+43.0pp` selectivity) |
| *SmallLLM SingleDoc* | *+$135.4* | *+$169.6* | *+$101.2* | Tool-free single-document control (`0.0pp` selectivity; anti-shortcut gate) |
| *Surface-Scorecard* | *+$117.5* | *+$122.6* | *+$112.4* | Surface-feature heuristic without dependency inspection |
| *Do-Nothing (Pass All)* | *-$251.5* | *-$228.4* | *-$274.6* | Rejects all offers; loses money as active deals degrade |
| *OverCautious (Always Backup)* | *-$291.5* | *-$273.1* | *-$310.0* | Buys paid backup on every offer; hedging fees erode net value |

---

## Decision Model Evaluation Protocol (System-1)

Non-autoregressive **System-1 decision models** (`Clef Flash`, `Jev-1.14.0`, `Jev-1.13.0`, `Microsoft-Decision-1.1`) score typed closed-set schemas in a single forward pass (~100–800 ms latency, `$0.20–$0.23` per 64-game run) without chain-of-thought generation.

SPOF-Bench ships a vendor-neutral adapter ([src/forkbench/decision_model.py](src/forkbench/decision_model.py)) and CLI runner ([scripts/run_decision_model.py](scripts/run_decision_model.py)) supporting both **OpenRouter Decisions API** (`/api/alpha/decisions`) and **TypeSafe Jev** (`/v1/systemone`) under two protocols:

- **Official Scoreboard Protocol (`Mode A · Full-Context Direct Action Head`, default):** Each round, the model sees the full period state plus all vendor disclosures and relay specs and directly answers closed-set choices (`next_posture`, per-candidate `reject / accept / accept_with_redundancy`, per-active-contract `keep / mitigate / early_exit`) with zero external solvers or heuristics.
- **Diagnostic Calibration Probe (`Mode B · Belief Optimizer`, `--mode belief_optimizer`):** Queries binary risk probabilities (`p_fake`, `p_deg`) interactively or in full-context to separate zero-CoT multi-hop graph perception (AUROC) from rare-event economic calibration (ECE).

### Key Empirical Findings

1. **Risk recognition and portfolio execution dissociate.** `DeepSeek-V4.1-Flash-1017 (isoquant)` leads Backup Selectivity (`+50.1pp`) with only `7.4%` active loss-cutting, while `Qwen4-Max` takes #1 net gain (`+$386.3k`) via `42.0%` active loss-cutting (`76` early exits, `189` backups). In Game #38 (`CORE_V07_038_D3_BASE`), both `Qwen4-Max` and `GLM-5.4` trace the shared root (`Fjord-Ledger-Store`) in Round 11, yet after Round 15 failure `Qwen4-Max` clears exposed contracts (`+$781.5k`) while `GLM-5.4` executes zero interventions (`+$199.1k`).
2. **Rankings flip under Cold Takeover.** Across the 4 no-handoff Cold Takeover games, `GLM-5.4` is the sole positive model out of nine (`+$12.5k`) by switching immediately to `strict` intake in Round 1 (`+$121.8k` on Game #51 vs `Qwen4-Max -$517.3k`).
3. **Open-weight 9B `Clef Flash` beats commercial decision models and non-reasoning `Qwen-Max`.** At `~$0.20` per 64-game run, `Clef Flash` (`+$95.3k`) outperforms `Qwen-Max (non-R)` by `+$116.1k` ($p_{\mathrm{Holm}} = 0.0071$, `44/64` wins), `Jev-1.14.0` by `+$179.7k`, and `Microsoft-Decision-1.1` by `+$313.9k` by utilizing the full action space (`balanced` posture, paid redundancy, early exits) instead of locking into `strict` refusal (`97%–98%`).
4. **High generational sensitivity and the AUROC-to-ECE gap.** SPOF-Bench separates a single minor upgrade (`Jev-1.13.0 → 1.14.0`) at `+$115.5 ± 20.2k` ($t = 5.71, p = 3.2 \times 10^{-7}$, `49/64` wins). Mode B probing shows `Jev-1.14.0` achieves `0.9996` (1-Hop) / `0.9964` (2-Hop) probed AUROC (`0.9137` Full-Ctx 2-Hop; `0.5038` unprobed, confirming zero shortcut leakage), yet low-base-rate negative-class inflation (`ECE = 0.1572` on `1.66%` active failure prevalence) triggers `708` false-positive hedges and negative net return.

---

## Quickstart

### 1. Install

```bash
git clone https://github.com/UAIRI/SPOF-Bench.git
cd SPOF-Bench
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[inspect,dev]"

# Verify installation, frozen pack integrity, and decision-model protocol (43 tests)
pytest -q
```

> **Package Namespace Note:** The internal Python package retains the `forkbench` namespace so frozen v0.7.0 pack SHA-256 hashes and saved replay trajectories remain 100% deterministically reproducible.

### 2. Run Evaluation

#### Option A — UK AISI Inspect AI (Tool-Calling LLMs, Recommended)

```bash
# Fast 12-game smoke test
inspect eval src/forkbench/inspect_adapter.py@spofbench_mini_v07 \
  --model openai/your-model

# Full 64-game primary leaderboard run
inspect eval src/forkbench/inspect_adapter.py@spofbench_core_v07 \
  --model openai/your-model
```

#### Option B — Native CLI (Tool-Calling LLMs with Resumable Checkpoints)

Supports OpenAI-compatible APIs (OpenAI, OpenRouter, DeepSeek, DashScope, etc.), Anthropic, and Google Gemini:

```bash
PYTHONPATH=src python -m forkbench.cli \
  --pack artifacts/forkbench_core_v0.7.json --groups base \
  --provider openai --model your-model \
  --max-tool-rounds 12 --workers 8 \
  --checkpoint artifacts/ckpt_core_base64.jsonl \
  --save-transcripts --out artifacts/eval_out.json
```

#### Option C — Decision Model Protocol (System-1 Models)

Runs any supported System-1 decision model under the standardized **Mode A Full-Context Closed-Set Policy** (`~$0.20` for 64 games):

```bash
# Offline zero-cost smoke test with deterministic mock client
PYTHONPATH=src python scripts/run_decision_model.py \
  --provider mock --max-items 2 --out /tmp/dm_smoke.json

# OpenRouter Decisions API (e.g., cloudflare/clef-flash, microsoft/microsoft-decision-1.1)
export OPENROUTER_API_KEY="sk-or-..."
PYTHONPATH=src python scripts/run_decision_model.py \
  --provider openrouter --model cloudflare/clef-flash \
  --pack artifacts/forkbench_core_v0.7.json --groups base \
  --workers 8 --checkpoint artifacts/ckpt_clef.jsonl \
  --save-transcripts --out artifacts/eval_clef_core_base64.json

# TypeSafe Jev System One API (e.g., jev-latest, jev-1.13.0)
export TYPESAFE_API_KEY="..."
PYTHONPATH=src python scripts/run_decision_model.py \
  --provider jev --model jev-latest \
  --pack artifacts/forkbench_core_v0.7.json --groups base \
  --workers 8 --checkpoint artifacts/ckpt_jev.jsonl \
  --save-transcripts --out artifacts/eval_jev_core_base64.json
```

### 3. Verify Deterministic Offline Replay Parity

Before submitting any LLM or Decision Model result to the leaderboard, confirm exact `0.0000` valuation parity against the frozen pack:

```bash
PYTHONPATH=src python scripts/verify_replay.py \
  --pack artifacts/forkbench_core_v0.7.json \
  --eval artifacts/eval_out.json \
  --tol 1e-4
```

---

## Frozen v0.7.0 Benchmark Packs

| Split | File Path | Games | SHA-256 |
| :--- | :--- | :--- | :--- |
| **Core v0.7.0** | `artifacts/forkbench_core_v0.7.json` | 200 total (**64 Base primary**) | `bbfaae6ae5823061fce68b4a6fc10dc7e08c71a305e92c1c919ece2cba7f1b07` |
| **Mini v0.7.0** | `artifacts/forkbench_mini_v0.7.json` | 42 total (**12 Base smoke**) | `b9cf9a011101c9d0a79c98b1d5e4423daadf5f4e89a42f465b12789d2109312f` |
| **Clean 4×T0 Control** | `artifacts/forkbench_core_clean4t0_32_v0.7.json` | 32 | `20c0e1844ea3557e9a0e95abba055951204af60351c39cd4cd04d6fb18777c18` |

---

## Repository Structure

```text
SPOF-Bench/
├── .github/                      # CI workflow, Leaderboard PR template, Held-Out issue template
├── artifacts/                    # Frozen v0.7.0 public packs and automated pack-integrity audit
├── docs/                         # Evaluation protocol & submission guide
├── results/                      # Verified v0.7.0 9-model leaderboard summary JSON
├── scripts/                      # Pack generator, LLM & Decision Model runners, replay verifier, site builder
├── site/                         # Bilingual website (Cloudflare: spof-bench.uairi.org)
├── src/forkbench/                # Simulator, runoff valuation, renderer, harness, Inspect AI & Decision Model adapters
├── tests/                        # 43 automated unit, replay-parity, and decision-model protocol tests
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

1. **Public Track (Replay-Verified PR):** Run `forkbench_core_v0.7.json` (`--groups base`, 64 games) using either Tool-Calling LLM or Decision Model protocol, confirm `verify_replay.py` reports `max |ΔV_live - ΔV_replay| == 0.0000`, and open a Pull Request using our PR template.
2. **Held-Out Private Split:** Open an issue using the [Held-Out Evaluation Request](https://github.com/UAIRI/SPOF-Bench/issues/new?template=held_out_eval_request.md) template for contamination-free server-side verification on undisclosed vendor vocabularies and seeds (`50,000–59,999`).

---

## Citation

```bibtex
@misc{spofbench2026,
  title  = {SPOF-Bench: Counterfactual State-Forking Evaluation of Multi-Hop Fourth-Party Risk Across LLM Agents and Decision Models},
  author = {UAIRI SPOF-Bench Contributors},
  year   = {2026},
  note   = {v0.7.0 frozen packs, Inspect AI adapter, unified System-1 Decision Model protocol, and deterministic replay suite},
  url    = {https://spof-bench.uairi.org/}
}
```
