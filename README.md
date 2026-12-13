# SPOF-Bench (v0.7.0)

[![Website](https://img.shields.io/badge/Website-spof--bench.uairi.org-2563eb)](https://spof-bench.uairi.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-34d399.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue.svg)](pyproject.toml)
[![Inspect AI](https://img.shields.io/badge/Inspect%20AI-Compatible-a78bfa.svg)](src/forkbench/inspect_adapter.py)

**SPOF-Bench** is a multi-round simulated operations benchmark for evaluating how LLM agents identify and manage hidden single points of failure (SPOFs).

Two third-party vendors presented as mutual backups may secretly depend on the same upstream provider, causing a single upstream outage to bring down both paths simultaneously. Unlike post-incident troubleshooting benchmarks, SPOF-Bench requires agents to verify vendor dependencies under a fixed inspection budget before signing, re-evaluate risk as upstream health shifts and relays silently migrate during contract execution, and weigh the trade-offs between adding backup, exiting early, and holding active contracts.

- **Interactive Leaderboard, 60s Playable Round & Case Replays:** [spof-bench.uairi.org](https://spof-bench.uairi.org/)
- **Evaluation Protocol & Metrics:** [docs/protocol.md](docs/protocol.md)
- **Leaderboard Submission Guide:** [docs/submission_guide.md](docs/submission_guide.md)

---

## Core v0.7.0 Base-64 Results

Primary track: **64 paired frozen games** (`32` 1-Hop D2 + `32` 2-Hop D3, `8` operating rounds each, `1,500`-path paired Monte Carlo runoff valuation). Every evaluated model passes deterministic offline replay verification (`max |ΔV_live − ΔV_replay| == 0.0000`).

### Evaluated Models

| Rank | Model | Net Gain `Base ΔV` ($k ± SE) | Backup Selectivity *(Co-Primary)* | Loss-Cut Rate *(Process)* | 1-Hop (32) | 2-Hop (32) | Cold (4) | Primary-Doc % | Exit / Backup |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | **Qwen4-Max** | **+$386.3 ± 67.0** | +48.2pp | **42.0%** | **+$428.9** | **+$343.8** | -$53.7 | **93.0%** | 76 / 189 |
| **2** | **`DeepSeek-V4.1-Flash-1017 (isoquant)`** | **+$353.2 ± 65.6** | **+50.1pp** | 7.4% | +$385.4 | +$321.1 | -$119.5 | 83.2% | 8 / 42 |
| **3** | **GLM-5.4 (high)** | **+$275.5 ± 71.7** | +34.8pp | 6.0% | +$352.6 | +$198.3 | **+$12.4** | 66.3% | 10 / 38 |
| **4** | **Qwen4-35B-A3B** | **+$216.9 ± 63.7** | +32.9pp | 3.4% | +$300.8 | +$133.0 | -$197.3 | 77.9% | 0 / 25 |
| **5** | **Qwen-Max (non-R)** | **-$20.8 ± 55.2** | +41.2pp | 1.9% | +$1.9 | -$43.5 | -$421.1 | 13.0% | 15 / 124 |

### Control & Reference Policies (Non-LLM)

| Policy | Net Gain ($k) | 1-Hop (32) | 2-Hop (32) | Role |
| :--- | :---: | :---: | :---: | :--- |
| *Balanced-Ref* | *+$726.3* | *+$748.7* | *+$704.0* | Full-graph reference policy (not a proven theoretical upper bound) |
| *FullRef* | *+$453.4* | *+$485.0* | *+$421.8* | Full-graph policy under balanced intake |
| *FairRef (Rule Bot)* | *+$265.0* | *+$301.7* | *+$228.3* | Deterministic heuristic under the same probe budget (`+43.0pp` selectivity) |
| *Do-Nothing (Pass All)* | *-$251.5* | *-$228.4* | *-$274.6* | Rejects all offers; loses money as active deals degrade |
| *OverCautious (Always Backup)* | *-$291.5* | *-$273.1* | *-$310.0* | Buys paid backup on every offer; hedging fees erode net value |

### Key Empirical Findings

1. **Risk recognition and risk management dissociate.** `DeepSeek-V4.1-Flash-1017 (isoquant)` ranks #1 in Backup Selectivity (`+50.1pp`) with only `7.4%` active loss-cutting, trailing `Qwen4-Max` (`+$386.3k`, `42.0%` loss-cutting) by `$33.1k`. Meanwhile `Qwen-Max` outscores `GLM-5.4` on Selectivity (`+41.2pp` vs `+34.8pp`) yet finishes last (`-$20.8k`) by over-buying backups on healthy contracts.
2. **Same diagnosis, different decisions.** In Round 11 of Game #38 (`CORE_V07_038_D3_BASE`), both `Qwen4-Max` and `GLM-5.4` map the shared healthy upstream (`Fjord-Ledger-Store`) and sign plain (`+$114.1k` each). When `Fjord` degrades in Round 15, `Qwen4-Max` exits 4 exposed contracts (`+$781.5k` final) while `GLM-5.4` exits zero (`+$199.1k` final).
3. **Model rankings flip under Cold Takeover.** Across the 4 no-handoff Cold Takeover episodes, `GLM-5.4` takes #1 (`+$12.4k`) by immediately switching to `strict` intake posture on Round 1, while `Qwen4-Max` drops to `-$53.7k`.

---

## Quickstart

### 1. Install

```bash
git clone https://github.com/UAIRI/SPOF-Bench.git
cd SPOF-Bench
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[inspect,dev]"

# Verify installation and frozen pack integrity
pytest -q
```

> **Package Namespace Note:** The internal Python package retains the `forkbench` namespace so frozen v0.7.0 pack SHA-256 hashes and saved replay trajectories remain 100% deterministically reproducible.

### 2. Run Evaluation

#### Option A — UK AISI Inspect AI (Recommended)

```bash
# Fast 12-game smoke test
inspect eval src/forkbench/inspect_adapter.py@spofbench_mini_v07 \
  --model openai/your-model

# Full 64-game primary leaderboard run
inspect eval src/forkbench/inspect_adapter.py@spofbench_core_v07 \
  --model openai/your-model
```

#### Option B — Native CLI with Resumable Per-Game Checkpoints

Supports OpenAI-compatible APIs (OpenAI, OpenRouter, DeepSeek, Bailian, etc.), Anthropic, and Google Gemini:

```bash
# 12-game smoke test
PYTHONPATH=src python -m forkbench.cli \
  --pack artifacts/forkbench_mini_v0.7.json --groups base \
  --provider openai --model your-model \
  --checkpoint artifacts/ckpt_smoke.jsonl \
  --save-transcripts --out artifacts/smoke_out.json

# Full 64-game primary leaderboard run
PYTHONPATH=src python -m forkbench.cli \
  --pack artifacts/forkbench_core_v0.7.json --groups base \
  --provider openai --model your-model \
  --max-tool-rounds 12 --workers 8 \
  --checkpoint artifacts/ckpt_core_base64.jsonl \
  --save-transcripts --out artifacts/eval_out.json
```

### 3. Verify Deterministic Offline Replay Parity

Before submitting a result to the leaderboard, confirm exact `0.0000` valuation parity against the frozen pack:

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
├── .github/                  # CI workflow, Leaderboard PR template, Held-Out issue template
├── artifacts/                # Frozen v0.7.0 public packs and automated pack-integrity audit
├── docs/                     # Evaluation protocol & submission guide
├── results/                  # Verified v0.7.0 summary leaderboard metrics JSON
├── scripts/                  # Pack generator, CLI runner, offline replay verifier, site data builder
├── site/                     # Static bilingual website (Cloudflare Pages: spof-bench.uairi.org)
├── src/forkbench/            # Core simulator, runoff valuation, renderer, harness, Inspect AI adapter
├── tests/                    # Automated unit & protocol verification suite
├── CITATION.cff              # Machine-readable citation metadata
├── CONTRIBUTING.md           # Contribution & leaderboard submission instructions
├── LICENSE                   # MIT License
└── pyproject.toml            # Python package configuration
```

---

## Submitting to the Leaderboard

See [docs/submission_guide.md](docs/submission_guide.md) and [CONTRIBUTING.md](CONTRIBUTING.md):

1. **Public Track (Replay-Verified PR):** Run `forkbench_core_v0.7.json` (`--groups base`, 64 games), confirm `verify_replay.py` reports `max |ΔV_live - ΔV_replay| == 0.0000`, and open a Pull Request using our PR template.
2. **Held-Out Private Split:** Open an issue using the [Held-Out Evaluation Request](https://github.com/UAIRI/SPOF-Bench/issues/new?template=held_out_eval_request.md) template for contamination-free server-side verification on undisclosed vendor vocabularies and seeds.

---

## Citation

If you use SPOF-Bench in your research or evaluations, please cite:

```bibtex
@misc{spofbench2026,
  title  = {SPOF-Bench: Evaluating Agentic Due Diligence Under Hidden Single Points of Failure},
  author = {SPOF-Bench Contributors},
  year   = {2026},
  note   = {v0.7.0 frozen packs, Inspect AI adapter, and deterministic replay suite},
  url    = {https://spof-bench.uairi.org/}
}
```
