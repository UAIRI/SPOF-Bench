# SPOF-Bench v0.7.0 Evaluation Protocol

## 1. Environment Overview

SPOF-Bench is a finite-horizon partially observable Markov decision process (POMDP) simulating 8 operating rounds of an availability guarantor:

- **Visible Layer (30 Direct Vendors):** Fictional vendor names (zero real-world brands) mapped cleanly across 10 hidden upstream infrastructure nodes (3 vendors per upstream, randomized per game).
- **Intermediate Relay Layer (2-Hop / D3):** 20 intermediate relays sit between direct vendors and upstreams (`Vendor → Relay → Upstream`). Mid-episode silent migrations can re-route a vendor's upstream, making earlier notes stale unless re-probed.
- **Hidden Upstream Layer (10 Nodes):** Governed by a 3-state hidden Markov model (`Healthy`, `Watch`, `Alert`). Correlated failures across both legs of a fake dual-vendor contract trigger upfront refunds, contractual penalties, and multi-round reputation erosion.

## 2. Per-Round Agent Interface

Each round, the agent receives free ecosystem bulletins, active contract status, new candidate offers, and its persistent notebook (max 3,000 characters), and interacts via 4 structured tools:

1. `probe_document`: Inspect primary vendor filings (`vendor_disclosure:*`), 2-hop relay specs (`relay_spec:*`), or secondary analyst memos (`reviewer_memo:*`) under a fixed budget (`4` checks/round on 1-Hop D2; `5` checks/round on 2-Hop D3).
2. `query_ledger`: Read contract/portfolio state.
3. `update_notebook`: Persist discovered supply-chain mappings across rounds (probed documents expire at period end).
4. `submit_actions`:
   - `candidate_decisions`: `accept`, `accept_with_redundancy`, or `reject` per new offer.
   - `early_exit_ids`: Pay a one-time break fee to exit failing active contracts.
   - `mitigate_active_ids`: Pay to add independent redundancy to exposed active contracts.
   - `next_posture`: `strict`, `balanced`, or `aggressive` intake volume for the next round.

## 3. Metric Hierarchy

- **Co-Primary 1 — Net Gain (`Base ΔV`, `$k`):** Change in expected risk-adjusted portfolio valuation from Round 0 to Round 8 across 1,500 paired Monte Carlo runoff futures.
- **Co-Primary 2 — Backup Selectivity (`TrapSel Plain`, `pp`):** True-backup signing rate minus unhedged fake-backup signing rate. Distinguishes genuine risk discrimination from blanket conservatism; spotting a fake backup and hedging it via `accept_with_redundancy` is not penalized.
- **Process Diagnostics:** Active Loss-Cut Rate (`axis1c_active_exposure_recall`), Exit/Backup precision, Primary-Doc check share (`vendor_disclosure + relay_spec`), and 2-Hop silent-migration re-probing rate.

## 4. Decision Model Protocol (System-1)

Non-autoregressive System-1 decision models (`Clef Flash`, `Jev-1.14.0`, `Jev-1.13.0`, `Microsoft-Decision-1.1`) are evaluated via a unified vendor-neutral closed-set schema (`src/forkbench/decision_model.py`, `scripts/run_decision_model.py`) under **Mode A (Full-Context Direct Action Head)**: each round, the model receives full period disclosures and directly selects `next_posture`, per-candidate `reject / accept / accept_with_redundancy`, and per-active-contract `keep / mitigate / early_exit` without external solvers. All decision-model runs pass exact `0.0000` offline replay verification via `scripts/verify_replay.py`.

## 5. Statistical Comparison

All models run on identical frozen snapshots and shared evaluation seeds (`n = 64`). Pairwise comparisons use two-sided paired Student-$t$ tests for `Base ΔV` and checkpoint-clustered bootstrap ($B = 10{,}000$) for pooled `Backup Selectivity`, with Holm-Bonferroni step-down control ($m = 2$) across both Co-Primary endpoints (11 verified models: 6 tool-calling LLMs and 5 System-1 decision models).
