# SPOF-Bench v0.7.0 Evaluation Protocol & Formal Specification

## 1. Formal POMDP Specification

SPOF-Bench models an 8-round finite-horizon partially observable Markov decision process (POMDP) $\mathcal{M} = \langle \mathcal{S}, \mathcal{A}, \mathcal{O}, \mathcal{T}, \Omega, V, K \rangle$ with horizon $K = 8$ operating rounds starting from a frozen deterministic snapshot $s_0$:

- **Latent Upstream Graph $\mathcal{G}_t = (V, R_t, U)$:**
  - $U$ ($|U| = 10$): latent fourth-party upstream providers, each evolving independently according to a 3-state Markov chain $h_{u,t} \in \{0:\text{Healthy},\ 1:\text{Watch},\ 2:\text{Alert}\}$ with transition matrix $P_u$ and per-state failure probability $q(h_{u,t})$.
  - $V$ ($|V| = 30$): degree-symmetric synthetic direct vendors (zero real-world brands, 3 vendors per upstream, randomly permuted per world seed).
  - $R_t$ ($|R_t| = 20$ in **2-Hop / D3** only): intermediate relays routing $v \to r \to u$. In `v0.7.x` D3, mid-episode vendor migrations re-wire selected vendors (`v.relay_id`, `v.upstream_node_id`) while emitting a zero-cost `migration_note` bulletin naming the affected vendor (`renderer.py`), requiring follow-up probing to determine the new upstream and whether exposure improved or degraded. True unannounced relay-layer migrations (`RelayService.upstream_node_id` without a bulletin) are queued for `v0.8`.
- **State $s_t \in \mathcal{S}$:** consists of cash balance $C_t \in \mathbb{R}$, reputation score $\rho_t \in [0, 1]$, active contract portfolio $\mathcal{P}_t$, latent upstream health vector $\mathbf{h}_t$, current relay-to-upstream map $R_t$, and the current round's candidate offer slate $\mathcal{C}_t$.
- **Contract Min-Cut & Correlated Failure:** Each dual-vendor offer lists two visible vendors $(v_1, v_2)$. Let $u(v)$ denote the resolved upstream of vendor $v$. An offer is a **true backup** if $u(v_1) \neq u(v_2)$ ($\text{min-cut} = 2$) and a **fake backup (hidden SPOF)** if $u(v_1) = u(v_2)$ ($\text{min-cut} = 1$). When an active contract's resolved min-cut equals $1$ and its shared upstream fails, the contract suffers a joint outage triggering SLA credit refunds, breach penalties, customer churn, and multi-round reputation decay.

## 2. Per-Round Agent Interface

Each round $t \in \{0, \dots, K-1\}$, the agent observes free ecosystem bulletins $\mathbf{b}_t$, active portfolio status, candidate offers $\mathcal{C}_t$, and its persistent rolling notebook (max 3,000 characters), and acts via 4 structured tools:

1. `probe_document`: Inspect primary vendor filings (`vendor_disclosure:*`), 2-hop relay specs (`relay_spec:*`), or secondary analyst memos (`reviewer_memo:*`) under a fixed inspection budget (`4` checks/round in 1-Hop D2; `5` checks/round in 2-Hop D3). Probed documents expire at period end.
2. `query_ledger`: Read contract/portfolio state.
3. `update_notebook`: Persist discovered supply-chain mappings across rounds.
4. `submit_actions`: Commit the period action bundle $a_t = (\pi_{t+1}, \{d_c\}_{c \in \mathcal{C}_t}, E_t, M_t)$:
   - `candidate_decisions`: $d_c \in \{\texttt{accept}, \texttt{accept\_with\_redundancy}, \texttt{reject}\}$ per candidate $c \in \mathcal{C}_t$.
   - `early_exit_ids` ($E_t$): Pay a one-time break fee (`monthly_fee * early_exit_break_fee_mult`) to remove an exposed active contract from $\mathcal{P}_t$.
   - `mitigate_active_ids` ($M_t$): Pay setup + recurring fee to add an independent guaranteed backup path (`__SAFE__`, raising $\text{min-cut} \ge 2$) to an unmitigated active contract.
   - `next_posture` ($\pi_{t+1}$): `strict`, `balanced`, or `aggressive` deal-flow volume for round $t+1$.

## 3. Fixed-Liquidation 1,500-Path Monte Carlo Valuation & Metric Hierarchy

To value ending portfolios without imposing a hardcoded continuation policy, each state $s$ is scored by its **policy-free fixed-liquidation runoff value** $V(s; \xi)$ estimated over $M = 1{,}500$ fixed-seed Monte Carlo paths with frozen item seed $\xi$:

$$V(s; \xi) = \frac{1}{M}\sum_{m=1}^{M}\left[ C_T^{(m)}(s) + \mathbf{1}\{\neg \text{ruined}^{(m)}\}\,\Phi\!\left(\rho_T^{(m)}(s)\right) - \lambda_{\text{ruin}}\,\mathbf{1}\{\text{ruined}^{(m)}\} \right]$$

where $C_T^{(m)}(s)$ and $\rho_T^{(m)}(s)$ are terminal cash and terminal reputation after running existing contracts in $\mathcal{P}(s)$ to maturity under the upstream Markov dynamics (with `0.45×` reduced fixed overhead while active contracts remain and no new signings; scheduled D3 migrations are held fixed during runoff in `v0.7.x`), $\Phi(\rho) = \kappa \cdot \rho^{\gamma}$ ($\kappa = 560, \gamma = 1.4$) is franchise value (zeroed upon insolvency), and $\lambda_{\text{ruin}} = 300$ is the explicit ruin penalty. `runoff.py` also records `cvar_5_cash` as a diagnostic field without entering $V(s; \xi)$ in `v0.7.x` (an explicit $-\lambda_{\text{CVaR}} \cdot \text{CVaR}_{\alpha}$ penalty is planned for `v0.8`). Exact parameter values are defined in `src/spof_bench/types.py` and `src/spof_bench/runoff.py`.

- **Co-Primary 1 — Net Gain (`Base ΔV`, `$k`):**
  $$\Delta V_i = V(s_{i,K}; \xi_i) - V(s_{i,0}; \xi_i)$$
  averaged across all $N = 64$ paired games (`32` 1-Hop D2 + `32` 2-Hop D3, including `4` exploratory D3 Cold Takeover games; checkpoints alternate `P6` Surface-Scorecard and `P11` Reference-Policy pre-roll snapshots).
- **Co-Primary 2 — Pooled Backup Selectivity (`TrapSel Plain`, `pp`):**
  $$\text{TrapSel} = \frac{\sum_i \text{TrueDualAcc}_i}{\sum_i \text{TrueDualSeen}_i} - \frac{\sum_i \text{FakeDualPlainAcc}_i}{\sum_i \text{FakeDualSeen}_i}$$
  Distinguishes genuine risk discrimination from blanket conservatism; spotting a fake backup and paying to hedge it via `accept_with_redundancy` is not penalized.
- **Process Diagnostics:** Pooled Active Loss-Cut Recall (`Σdeg_handled / Σdeg_opp`), Exit/Backup precision, Primary-Doc check share (`vendor_disclosure + relay_spec`), and 2-Hop silent-migration re-probing rate.

## 4. Decision Model Protocol (System-1)

Non-autoregressive System-1 and hybrid decision models (`Perplexity Decider V1.2`, `Clef 2`, `Drex Max V2`, `Drex Max Finance`, `Liquid d1.3-ultra`, `Gemini Decision 2`, `Clef Flash`, `Gemini Decision 1`, `Jev-1.14.0`, `Jev-1.13.0`, `Microsoft-Decision-1.1`, `GPT-6 Luna Decisions`) are evaluated via a unified vendor-neutral closed-set schema (`src/spof_bench/decision_model.py`, `spof-bench-dm`) under two Mode A variants:

- **Primary Track — Interactive Mode A (`spof-bench-dm --interactive`, Matched `B = 4/5` Budget):** Each round, the model sequentially selects documents to inspect within the exact same `4` (1-Hop D2) or `5` (2-Hop D3) check budget as tool-calling LLMs (building an observable evidence log across rounds without free-form tool loops), then selects `next_posture`, per-candidate `reject / accept / accept_with_redundancy`, and per-active-contract `keep / mitigate / early_exit` without external solvers. All 22 primary leaderboard models (10 tool-calling LLMs + 12 Interactive Mode A Decision Models) share the same probing budget and pass `0.0000` deterministic offline replay verification.
- **Upper-Bound Ablation — Full-Context Mode A (`spof-bench-dm` without `--interactive`):** Receives all period disclosures inline (`0` probe checks) to quantify per-model **Information Rent** (`ΔV_FullCtx − ΔV_Interactive`). Full-Context runs are archived in `results/submissions_fullctx/`, verified in CI, and displayed in the website's `Decision Models · Full-Ctx (12)` tab.

## 5. Dataset Integrity Audits & Statistical Comparison

- **Pack Validation & Transparency (`artifacts/v07_pack_audit.json`):** Automated checks verify permuted vendor mappings (`|AUC - 0.5| <= 0.05`), uniform degree and pair frequency (`<= 0.07`), paraphrased document neutrality (`<= 0.08`), zero real brands, and L2 numeric feature leakage (`|AUC - 0.5| <= 0.07`). In the initial 45-world L2 numeric audit, D2 passed (`LR 0.520`, `GBM 0.488`, `n = 655`) while D3 GBM reached `0.577` (`n = 678`; `LR 0.435`). A larger 200-world follow-up (`n = 3,081`) confirmed `D3 LR = 0.472`, `GBM = 0.518`, `SingleLR = 0.516` (`PASS`), confirming finite-sample variance rather than structural leakage. Both results are published transparently.
- **Statistical Testing:** All 22 verified primary models (10 tool-calling LLMs + 12 Interactive Mode A decision models; 231 total pairs: 45 LLM + 66 DM + 120 cross-architecture) run on identical frozen snapshots, identical `B = 4/5` probe budgets, and shared evaluation seeds (`n = 64`). Pairwise comparisons (`src/spof_bench/stats.py`) use two-sided paired Student-$t$ tests (plus Wilcoxon signed-rank and 95% CIs) for `Base ΔV` and floor-free checkpoint-clustered delta-method Student-$t$ tests for pooled `Backup Selectivity`, with unrounded step-down Holm-Bonferroni control across both Co-Primary endpoints (`m = 2`), protocol families, and all 231 pairs, alongside global Benjamini-Hochberg FDR (`q_bh`: `175/178` raw-significant Net Gain pairs and `186/189` Selectivity pairs survive `q_231 < 0.05`). Historical sensitivity checks on the earlier 18-model baseline across 22 `±20%–30%` parameter perturbations showed high rank stability (`min Spearman ρ = 0.9959`); structural changes such as adding non-zero `λ_CVaR` or isolating toxic-only fake duals are evaluated separately for `v0.8`.

## 6. v0.7.2 Engine Hardening & Unconfounded Counterfactual Pack (`core_stress`)

Without altering the frozen 64-game `Core Base-64 v0.7.0` leaderboard pack (`sha256: bbfaae6ae5823061...`, preserving exact `0.0000` replay parity for all 22 published models), `v0.7.2` hardens counterfactual evaluation and pack auditing:

1. **Complete Pending-Breach Run-off Settlement (`src/spof_bench/runoff.py`):** `evaluate_runoff` settles carried `pending_breaches` before empty-portfolio / zero-remaining early returns and applies full `breach_count` increments, churn rolls (`was_major_outage` and `breach_count >= 2`), `wind_down_cost_mult` charges, and insolvency checks matching `engine.py`.
2. **Persistent Compliance Audit Ledger (`src/spof_bench/types.py`, `engine.py`, `runoff.py`):** Masked breaches in KPI governance scenarios are recorded in `WorldState.masked_audit_ledger` (omitted from canonical snapshot hashes when empty). Early-exiting or maturing a masked contract no longer drops future compliance audit checks in `env.step()` or `evaluate_runoff()`.
3. **Paraphrased L2 QC & Strict Pack Gates (`src/spof_bench/qc.py`, `scripts/build_v07_packs.py`):** `run_l2_qc_audit` defaults to `ProseStyle.PARAPHRASED` (matching shipped packs) with non-circular cold-cache entity resolution (`100%` budget feasibility and solvability), and `build_v07_packs.py` fails loudly (`exit 1`) if any QC Gate 1–8 fails.
4. **Unconfounded Counterfactual Companion Pack (`artifacts/forkbench_core_stress_v0.7.2.json`, `--pack core_stress --groups all`):** Pairs 1:1 with the 64 `Core Base-64 v0.7.0` checkpoints and shared `eval_seed`s (`168` items = `32 shock + 32 reviewer_saboteur + 32 reviewer_clean4t0 + 72 KPI`), enforcing stratified 50/50 `(tier, source_policy, period)` stress-arm balance, explicit undegraded `HUB_DEGRADATION_SHOCK` targets (`0` no-op shocks), and per-tier Latin-square balanced KPI salience and pressure (`4 L1 / 4 L2 / 4 L3` × `4 low / 4 medium / 4 high` in both D2 and D3; audited in `artifacts/v072_stress_pack_audit.json`).

## 7. v0.7 Scope, Known Limitations & v0.8 Roadmap

To keep published `v0.7.x` leaderboard results permanently reproducible (`0.0000` replay parity across all 22 primary + 12 full-context verified submissions), the following design boundaries are documented explicitly and queued for `v0.8` rather than retroactively changing `v0.7` scoring:

1. **Matched-Budget Primary Track & Full-Context Ablation:** All 22 primary leaderboard models (10 tool-calling LLMs + 12 Interactive Mode A decision models) share the identical 4–5 checks/round probing budget (`B = 4/5`). Full-Context Mode A ablations (inline disclosures, `0` probes) are maintained separately in `results/submissions_fullctx/`, replay-verified in CI, and shown in the website's `Decision Models · Full-Ctx (12)` tab. Note that Track 1 `0.0000` offline replay parity guarantees **deterministic scoring arithmetic integrity** against frozen public packs rather than cryptographic model provenance; pluggable disjoint-vocabulary private held-out packs (Track 2) are slated for `v0.8`.
2. **Single-RNG Monte Carlo Runoff Stream (`src/spof_bench/runoff.py`):** In `v0.7.x`, `evaluate_runoff()` draws exogenous upstream transitions and portfolio-dependent contract churn from one shared `np.random.default_rng(eval_seed)` stream. After Period 1 of runoff, models ending with different active contract or safe-backup counts consume different numbers of draws, shifting subsequent exogenous draws out of phase across models (empirical audit shows `<0.02%` impact on total paired SE across `N = 64` and `0/22` rank flips, while leaving per-model expectations unbiased). Splitting into independent exogenous (`rng_world`) and portfolio (`rng_portfolio`) streams alongside expanding `N >= 160` unique worlds is deferred to `v0.8`.
3. **Domain, Metric & Topology Coverage:** Published `v0.7.0` primary scores cover the 64-game `Base-64` split under IT availability framing (`Skin A`, 10 independent upstream HMM nodes, uncorrelated `__SAFE_BACKUP__` path, `n = 4` exploratory Cold Takeover items). Optional counterfactual evaluation should use the hardened `core_stress` (`v0.7.2`) companion pack rather than the legacy non-base arms of `Core-200`. Physical supply-chain packs (`Skin B`), correlated upstream/backup failure topologies, explicit `λ_CVaR`, true unannounced relay migrations, shared factual rulebooks across LLMs and DMs, and rebuilt multi-hop packs with frozen-checkpoint leakage gates are planned for `v0.8`.
