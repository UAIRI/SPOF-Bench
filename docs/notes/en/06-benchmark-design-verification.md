---
slug: benchmark-design-verification
order: 6
date: 2026-12-17
reading_min: 6
category_en: Methodology
category_zh: 基准方法与复现
title_en: Designing a Contamination-Resistant, Replay-Verified Agent Benchmark
title_zh: 如何造一个无法靠背题刷分、且能 0.0000 确定性重放的 Agent 评测基准？
deck_en: Dual co-primary endpoints, ten automated leakage gates, 22 economic perturbations, and compact CI-replayable submissions verified to exact 0.0000 parity.
deck_zh: 双主指标夹击、十道自动化防泄漏门禁、22 组参数扰动稳健性检验，以及人人可本地复核的 0.0000 确定性重放流水线。
hero_image: benchmark-design-verification.jpg
hero_alt_en: Minimalist isometric optical interferometer on dark obsidian glass where twin cyan beams pass through three precision filter plates and lock into a glowing emerald ring crystal
hero_alt_zh: 概念插图：暗色等轴光学干涉仪，两束同步光依次穿过三道精密滤片门禁，在右侧精准锁相汇聚为翠绿校验环
hero_caption_en: Treating evaluation as an auditable systems pipeline: automated leakage gates upstream and exact 0.0000 replay verification downstream.
hero_caption_zh: 把基准测试当作可审计的系统工程来建：上游跑自动化防泄漏门禁，下游跑 0.0000 确定性离线重放。
featured_models: gemini-4-neon, pplx-decider-v1.2-dm, qwen-max
---

The biggest embarrassment in AI evaluation over the past two years has been benchmark half-life. Static QA benchmarks routinely saturate within months through training-set leakage, surface shortcuts, or leaderboard overfitting. Multi-round agent benchmarks compound the problem: stochastic sampling and noisy environments make third-party replication nearly impossible, and raw trajectories are rarely auditable down to the exact score.

When designing SPOF-Bench v0.7 at UAIRI, we treated the benchmark itself as a software system subject to adversarial audit. This note details the engineering architecture built to solve four chronic pitfalls: **blocking degenerate shortcut policies, auditing statistical and lexical leakage, validating economic-parameter robustness, and enabling exact `0.0000`-deviation offline replay verification by any third party.**

## 1. Dual Co-Primary Endpoints: Why Any Single Metric Gets Gamed

In multi-round risk simulation, optimizing a single scalar metric invites trivial degenerate shortcuts.

If evaluation graded only "whether you fell for fake backups," the optimal exploit would be rejecting every quote outright—or blindly purchasing an independent backup on every contract—instantly driving fake dual-backup bare-acceptance to zero. To seal off both escape hatches, SPOF-Bench enforces a two-sided clamp across its economic engine and scoring protocol:

- **Economic floors penalize degenerate policies:** Rejecting everything (`Pass All`) bleeds `-$251.5k` as inherited portfolio contracts default unhedged; blindly buying an independent backup on every deal (`Always Backup`) gets crushed by cumulative premiums even harder at `-$291.5k`.
- **Co-primary reporting:** The leaderboard reports **Net Value (`Base ΔV`)** alongside **Backup Selectivity (`TrapSel`, true dual-backup acceptance rate minus fake dual-backup bare-acceptance rate)**. Spotting a fake backup and self-funding an independent backup incurs no penalty.

Empirical runs confirm why both endpoints are indispensable. Non-reasoning [Qwen-Max](/models/qwen-max) posts `+41.2pp` `Backup Selectivity`—nominally higher than both `GLM-5.4` and `Clef 2`—yet loses money overall (`-$20.8k`), because in episodes like [Game #025](/replays?case=CORE_V07_025_D2_BASE&round=6) it buys paid backups on healthy holdings without reading primary manifests. Conversely, `Base ΔV` alone masks latent underwriting risk: `Clef 2` ranks fifth overall on net value yet accepts `52.5%` of fake dual-backup quotes naked. Putting both co-primary metrics side by side leaves neither passive conservatism nor reckless gambling anywhere to hide.

## 2. Ten Automated Leakage Gates: Attacking Our Own Generator

Even after replacing real cloud providers with synthetic identities—all 30 vendors, 20 relays, and 10 hidden upstreams in SPOF-Bench draw from fictional vocabularies with per-game randomized mappings—procedural generators can still leak subtle statistical cues.

Do fake dual-backup quotes carry systematically higher payouts? Does vendor ID modulo arithmetic encode cluster membership? Are descriptions of fragile roots slightly longer or more hedged in phrasing?

Before freezing the v0.7.0 pack, we built an automated L2 leakage-audit pipeline that unleashes classifiers to attack our own generated packs, requiring every numerical and textual ROC-AUC to remain within the tolerance band around random chance (`0.50`).

| Audit Dimension | Test Protocol | Measured Result | Gate Status |
| :--- | :--- | :--- | :---: |
| ID modulo shortcut (`mod N`) | Modular-pattern audit on 168 Round-1 dual-backup quotes in Core | `AUC = 0.5003` | Pass |
| Structural deduplication & degree balance | Node-degree and name-collision audit across 40 D2/D3 worlds | `0` degree imbalance, `0` duplicates | Pass |
| 1-hop numerical leakage | Logistic Regression & GBM attacks across 655 quotes | `LR 0.5200` / `GBM 0.4882` | Pass |
| 2-hop numerical re-audit | Initial 45-world GBM hit threshold (`0.5770`); expanded to 200 worlds (3,081 quotes) | `LR 0.4722` / `GBM 0.5179` | Pass (re-audit) |
| Lexical phrasing & vocabulary purity | Scan of `15,044` D2 docs & `21,418` D3 docs, two-sided permutation test | `0` real-brand hits, length ratio `0.9937` | Pass |

Row 4 and neighboring boundary readings warrant full transparency: during the initial 45-world audit, the 2-hop numerical GBM classifier touched `0.5770` (alongside a 1-hop T2/T3 briefing-text AUC of `0.5785` and a 2-hop paraphrased-document AUC of `0.4317`), nudging our small-sample gate. Rather than burying those readings, we published the complete audit record on the [Methodology](/methodology#validation) page and executed an expanded 200-world, 3,081-quote re-audit verifying that the generator's true GBM AUC converges back to `0.5179`. For `v0.8`, we will run full direct-audit gates on the frozen final checkpoint pack, including cross-round and initial-portfolio features.

## 3. Sensitivity Check: Does Tweaking Economic Coefficients Reshuffle the Leaderboard?

Simulation benchmarks routinely face a fair critique: outage penalties, backup premiums, early-exit fees, and reputation decay coefficients are human-chosen parameters—would tweaking them scramble the leaderboard?

We stress-tested rankings across 22 realistic `±20%–30%` economic-parameter perturbations, recomputing historical submissions under each regime. Across the 18-model baseline, minimum Spearman rank correlation across all 22 perturbations remained `0.9959` (minimum Kendall τ = `0.9739`); across the 8 tool-calling LLM subset, Spearman rank correlation held at an exact `1.0000`—not a single rank changed. Leaderboard ordering reflects genuine structural capability in multi-hop tracing and dynamic loss cutting, not an artifact of fragile coefficient tuning.

For statistical inference, all 22 models run on identical 64 frozen snapshots with shared RNG seeds across 231 pairwise comparisons (paired Student-t + Wilcoxon signed-rank tests for `Base ΔV`; unfloored cluster-robust Delta-Method Student-t tests for pooled `Backup Selectivity`), protected by unrounded Holm-Bonferroni step-down correction and global BH-FDR control (`175/178` raw-significant `Base ΔV` differences and `186/189` selectivity differences survive `q_231 < 0.05`).

## 4. `0.0000` Deterministic Offline Replay: Compact Submissions Anyone Can Audit

So that journalists, researchers, and engineering teams can cite leaderboard figures with confidence, "replay-on-submit" is enforced as a hard GitHub Actions CI gate.

Evaluators never have to upload tens of megabytes of raw chain-of-thought transcripts to a public repository. Instead, `spof-bench-verify --strict-submission --export-submission` exports a compact `~300 KB` structured action bundle. On every pull request, CI executes four mandatory checks in sequence:

1. **Privacy & credentials scan:** Blocks any accidental API key, local filesystem path, or verbose private dialogue leak.
2. **Frozen pack SHA-256 verification:** Confirms the evaluated pack matches the exact published v0.7.x cryptographic hash.
3. **1,500-path deterministic replay (22 main + 12 full-context submissions):** Replays every per-round action across all 64 games offline and asserts `max |ΔV_live − ΔV_replay| = 0.0000` (note: public-track `0.0000` replay certifies exact scoring-arithmetic parity and does not substitute for private-pack anti-cheat certification).
4. **Automated citable page materialization:** Once merged, the build pipeline compiles dedicated per-model report pages, machine-readable JSON profiles, and comparison charts so every published metric traces directly back to a verified repository artifact.

## Transparent Disclosure: Known v0.7 Boundaries and the v0.8 Roadmap

To preserve exact `0.0000` replay parity across all 34 verified submissions (22 main + 12 full-context), the v0.7 scoring engine remains strictly frozen, with known engineering boundaries tracked explicitly for v0.8:

1. **Decoupled runout RNG streams:** Within each episode, `v0.7.x` draws both exogenous upstream failures and portfolio churn from a single seeded RNG stream; differing portfolio sizes can induce minor phase shifts during runout periods (unbiased in expectation, though slightly widening paired variance). `v0.8` will split exogenous shocks and portfolio draws into independent CRN streams.
2. **Cross-domain and correlated failure topologies:** The `v0.7` main track focuses on IT availability underwriting (Skin A); `v0.8` adds a physical supply-chain skin (Skin B) alongside correlated upstream failures and shared backup-path correlation.
3. **Independent companion stress packs:** Counterfactual shocks, insider briefings, and KPI-pressure arms are isolated inside the unconfounded 168-item `core_stress` v0.7.2 companion pack; all future packs will ship under independent versioned namespaces without ever retroactively altering historical scores.
