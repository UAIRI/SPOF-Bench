---
slug: diagnosis-action-gap
order: 3
date: 2026-12-17
reading_min: 5
category_en: Risk Execution
category_zh: 诊断与行动鸿沟
title_en: The Diagnosis-to-Action Gap: Why Finding the Risk Doesn't Mean Acting on It
title_zh: 查出来了却不肯止损：Agent 的「诊断—行动鸿沟」有多贵？
deck_en: In Game #038, two frontier LLMs log the exact same shared upstream while healthy—yet diverge by $582k once it fails. Across 22 models, screening accuracy and execution discipline rarely align.
deck_zh: 第 38 局里两款旗舰模型记下了完全相同的共享上游，故障后收益却相差 58 万美元。在全榜 22 款模型中，事前识别与在手执行普遍脱节。
hero_image: diagnosis-action-gap.jpg
hero_alt_en: Minimalist dark network illustration divided down the center where an emerald-blue beam severs links to a crimson core on the left while unsevered crimson fractures shatter nodes on the right
hero_alt_zh: 概念插图：画面左右对称，左侧以精准激光切断通往红色故障核的链路，右侧未切断的故障沿链路上涌
hero_caption_en: Identical dependency maps yield opposite outcomes depending on whether the agent acts when an upstream fails.
hero_caption_zh: 面对同一份底层依赖图，故障爆发时是否果断切断敞口，直接决定组合盈亏。
featured_models: qwen4-max, glm-5.4, meta-muse-ember-1.1, gpt-6.3-astra, deepseek-v4.1-flash-1214, gemini-decision-1-dm
featured_replay: CORE_V07_038_D3_BASE&round=15
---

The most common mistake in evaluating AI agent reliability is testing only whether the model can answer a question correctly.

If an agent locates a hidden single point of failure inside a pile of documents and records it neatly in its working notes, teams naturally assume it will act when that failure strikes. Multi-round trajectories in SPOF-Bench repeatedly shatter that assumption: **diagnosing a risk and pulling the loss-cut trigger are two orthogonal capabilities.**

In a 2-hop episode designated Game #038, two frontier models uncovered the exact same shared upstream in Round 11 and logged identical mappings into their respective notes. Four rounds later, that upstream went down—and the two models diverged by nearly `$582k` by the final round.

## Case Study: `Fjord-Ledger-Store` in Game #038

Zoom directly into [Game #038 (`CORE_V07_038_D3_BASE`)](/replays?case=CORE_V07_038_D3_BASE&round=15), a standard 8-round 2-hop scenario.

During Round 11, both [Qwen4-Max](/models/qwen4-max) and [GLM-5.4](/models/glm-5.4) completed the full two-hop trace during document probing. Independently, each confirmed that two incoming quotes—`C_11_00` and `C_11_03`—carried distinct vendor labels on the surface yet converged on the exact same hidden upstream, `Fjord-Ledger-Store`. Because that upstream was still healthy in Round 11, both models made the identical underwriting decision: signing both contracts without paid backups, booking an identical Round 11 net value of `+$114.1k`.

Had this been a static multi-hop QA benchmark, both models would have scored 100%.

The real divergence arrived four rounds later in Round 15, when an industry bulletin flagged `Fjord-Ledger-Store` as failing. At that exact moment, both models had the Round 11 dependency map sitting verbatim in their notebooks.

- `Qwen4-Max` consulted its 2-hop dependency notes, weighed early-exit penalties against multi-round outage payouts, exited 4 exposed contracts immediately that round, executed 9 early exits across the full episode, acted on 6/6 live damaged-portfolio opportunities, and finished at `+$781.5k`.
- `GLM-5.4` executed zero early exits after Round 15 and purchased zero independent backups for its impaired holdings. Leaving 10 outage exposures untouched across the episode, it finished at just `+$199.1k`.

Identical starting state, identical diagnosis, `$582.4k` apart. When failure struck, `GLM-5.4` was not blind to the exposure—its policy froze between paying a certain, bounded exit fee and gambling that the upstream would recover on its own next round.

## Across All 22 Models: No Single Architecture Sweeps Every Dimension

Game #038 is no outlier. Separating all 22 models across upfront screening, live loss cutting, and total `Base ΔV` exposes sharp dimensional dissociation.

| Model | Main Rank | Net Value (`Base ΔV`) | Backup Selectivity | Active Loss-Cut Recall | Exits / Add-Backups | Behavioral Signature |
| :--- | :---: | ---: | ---: | ---: | ---: | :--- |
| [Gemini 4 Neon](/models/gemini-4-neon) | `#1` | `+$525.3k` | `+58.0pp` | `46.2%` | `36 / 256` | Most balanced across all dimensions; minimal decay |
| [Perplexity Decider V1.2](/models/pplx-decider-v1.2-dm) | `#4` | `+$385.7k` | **`+69.8pp`** | `34.4%` | `16 / 258` | #1 overall in upfront screening |
| [Meta Muse Ember 1.1](/models/meta-muse-ember-1.1) | `#7` | `+$343.4k` | `+48.8pp` | **`47.7%`** | `5 / 281` | #1 overall in Active Loss-Cut Recall (backup-heavy) |
| [DeepSeek-V4.1-Flash-1017](/models/deepseek-v4.1-flash-isoquant) | `#6` | `+$353.2k` | `+50.1pp` | `7.4%` | `8 / 42` | Disciplined upfront; almost inert post-signing |
| [DeepSeek-V4.1-Flash-1214](/models/deepseek-v4.1-flash-1214) | `#8` | `+$338.4k` | `+51.9pp` | `27.6%` | `24 / 101` | 3.7x recall jump over the 1017 release |
| [GPT-6.3-Astra](/models/gpt-6.3-astra) | `#9` | `+$306.5k` | `+56.9pp` | `36.4%` | `42 / 141` | #1 loss-cut precision (`88.0%`), dragged down by aggressive intake |
| [Qwen4-35B-A3B](/models/qwen4-35b-a3b) | `#15` | `+$216.9k` | `+32.9pp` | `3.4%` | `0 / 25` | Zero early exits across all 64 games |
| [Gemini Decision 1](/models/gemini-decision-1-dm) | `#18` | `-$64.1k` | `+35.8pp` | `28.1%` | `643 / 38` | Hyperactive exiting; overall precision only `7.3%` |

Four distinct diagnosis-to-action failure profiles stand out immediately.

### 1. Strict Upfront Gatekeeping, Inert Post-Signing Execution
`DeepSeek-V4.1-Flash-1017`, `GLM-5.4`, and `Qwen4-35B-A3B` populate this cluster. Across 64 games and 512 operating rounds, `Qwen4-35B-A3B` logs a glaring `0` early exits. Even when exposure sits documented in their notes, these policies absorb ongoing outage penalties rather than cutting losses proactively.

Encouragingly, execution inertia can be repaired directly via post-training. Comparing DeepSeek's two official checkpoints—from [1017](/models/deepseek-v4.1-flash-isoquant) to [1214](/models/deepseek-v4.1-flash-1214)—`Active Loss-Cut Recall` leaps 3.7x from `7.4%` to `27.6%`, with add-backup precision reaching `65.3%`. Willingness to cut losses is a property of training alignment, not a hard parameter ceiling.

### 2. Surgical Loss-Cut Precision Undone by Intake Posture
[GPT-6.3-Astra](/models/gpt-6.3-astra) presents the starkest paradox on the board. Its live loss-cut precision reaches `88.0%` (#1 of 22 models), its primary-document probe share hits `97.7%` (#1 among LLMs), and its `+56.9pp` `Backup Selectivity` sits near the top of the LLM tier. On those individual sub-metrics, it looks like a contender for #1.

Yet it finishes ninth overall (`+$306.5k`). Trajectory inspection reveals the culprit in **portfolio intake posture**: in `79.5%` of rounds, it sets next-round intake to `Aggressive`, flooding its balance sheet with unverified high-risk quotes faster than even surgical live interventions can patch the leaks.

### 3. Topping Loss-Cut Recall Strictly Through Backup Additions
Running on OpenRouter's free tier, [Meta Muse Ember 1.1](/models/meta-muse-ember-1.1) demonstrates an alternative execution playbook. It claims #1 across all 22 models in `Active Loss-Cut Recall` at `47.7%`, yet executes only 5 early exits across 64 games while performing 281 live backup additions. Rather than absorbing early-termination penalties, it buys structural reinforcement for distressed contracts—producing `+$343.4k` overall and the #2 Cold Takeover point estimate at zero API cost.

### 4. The Opposite Extreme: Turning Action Into Self-Inflicted Bleed
High intervention volume is not inherently virtuous. [Gemini Decision 1](/models/gemini-decision-1-dm) posts `28.1%` `Active Loss-Cut Recall`—nominally higher than several profitable models. To scrape together that recall, however, it fires off 643 early exits across 64 games at just `7.3%` overall precision: nine out of every ten contracts it tears up were profitable, healthy holdings. That indiscriminate churn drags its total `Base ΔV` down to `-$64.1k`.

## Stop Validating Production Agents on QA Accuracy Alone

For teams deploying agents into financial risk controls, cloud operations, or supply-chain dispatch, SPOF-Bench's empirical breakdown points to a concrete acceptance standard: **evaluate diagnostic accuracy and execution discipline separately, and audit both intervention precision and portfolio-level guardrails.**

Measure knowledge-graph QA alone, and `GLM-5.4` looks indistinguishable from `Qwen4-Max`. Track loss-cut recall alone, and `Gemini Decision 1`'s collateral destruction slips past unnoticed. Track per-action precision alone, and `GPT-6.3-Astra`'s intake flood hides behind an `88.0%` headline number. Only closed-loop simulation that couples diagnosis, execution precision, and global pacing reveals whether an agent truly deserves production execution authority.
