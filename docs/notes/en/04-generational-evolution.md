---
slug: generational-evolution
order: 4
date: 2026-12-17
reading_min: 6
category_en: Model Upgrades
category_zh: 代际演进解剖
title_en: Generational Evolution Under a Microscope: What Model Upgrades Actually Fix
title_zh: 显微镜下的模型代际跃迁：同一套 64 局考题，迭代到底修好了什么？
deck_en: Pairing predecessors and successors on 64 frozen games exposes distinct upgrade mechanisms across 7 family diffs—from slashing panic exits to unlocking active loss cutting.
deck_zh: 把 7 组同系新旧版本放在相同 64 局种子上直接做减法，会发现每次「涨分」背后修好的底层毛病完全不同。
hero_image: generational-evolution.jpg
hero_alt_en: Minimalist dark scientific optics illustration showing three sequential smoked-glass lenses transforming scattered red-amber rays into collimated violet, cyan, and emerald beams
hero_alt_zh: 概念插图：三组递进的精密暗色光学镜片，将左侧散乱轨迹逐步校准为右侧精准聚焦的光束
hero_caption_en: Paired evaluations isolate what each model generation actually repairs—noise reduction, precision calibration, or active intervention.
hero_caption_zh: 同种子配对评测能将总分提升拆解到具体的机制修补：去噪、精度校准或主动止损。
featured_models: gemini-decision-2-dm, gemini-decision-1-dm, clef-2-dm, clef-flash-dm, qwen4-max, deepseek-v4.1-flash-1214, jev-1.14.0-dm
---

Every major model launch ships with a bar chart showing the new checkpoint beating its predecessor by a few percentage points. Yet a single aggregate score explains almost nothing: did the successor actually diagnose dependencies more accurately, eliminate unforced errors, or merely shift its risk appetite?

Because SPOF-Bench freezes the exact same 64 game snapshots and RNG seeds across every evaluated model, we can pair predecessor and successor checkpoints within each family head-to-head—computing exact 64-game win-loss records and attributing every dollar of score delta back to concrete behavioral changes.

Dissecting all 7 intra-family upgrade pairs on the leaderboard uncovers a striking pattern: **headline gains across different families repair completely different underlying failure modes.**

## All Seven Intra-Family Upgrade Diffs at a Glance

The table below summarizes paired statistical tests for all 7 intra-family transitions in SPOF-Bench (every delta is `successor − predecessor` on the identical 64 frozen seeds, reporting both raw paired `p_raw` and family-wide 231-pair Holm-corrected `p_Holm_all`).

| Upgrade Pair (Old → New) | Paired `Base ΔV` Diff | 64-Game W–L | Significance (`p_raw` / `p_Holm_all`) | Selectivity Shift | Primary Mechanism Repaired |
| :--- | ---: | :---: | ---: | ---: | :--- |
| [Gemini Decision 1](/models/gemini-decision-1-dm) → [Decision 2](/models/gemini-decision-2-dm) | **`+$306.8k`** | `55–9` | `< 0.0001` / `< 0.0001` | `+35.8pp → +65.2pp` | Slashes 84% of false-positive exits + maxes out primary probing & selectivity |
| [Clef Flash](/models/clef-flash-dm) → [Clef 2](/models/clef-2-dm) | **`+$248.4k`** | `50–14` | `< 0.0001` / `< 0.0001` | `+35.9pp → +36.0pp` | Flat selectivity, but ~5x jump in live loss-cut precision |
| [Qwen-Max (Non-Reasoning)](/models/qwen-max) → [Qwen4-35B-A3B](/models/qwen4-35b-a3b) | **`+$237.7k`** | `50–14` | `0.000001` / `0.00008` | `+41.2pp → +32.9pp` | Drops secondary commentary & blind backups; adopts primary-doc discipline |
| [Qwen4-35B-A3B](/models/qwen4-35b-a3b) → [Qwen4-Max](/models/qwen4-max) | **`+$169.5k`** | `45–19` | `0.000024` / `0.0013` | `+32.9pp → +48.2pp` | Evolves from zero exits to 42% `Active Loss-Cut Recall` |
| [Jev-1.13.0](/models/jev-1.13.0-dm) → [Jev-1.14.0](/models/jev-1.14.0-dm) | **`+$104.1k`** | `46–18` | `< 0.0001` / `< 0.0001` | `+1.7pp → +7.1pp` | Just a `0.01` minor bump significantly relaxes excessive rejection |
| [Drex Max Finance](/models/drex-max-finance-dm) → [Drex Max V2](/models/drex-max-v2-dm) | `+$43.5k` | `38–26` | `0.078` / `1.000` (NS) | `+61.2pp → +66.1pp` | Significant `+$82.4k` 2-hop leap; positive overall point delta, NS at `p<0.05` |
| [DeepSeek-1017](/models/deepseek-v4.1-flash-isoquant) → [1214](/models/deepseek-v4.1-flash-1214) | `-$14.9k` | `32–32` | `0.702` / `1.000` (NS) | `+50.1pp → +51.9pp` | Dead-even headline score hiding a swap toward high loss-cut, lower re-probing |

Putting these transitions under the microscope reveals five distinct evolutionary pathways.

## Case 1: Gemini Decision 1 → 2 — From Hair-Trigger Panic to Disciplined Risk Control

The single largest generational leap on the leaderboard comes from Google's decision-model family. [Gemini Decision 2](/models/gemini-decision-2-dm) outperforms Generation 1 by `+$306.8k`, winning 55 of 64 games (`t = +8.26`) at a total run cost of just `$1.52`.

Generation 1's fatal flaw was unmistakable: across 64 games, `Gemini Decision 1` fired off 643 blind early exits at a dismal `7.3%` true-fault precision, hemorrhaging termination penalties. Generation 2 completely eliminates panic exiting—slashing early exits down to 102 while quadrupling action precision to `29.8%`. Simultaneously, it directs `100.0%` of its probe budget into primary source documents, boosting `Backup Selectivity` by `29.4` percentage points to `+65.2pp` (#3 out of all 22 models, trailing only `Perplexity Decider V1.2` and `Drex Max V2`).

Notably, Generation 2 did not achieve this by gambling aggressively—it still maintains conservative intake in over 90% of rounds, leaving its interactive `Base ΔV` at `+$242.8k`. Given full visibility in the full-context control arm, its return jumps immediately to `+$356.1k`, beating Generation 1 in 62 of 64 games. That profile marks a genuine structural overhaul.

## Case 2: Clef Flash → Clef 2 — Flat Selectivity, Nearly `$250k` Higher Return

Cloudflare's [Clef 2](/models/clef-2-dm) has drawn wide community interest (for example, Bitwidth cited its comparative benchmarks against Qwen4-35B-A3B and Clef Flash when analyzing the Qwen4-35B-A3B fine-tuning ecosystem). On SPOF-Bench, `Clef 2` beats `Clef Flash` by `+$248.4k` (50–14) and outperforms the open-weights MoE model [Qwen4-35B-A3B](/models/qwen4-35b-a3b) by `+$138.1k` (45–19, `p_raw = 0.00017`, `p_Holm_family = 0.0087`, `p_Holm_all = 0.017`).

Inspecting the sub-metrics between `Clef Flash` and `Clef 2`, however, turns up a deceptive headline: their `Backup Selectivity` is practically identical—`+35.9pp` for `Clef Flash` versus `+36.0pp` for `Clef 2`, a `0.1` percentage-point difference.

If upfront trap discrimination barely budged, where did nearly `$250k` of incremental profit come from? The answer lies in **eliminating unforced waste**. Across 64 games, `Clef Flash` indiscriminately purchased 392 paid backups on live holdings at just `12.4%` true-exposure precision, letting redundant insurance premiums eat away most of its underwriting margin. `Clef 2` cuts live backup additions down to 15 and focuses 92 targeted early exits, multiplying action precision nearly fivefold to `58.9%` while lifting primary-document probing from `85.8%` to `99.2%`. Doing fewer foolish things pays far more than getting one extra screening question right.

## Case 3: Qwen's Three-Step Ladder — Separating Reasoning Paradigm from Scale

Alibaba's Qwen family forms a clean three-tier progression on the leaderboard: non-reasoning [Qwen-Max](/models/qwen-max), compact reasoning MoE [Qwen4-35B-A3B](/models/qwen4-35b-a3b), and frontier reasoning [Qwen4-Max](/models/qwen4-max). Together, they let us price the separate contributions of adding reasoning chains versus scaling model capacity.

The first step (non-reasoning → compact reasoning MoE) adds `+$237.7k` (50–14). Its defining upgrade is not higher raw intelligence, but **stopping wasteful probing and blind insurance spend**. Non-reasoning `Qwen-Max` allocates only `13.0%` of its probes to primary documents, burning budget on secondary analyst commentary and invalid IDs; in [Game #025](/replays?case=CORE_V07_025_D2_BASE&round=6), it bought paid backups for 10 completely healthy contracts in Round 6 without reading a single vendor manifest, trailing seven reasoning models by more than `$1.1M` in that single game. Moving to compact reasoning `Qwen4-35B-A3B` lifts primary-document probing to `77.9%` and immediately stops the blind premium bleed.

The second step (compact reasoning MoE → frontier reasoning) adds another `+$169.5k` (45–19). What this tier unlocks is **proactive loss cutting**: `Qwen4-35B-A3B` logs 0 early exits across the entire run (`3.4%` recall), whereas frontier `Qwen4-Max` pushes primary probing to `93.0%` and executes 76 early exits alongside 186 backup additions, driving `Active Loss-Cut Recall` straight up to `42.0%`.

## Case 4: DeepSeek-V4.1-Flash 1017 → 1214 — A 32–32 Tie Masking a Complete Policy Swap

The upgrade most easily misread on a conventional single-score leaderboard is [DeepSeek-V4.1-Flash-1017](/models/deepseek-v4.1-flash-isoquant) versus the official [1214 release](/models/deepseek-v4.1-flash-1214).

Looking strictly at total `Base ΔV`, the two checkpoints sit at `+$353.2k` and `+$338.4k`—a statistically indistinguishable `-$14.9k` difference (`p = 0.702`) with an exact `32–32` win-loss split. On a headline leaderboard, most readers would dismiss this as a minor patch.

Sub-metric telemetry reveals two radically different behavioral policies underneath. The 1214 release gains `+$36.0k` on 1-hop games (`+$421.4k` vs `+$385.4k`), pushes primary-document probing to `89.2%`, and most importantly boosts `Active Loss-Cut Recall` 3.7x from `7.4%` to `27.6%` at a run cost of just `$7.08`. Simultaneously, however, its post-migration re-probe rate slides from `69.4%` down to `57.1%`, costing `-$65.8k` on 2-hop games and cancelling out its 1-hop and loss-cutting gains almost dollar for dollar. Without process-level diagnostics, this offsetting regression is completely invisible in the top-line number.

## Case 5: Jev-1.13.0 → 1.14.0 — Stress-Testing Resolution on a `0.01` Minor Release

Many agent benchmarks carry so much stochastic noise that only cross-generational leaps clear statistical significance. TypeSafe's adjacent minor checkpoints, [Jev-1.13.0](/models/jev-1.13.0-dm) and [Jev-1.14.0](/models/jev-1.14.0-dm), put SPOF-Bench's measurement resolution to the test.

Both models remain below breakeven within the same architectural family, yet paired same-seed testing cleanly isolates a `+$104.1k ± 18.4k` gain (`t = +5.66`, `p < 10^-6`, 46–18). The behavioral shift is transparent: `1.13.0` is overly rigid, accepting just `6.7%` of true dual-backup quotes and shutting out profitable and risky offers alike; `1.14.0` lifts true dual-backup acceptance to `16.6%`, beginning to harvest healthy underwriting premiums on low-risk quotes. Even for minor checkpoints that have yet to cross zero, frozen-seed paired design quantifies the exact magnitude and source of every increment.
