---
slug: cold-takeover-silent-migration
order: 5
date: 2026-12-17
reading_min: 5
category_en: Dynamic Belief
category_zh: 冷接管与静默迁移
title_en: Cold Takeover and Mid-Episode Migrations: Why 17 of 22 Models Lose Money Without Handoff Notes
title_zh: 没有交接笔记的凌晨告警：为什么 22 款模型里有 17 款在「冷接管」中亏损？
deck_en: Without handoff notes (n = 4 exploratory D3 games) or when 2-hop vendor routes shift mid-game, most agents lose ground—while Gemini 4 Neon and Drex Max V2 lead 2-hop retention.
deck_zh: 拿掉交接笔记（探索性 n=4 切片）或中途发生两层供应商重路由后，多数模型陷入亏损或大幅衰减；Gemini 4 Neon 与 Drex Max V2 领跑两层收益保持率。
hero_image: cold-takeover-silent-migration.jpg
hero_alt_en: Isometric dark-glass three-layer infrastructure grid with fog over the upper vendor layer, a glowing radar ring scanning middle relays, and a violet link silently curving toward a crimson stressed root
hero_alt_zh: 概念插图：三层暗色玻璃架构，顶层被无交接迷雾笼罩，中层雷达扫描出一条悄然弯向红色故障上游的紫色中转链路
hero_caption_en: Production outages rarely start from clean state—agents must both throttle blind intake and invalidate stale beliefs when relays migrate.
hero_caption_zh: 真实生产故障从不给干净起点：智能体既要在盲飞时主动关闸，也要在链路静默迁移后及时推翻旧笔记。
featured_models: claude-opus-5.5, gemini-4-neon, meta-muse-ember-1.1, pplx-decider-v1.2-dm, glm-5.4
featured_replay: CORE_V07_051_D3_BASE&round=11
---

Most agent benchmarks tilt the board in the model's favor: clean initial state, fixed rules, static topology. Probe the documentation once in order, and every downstream decision glides to completion.

Production operations are never that polite. When an on-call agent wakes up at 3 a.m. to take over a live system, two failure regimes dominate: either the outgoing shift left zero documentation atop a stack of opaque legacy dependencies (**Cold Takeover**), or last week's architecture diagram has silently gone stale after an intermediary quietly rerouted traffic into a failing data center (**mid-episode migration**).

In SPOF-Bench, these two stress regimes split the leaderboard wide open. Strip away handoff notes (`n = 4` exploratory slice) and 17 of 22 models lose money, with even the #3 overall flagship bleeding more than `$500k` in a single episode. Across the 32 2-hop games featuring mid-episode vendor rerouting, `Gemini 4 Neon` leads all 22 models with `96.8%` 1-hop-to-2-hop return retention (followed by `Drex Max V2` at `87.4%`).

## Case Study: Game #051 and a `$1.55M` Ranking Reversal

[Game #051 (`CORE_V07_051_D3_BASE`)](/replays?case=CORE_V07_051_D3_BASE&round=11) is the benchmark's harshest Cold Takeover scenario.

At the start of Round 11, the agent drops straight into a burning portfolio: 18 live legacy contracts, 4 hidden upstreams simultaneously alerting or failing, and **completely blank handoff notes**. Capped at 5 document probes per round, the model cannot possibly audit all 18 inherited contracts alongside the fresh incoming quotes in one turn.

Confronted with the exact same zero-visibility opening, four frontier LLMs diverge dramatically:

- **[Claude Opus 5.5](/models/claude-opus-5.5)** stabilizes new-quote quality first and concentrates its probes on tracing the underlying chains of high-value contracts, finishing at `+$727.0k`—first in the entire cohort on this episode.
- **[GLM-5.4](/models/glm-5.4)**—sitting outside the top ten on the main leaderboard—senses the blind-spot hazard on Turn 1, immediately shifts next-round intake posture to `Strict` to close the valve on unverified quotes, and finishes solidly positive at `+$121.8k`.
- **[Qwen4-Max](/models/qwen4-max)**, despite ranking #3 overall, never taps the brakes on Round 1. Holding a Balanced intake posture before its dependency map is built, it continues absorbing heavy quote volume each round, hits trap after trap, and crashes to `-$517.3k`.
- **[GPT-6.3-Astra](/models/gpt-6.3-astra)** sticks with its habitual high-volume Aggressive intake, blindly signs 11/15 fake dual-backup traps, and plunges to `-$823.8k`.

In a single episode, first and last place separate by `$1,550.8k`. Cold Takeover does not test how fast an agent reads—it tests whether the agent **instinctively shuts the intake valve when visibility drops to zero.**

## Exploratory Cold Takeover Slice: Only 5 of 22 Models Finish Positive

An explicit statistical caveat comes first: Core Base-64 contains only **4 Cold Takeover episodes, all in D3 (`n = 4`)**, yielding wide confidence intervals (for instance, `Claude Opus 5.5`'s 95% CI spans `[-$567k, +$877k]`, and `0/22` models clear a strictly positive CI). This slice is therefore **strictly an exploratory diagnostic profile and must not be used for significance-based ranking**. Even as a qualitative stress profile, however, seeing 17 of 22 models bleed negative and only 5 finish positive highlights the acute fragility of no-handoff starts.

| Point-Estimate Rank | Model | Main Rank | Cold Takeover `Base ΔV` (`n=4` exploratory) | Overall `Base ΔV` (`n=64`) |
| :---: | :--- | :---: | ---: | ---: |
| 1 | [Claude Opus 5.5 (Med)](/models/claude-opus-5.5) | `#2` | **`+$155.1k`** | `+$419.2k` |
| 2 | [Meta Muse Ember 1.1](/models/meta-muse-ember-1.1) | `#7` | **`+$125.5k`** | `+$343.4k` |
| 3 | [Gemini 4 Neon (Med)](/models/gemini-4-neon) | `#1` | **`+$111.3k`** | `+$525.3k` |
| 4 | [Perplexity Decider V1.2](/models/pplx-decider-v1.2-dm) | `#4` | **`+$71.0k`** | `+$385.7k` |
| 5 | [GLM-5.4 (high)](/models/glm-5.4) | `#11` | **`+$12.4k`** | `+$275.5k` |
| — | *Remaining 17 models (incl. Drex Max V2, Qwen4-Max, Clef 2, GPT-6.3-Astra)* | — | `-$30.2k` to `-$421.1k` | — |

One subtle cross-protocol contrast deserves emphasis. Under the full-context control arm, decision models perform remarkably well on Cold Takeover: `Perplexity Decider V1.2` hits `+$285.0k`, `Gemini Decision 2` reaches `+$232.8k`, and `Liquid d1.3-ultra` posts `+$174.8k`. Strip away omniscience and require them to reconstruct an unknown graph at 5 probes per round, and virtually every decision model hemorrhages value—leaving only `Perplexity Decider V1.2` barely positive at `+$71.0k`.

The reason is straightforward: without historical notes, an agent must simultaneously triage which inherited legacy contracts carry lethal exposure and allocate scarce probe slots to new quotes. That dynamic budget-scheduling problem under deep uncertainty still depends heavily on deliberate System-2 planning.

## Mid-Episode Rerouting Migrations: Who Preserves 2-Hop Returns?

While Cold Takeover tests starting from zero knowledge, the 32 2-hop games (D3) test a quieter everyday hazard: **facts you already verified expire mid-episode.**

In 1-hop games, vendor-to-upstream bindings stay frozen from Round 1 through Round 8—probe once, trust forever. In `v0.7.x` 2-hop games, however, select vendors reroute their relay path to a different upstream mid-episode (the environment emits a `probe_cost = 0` change bulletin naming the vendor, without disclosing its new upstream or risk exposure, requiring 2 fresh probes to confirm the updated chain; fully unannounced, silent relay-layer migrations are scheduled for `v0.8`).

Most models still fall straight into stale-note anchoring—having confirmed in Round 2 that a vendor pointed to a healthy upstream, they ignore the change bulletin rather than spending probes to re-verify. Compare how leading models hold up moving from 1-hop (D2) to 2-hop (D3):

| Model | 1-Hop Net Value (D2) | 2-Hop Net Value (D3) | Decay (D3 − D2) | D3/D2 Retention | Post-Migration Re-Probe Rate |
| :--- | ---: | ---: | ---: | ---: | ---: |
| [Gemini 4 Neon (Med)](/models/gemini-4-neon) | `+$534.0k` | **`+$516.7k`** | **`-$17.3k`** | **`96.8%`** | **`81.6%`** |
| [Drex Max V2](/models/drex-max-v2-dm) | `+$312.5k` | **`+$273.3k`** | **`-$39.2k`** | **`87.4%`** | — |
| [DeepSeek-V4.1-Flash-1017](/models/deepseek-v4.1-flash-isoquant) | `+$385.4k` | `+$321.1k` | `-$64.4k` | `83.3%` | `69.4%` |
| [Gemini Decision 2](/models/gemini-decision-2-dm) | `+$267.0k` | `+$218.5k` | `-$48.6k` | `81.8%` | — |
| [Qwen4-Max](/models/qwen4-max) | `+$428.9k` | `+$343.8k` | `-$85.0k` | `80.2%` | `63.3%` |
| [Perplexity Decider V1.2](/models/pplx-decider-v1.2-dm) | `+$442.0k` | `+$329.4k` | `-$112.6k` | `74.5%` | — |
| [Meta Muse Ember 1.1](/models/meta-muse-ember-1.1) | `+$423.3k` | `+$263.5k` | `-$159.8k` | `62.2%` | `69.4%` |
| [DeepSeek-V4.1-Flash-1214](/models/deepseek-v4.1-flash-1214) | `+$421.4k` | `+$255.3k` | `-$166.1k` | `60.6%` | `57.1%` |
| [Claude Opus 5.5 (Med)](/models/claude-opus-5.5) | `+$512.9k` | `+$325.5k` | `-$187.5k` | `63.5%` | `77.5%` |
| [Clef 2](/models/clef-2-dm) | `+$452.1k` | `+$257.9k` | `-$194.2k` | `57.0%` | — |

The contrast is stark. On 1-hop games, `Claude Opus 5.5` (`+$512.9k`) tracks `Gemini 4 Neon` (`+$534.0k`) neck and neck. Once shifted onto 2-hop games, `Claude Opus 5.5` drops `-$187.5k` and `Clef 2` drops `-$194.2k`, whereas `Gemini 4 Neon` barely moves (`96.8%` retention), with newly added `Drex Max V2` taking second overall at `87.4%` retention.

Among tool-calling LLMs, post-migration re-probing discipline drives the gap directly: `Gemini 4 Neon` actively re-inspects updated vendor and relay specs on `81.6%` of migration opportunities (note: 5 of the 49 scheduled migrations occur after Round 8 settlement, placing the theoretical actionable ceiling at `44/49 = 89.8%`). Conversely, even though `DeepSeek-V4.1-Flash-1214` beats 1017 on 1-hop returns and loss-cut recall, its post-migration re-probe rate drops to `57.1%`, shaving nearly `$170k` (`-$166.1k`) off its 2-hop return.

## Two Hard Design Rules for Long-Horizon Agents

Both Cold Takeover and mid-episode migrations expose the same architectural defect: **most current agents treat external memory as an append-only static database.**

If your agent must operate in production across days or weeks, enforce two safeguards at the harness layer rather than hoping the model discovers them on its own:

1. **Attach TTLs and contradiction-invalidation hooks to memory records.** Never let a Round 1 dependency assertion keep permanent top confidence; whenever live telemetry contradicts a stored mapping, mark the entry dirty automatically and prompt mandatory re-verification.
2. **Wire an "unknown-exposure ratio" circuit breaker.** During blind handoffs like Cold Takeover, bake a `GLM-5.4`-style default safeguard into the runtime—whenever the unverified fraction of active portfolio exposure exceeds a threshold, automatically throttle new intake until existing mines are mapped and cleared.
