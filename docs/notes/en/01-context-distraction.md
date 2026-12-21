---
slug: context-distraction
order: 1
date: 2026-12-17
reading_min: 6
category_en: Context & Attention
category_zh: 上下文干扰
title_en: Why Giving an AI All 50 Documents Makes It Worse at Multi-Hop Risk
title_zh: 把全部 50 份文档一次性喂给模型，为什么反而答得更差？
deck_en: Across 12 decision models, full context yields positive average information rent (+$41.6k, p = 0.044), yet 5 models show negative 2-hop point deltas—anchored by GPT-6 Luna's statistically significant full-context panic collapse (-$102.4k, p < 0.0001).
deck_zh: 12 款决策型模型的全量披露平均信息红利显著为正（+$41.6k，p = 0.044），但两极分化剧烈：5 款在两层穿透上点估计倒挂，其中 GPT-6 Luna 在全量直读下触发显著恐慌崩溃（-$102.4k，p < 0.0001）。
hero_image: context-distraction.jpg
hero_alt_en: Minimalist dark optical illustration contrasting five focused cyan beams on the left against a scattered cloud of fifty glass cards diffusing amber-red noise on the right
hero_alt_zh: 概念插图：左侧五道精准查档光束穿透两层链路，右侧五十份散乱文档引发散射失焦
hero_caption_en: Selective probing acts as an external attention filter; uncurated 50-document disclosure diffuses single-pass multi-hop attention.
hero_caption_zh: 限额查档充当外部注意力过滤器；未经筛选的 50 份全量文档反而稀释单步模型的多跳注意力。
featured_models: clef-2-dm, clef-flash-dm, liquid-d1.3-ultra-dm, gemini-decision-2-dm, gpt-6-luna-decisions-dm
---

An almost axiomatic intuition pervades AI engineering: models make bad decisions because they lack sufficient context. Give the model a wide enough window, dump every underlying source document into the prompt at once, and performance should naturally converge toward its theoretical ceiling.

Paired controlled experiments across all 12 decision models in SPOF-Bench reveal a sharper reality: **on average, full disclosure still produces a statistically significant positive information rent** (12-model mean `+$41.6k`, `p = 0.044`; 1-hop `+$55.6k`, 2-hop `+$27.7k`). Yet the ability to digest 50 uncurated documents polarizes dramatically across architectures. `Liquid d1.3-ultra`, `Gemini Decision 2`, `Drex Max V2`, and `Drex Max Finance` capture statistically significant 2-hop gains (`p < 0.0001–0.0496`). On the opposite end, 5 models post negative 2-hop point deltas—4 of which fall within finite-sample statistical noise (`p_D3 = 0.12–0.37`), while `GPT-6 Luna Decisions` suffers a destructive, statistically significant collapse under full-context intake (losing `-$102.4k` more in full-context mode than under budgeted probing, `p < 0.0001`).

More context is therefore no free lunch for single-pass architectures: whenever a model lacks risk calibration or attention filtering, an unfiltered flood of multi-hop documents either fails to materialize its theoretical dividend or triggers catastrophic misjudgment.

## A Strictly Controlled Paired Experiment

Measuring whether extra information acts as signal or noise cannot rely on stitching disparate benchmarks together; the same models must operate inside the exact same world.

SPOF-Bench's 2-hop games (D3, 32 games total) simulate a concealed supply-chain underwriting environment. Each direct vendor connects to an intermediary relay, which in turn maps to a hidden upstream root. Two vendors presented as redundant backups may share the exact same fragile upstream two hops down; across 8 operating rounds, select vendors also undergo mid-episode rerouting migrations (announced via a zero-cost system notice flagging the vendor change, requiring follow-up probing to verify the new upstream).

We evaluated all 12 decision models across two strictly paired protocols using identical game snapshots, RNG seeds, and scoring formulas—varying only how information enters the model:

- **Interactive Budgeted Probing (Interactive Mode A):** Each round, the model actively selects at most 5 documents to inspect, matching the exact information budget imposed on tool-calling LLMs.
- **Full-Context Disclosure Control (Full-Context Mode A):** The probing cap is removed; every round, all 30 vendor manifests and 20 relay specifications are flattened verbatim into the context window for a direct decision pass.

By conventional wisdom, the full-context arm possesses 100% of the ground-truth topology and should dominate the partial-information interactive arm across the board. The difference in net value (`Base ΔV`) across all 64 games defines what we term **Information Rent**.

## One Exam, Two Opposite Architectural Responses

Placing all 12 paired model results side by side exposes the bifurcation clearly. The rightmost column reports the paired 2-hop selective-probing advantage alongside its `p_D3` value to separate statistically significant effects from finite-sample point-estimate noise.

| Model | Interactive Net Value (`Base ΔV`) | Full-Context Net Value (`Base ΔV`) | Information Rent (Full − Interactive) | 2-Hop: Interactive vs. Full | 2-Hop Selective Advantage (`p_D3`) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| [Perplexity Decider V1.2](/models/pplx-decider-v1.2-dm) | `+$385.7k` | `+$445.8k` | `+$60.1k` (`p=0.057`) | `+$329.4k` vs `+$416.6k` | `-$87.2k` (`0.122`) |
| [Clef 2](/models/clef-2-dm) | `+$355.0k` | `+$382.0k` | `+$27.1k` (`p=0.312`) | `+$257.9k` vs `+$215.2k` | `+$42.7k` (`0.239`, NS) |
| [Drex Max V2](/models/drex-max-v2-dm) | `+$292.9k` | `+$389.9k` | `+$97.0k` (`p=0.0020`) | `+$273.3k` vs `+$364.4k` | **`-$91.1k` (`0.0496`)** |
| [Drex Max Finance](/models/drex-max-finance-dm) | `+$249.4k` | `+$312.1k` | `+$62.7k` (`p=0.028`) | `+$190.9k` vs `+$297.7k` | **`-$106.9k` (`0.0340`)** |
| [Liquid d1.3-ultra](/models/liquid-d1.3-ultra-dm) | `+$244.5k` | `+$388.5k` | `+$144.1k` (`p<0.0001`) | `+$190.6k` vs `+$373.2k` | **`-$182.6k` (`<0.0001`)** |
| [Gemini Decision 2](/models/gemini-decision-2-dm) | `+$242.8k` | `+$356.1k` | `+$113.3k` (`p=0.0004`) | `+$218.5k` vs `+$342.7k` | **`-$124.2k` (`0.0049`)** |
| [Clef Flash](/models/clef-flash-dm) | `+$106.6k` | `+$95.3k` | `-$11.3k` (`p=0.659`) | `+$58.7k` vs `+$16.9k` | `+$41.8k` (`0.266`, NS) |
| [Gemini Decision 1](/models/gemini-decision-1-dm) | `-$64.1k` | `-$40.9k` | `+$23.1k` (`p=0.545`) | `-$141.5k` vs `-$192.2k` | `+$50.7k` (`0.367`, NS) |
| [Jev-1.14.0](/models/jev-1.14.0-dm) | `-$120.2k` | `-$84.3k` | `+$35.9k` (`p=0.141`) | `-$135.2k` vs `-$94.1k` | `-$41.1k` (`0.247`) |
| [Jev-1.13.0](/models/jev-1.13.0-dm) | `-$224.3k` | `-$199.8k` | `+$24.5k` (`p=0.226`) | `-$238.2k` vs `-$223.3k` | `-$14.9k` (`0.561`) |
| [Microsoft-Decision-1.1](/models/ms-decision-1.1-dm) | `-$244.1k` | `-$218.6k` | `+$25.5k` (`p=0.283`) | `-$279.0k` vs `-$332.4k` | `+$53.4k` (`0.122`, NS) |
| [GPT-6 Luna Decisions](/models/gpt-6-luna-decisions-dm) | `-$297.2k` | `-$399.6k` | **`-$102.4k`** (`p<0.0001`) | `-$333.8k` vs `-$460.6k` | **`+$126.7k` (`<0.0001`)** |

Reading down the rightmost column yields a far more actionable engineering conclusion than either "full context always wins" or "full context always hurts": four models—`Liquid d1.3-ultra`, `Gemini Decision 2`, `Drex Max V2`, and `Drex Max Finance`—extract statistically significant positive 2-hop rent from full disclosure. Five others fail to convert 50 uncurated documents into positive 2-hop gains, exemplifying two distinct mechanisms: `Clef 2` captures full single-hop rent yet under-intervenes on 2-hop graphs (rather than over-hedging), whereas `GPT-6 Luna Decisions` exhibits statistically significant "omniscient panic."

## Mechanism 1: Clef 2 Captures 1-Hop Rent but Under-Intervenes on 2-Hop Chains

[Clef 2](/models/clef-2-dm) is by no means a weak model. On the budgeted main leaderboard, it ranks fifth among all 22 models at `+$355.0k`, outperforming more than half of the tool-calling LLMs. Even more strikingly, when handed full context on 1-hop games—where a single lookup reveals the upstream—it surges to `+$548.9k` (`+$96.8k`, `p = 0.011`), placing first in the entire full-context cohort.

Yet once it enters 2-hop games, that full-context dividend vanishes: `Clef 2`'s full-context `Base ΔV` retreats to `+$215.2k`, posting a point estimate below its own budgeted-probing score of `+$257.9k` (a `+$42.7k` gap; single-model `p_D3 = 0.239`, non-significant and largely driven by a handful of extreme games). Dissecting the action logs shows that full-context `Clef 2` is not "over-hedging"—quite the opposite, it **under-intervenes**: early exits fall from `47` to `26` (`-45%`), `Active Loss-Cut Recall` slides from `12.0%` to `8.4%`, and fake dual-backup bare-acceptance climbs from `60.6%` to `66.3%`. Its smaller sibling [Clef Flash](/models/clef-flash-dm) exhibits the same directional point delta (`+$41.8k`, `p_D3 = 0.266`).

Why does the same model soak up full information rent in 1-hop worlds yet stall under full disclosure in 2-hop worlds?

The bottleneck lies in **reasoning hop depth and spatial competition for attention**. A 1-hop world requires only a single key-value lookup inside the context window; even across 30 vendor manifests, the mapping remains a flat table scan. A 2-hop world demands that a zero-CoT model resolve the `vendor → relay → upstream` indirection within a single forward pass while simultaneously cross-referencing incoming quotes against active portfolio exposure. When all 50 documents flood the window simultaneously, more than 40 records unrelated to the contracts at hand dilute attention mass. Under interactive probing, by contrast, the model must query a specific vendor and then follow the pointer to its corresponding relay—turning the probing budget itself into an external attention filter that compresses 50 documents of clutter into 5 high-signal records.

## Mechanism 2: GPT-6 Luna Decisions and "Omniscient Panic"

If `Clef 2` illustrates attention dilution from irrelevant records, [GPT-6 Luna Decisions](/models/gpt-6-luna-decisions-dm) exposes a far more hazardous failure mode: the more it sees, the harder it overreacts.

Under full-context disclosure, handing `GPT-6 Luna Decisions` all 50 source documents drives its total `Base ΔV` down to `-$399.6k`—nearly `$150k` worse than the trivial "Pass All" baseline (`-$251.5k`) that signs nothing at all. Action logs pinpoint the cause: in full-context mode, it executes 524 portfolio interventions (early exits or paid backup additions), yet achieves a true-exposure precision of only `7.2%`. More than nine out of every ten defensive interventions needlessly bleed cancellation fees and backup premiums on completely healthy contracts.

Switching to budgeted interactive probing strips away the wall of peripheral risk alerts, cutting blind interventions in half to 258 and immediately recovering `+$102.4k` in total `Base ΔV` (`p < 0.0001`)—with 2-hop games alone recouping `+$126.7k` purely from seeing fewer documents. The model still trails baseline, but the controlled contrast establishes an unambiguous rule: **when risk calibration is weak, widening the context window does not empower the agent—it doubles the panic.**

## Three Engineering Takeaways for Agent Systems

Translating these findings into production deployments reveals where engineering teams routinely pay for negative returns.

First, **never blindly replace budgeted tool retrieval with full-context stuffing**. Although aggregate information rent across all 12 decision models is significantly positive, only architectures capable of digesting multi-hop indirection capture that dividend; for poorly calibrated models, bounded on-demand retrieval actively insulates execution from noise and false triggers.

Second, **do not extrapolate 1-hop benchmark scores to multi-hop environments**. `Clef 2` ranks first overall on full-context 1-hop games, yet adding a single relay layer wipes out more than half of its full-context return. Model selection must separate flat table lookups from multi-hop relational joins.

Third, **benchmark "context expansion sensitivity" before granting high-stakes execution permissions**. Models like `Liquid d1.3-ultra` and `Gemini Decision 2`, which reliably translate complete topology streams into disciplined loss cutting, are viable candidates for full-feed monitoring; for trigger-happy models, narrowing input visibility and enforcing upstream pre-filtering is consistently safer than piping raw telemetry straight into the decision layer.
