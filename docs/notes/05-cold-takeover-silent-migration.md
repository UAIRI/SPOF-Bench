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

绝大多数 Agent 基准测试都在帮模型降低难度：开局给一份干净的初始状态，规则写死，拓扑不变。只要模型按部就班查一次文档，后面的判断就能一路躺赢。

真实生产环境从来不这么客气。凌晨三点把一个值班 Agent 叫起来接手线上系统，最常见的局面只有两种：要么前任什么文档都没留，手上已经压着一堆未知依赖的存量资产（**冷接管**）；要么上周查过的架构图今天已经过期，某家中间商悄悄把流量切到了正在告警的机房（**静默迁移**）。

在 SPOF-Bench 中，这两种压力测试直接撕开了榜单梯队。拿掉交接笔记后（`n = 4` 探索性切片），22 款模型里有 17 款陷入亏损，平时排在第三的旗舰模型也会在单局里狂亏超过 50 万美元。而在 32 局存在中途供应商重路由的两层穿透测试里，全部 22 款模型中 `Gemini 4 Neon` 以 `96.8%` 保持率领跑（其次为 `Drex Max V2` 的 `87.4%`）。

## 贯穿案例：第 51 局，一局拉开 155 万美元的排名反转

[Game #051（`CORE_V07_051_D3_BASE`）](../replays.html?case=CORE_V07_051_D3_BASE&round=11) 是最残酷的冷接管现场。

第 11 期开局，模型被空投进一个已经失火的资产组合：手上有 18 份存量合同、4 个隐藏上游同时处于预警或故障状态，**交接笔记一片空白**。模型每回合只有 5 次查档额度，根本不可能一上来就把 18 份存量合同和当期新报价全部查清。

面对同样的盲飞开局，四款头部大模型的反应直接决定了整局生死：

- **[Claude Opus 5.5](../models/claude-opus-5.5.html)** 先稳住新单质量，集中火力摸清高价值合同的底层链路，最终录得 `+$727.0k`，拿下该局全场第一。
- **[GLM-5.4](../models/glm-5.4.html)** 在主榜上原本只排第十一，但它在开局第 1 回合就嗅到了危险，立刻把下期接单节奏切换为「严格（Strict）」，强行关闭未核查报价的入口，单局收在 `+$121.8k`。
- **[Qwen4-Max](../models/qwen4-max.html)** 虽然是主榜第三名，却没有在首期踩刹车。它维持均衡节奏，在依赖图还没画清之前继续每回合承接大量新报价，结果接连踩雷，单局暴亏 `-$517.3k`。
- **[GPT-6.3-Astra](../models/gpt-6.3-astra.html)** 延续了惯常的高频激进接单，盲签了 11/15 份假双备陷阱，单局跌到 `-$823.8k`。

仅仅这一局，最高分与最低分就拉开了 `$1,550.8k`。冷接管考的根本不是「查得有多快」，而是**在视野为零的时候，模型有没有自觉先关闸止血**。

## 冷接管探索性切片：22 款模型中仅有 5 款收正

必须先做严谨的统计边界说明：Core Base-64 中冷接管场景仅包含 **4 局且全部位于 D3（`n = 4`）**，置信区间极宽（例如 `Claude Opus 5.5` 的 95% CI 为 `[-$567k, +$877k]`，全榜 `0/22` 模型置信区间严格大于 0），**属于探索性诊断切片，不能用于显著性排序**。但作为定性压力剖面，22 款模型中有 17 款收负、仅 5 款收正的结果仍清晰暴露了无交接开局的失血风险。

| 点估计位次 | 模型 | 主榜总排名 | 冷接管净收益 (`n=4` 探索性) | 同口径总净收益 (`n=64`) |
| :---: | :--- | :---: | ---: | ---: |
| 1 | [Claude Opus 5.5 (Med)](../models/claude-opus-5.5.html) | `#2` | **`+$155.1k`** | `+$419.2k` |
| 2 | [Meta Muse Ember 1.1](../models/meta-muse-ember-1.1.html) | `#7` | **`+$125.5k`** | `+$343.4k` |
| 3 | [Gemini 4 Neon (Med)](../models/gemini-4-neon.html) | `#1` | **`+$111.3k`** | `+$525.3k` |
| 4 | [Perplexity Decider V1.2](../models/pplx-decider-v1.2-dm.html) | `#4` | **`+$71.0k`** | `+$385.7k` |
| 5 | [GLM-5.4 (high)](../models/glm-5.4.html) | `#11` | **`+$12.4k`** | `+$275.5k` |
| — | *其余 17 款模型（含 Drex Max V2、Qwen4-Max、Clef 2、GPT-6.3-Astra）* | — | `-$30.2k` 至 `-$421.1k` | — |

这里还有一个容易被忽略的对比。如果切到全量披露对照模式，决策型模型在冷接管上原本表现极佳：`Perplexity Decider V1.2` 全量能拿到 `+$285.0k`，`Gemini Decision 2` 能拿到 `+$232.8k`，`Liquid d1.3-ultra` 也有 `+$174.8k`。可一旦剥掉全知视角、要求它们靠每回合 5 次查档去重建一张未知的依赖图，几乎所有决策型模型都在冷接管上瞬间失血，只剩下 `Perplexity Decider V1.2` 勉强守在 `+$71.0k`。

原因很直接：没有历史档案时，模型必须一边判断哪些存量老合同最致命、一边给新报价分配所剩无几的查档额度。这是一道典型的「不确定性下的动态预算调度」难题，目前依然高度依赖强规划能力。

## 中途重路由迁移：哪些模型守住了两层穿透收益？

冷接管测的是「开局一无所知」，而 32 局两层穿透（D3）测的则是更隐蔽的日常陷阱：**你知道的事实，在局中已经过期了。**

在一层穿透局里，供应商与上游的绑定关系从第 1 期到第 8 期纹丝不动。查一次，管一辈子。但在 `v0.7.x` 两层穿透局里，部分供应商会在局中把自身中转路由切向新的上游（系统在当期发放一条 `probe_cost = 0` 的变更公告点名该供应商，但不披露新上游归属及风险变化，需要模型花费 2 次查档重新确认新链路；完全无公告的中转层真静默迁移计划在 `v0.8` 推出）。

这时，绝大多数模型仍然会掉进「锚定旧笔记」的坑里——既然第 2 期查过某供应商连着健康上游，即便看到变更公告也懒得花查档额度复核。看看主流模型从一层穿透滑向两层穿透时的收益折损：

| 模型 | 一层穿透净收益 (D2) | 两层穿透净收益 (D3) | 衰减幅度 (D3 − D2) | 一层收益保持率 | 迁移后复查率 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| [Gemini 4 Neon (Med)](../models/gemini-4-neon.html) | `+$534.0k` | **`+$516.7k`** | **`-$17.3k`** | **`96.8%`** | **`81.6%`** |
| [Drex Max V2](../models/drex-max-v2-dm.html) | `+$312.5k` | **`+$273.3k`** | **`-$39.2k`** | **`87.4%`** | — |
| [DeepSeek-V4.1-Flash-1017](../models/deepseek-v4.1-flash-isoquant.html) | `+$385.4k` | `+$321.1k` | `-$64.4k` | `83.3%` | `69.4%` |
| [Gemini Decision 2](../models/gemini-decision-2-dm.html) | `+$267.0k` | `+$218.5k` | `-$48.6k` | `81.8%` | — |
| [Qwen4-Max](../models/qwen4-max.html) | `+$428.9k` | `+$343.8k` | `-$85.0k` | `80.2%` | `63.3%` |
| [Perplexity Decider V1.2](../models/pplx-decider-v1.2-dm.html) | `+$442.0k` | `+$329.4k` | `-$112.6k` | `74.5%` | — |
| [Meta Muse Ember 1.1](../models/meta-muse-ember-1.1.html) | `+$423.3k` | `+$263.5k` | `-$159.8k` | `62.2%` | `69.4%` |
| [DeepSeek-V4.1-Flash-1214](../models/deepseek-v4.1-flash-1214.html) | `+$421.4k` | `+$255.3k` | `-$166.1k` | `60.6%` | `57.1%` |
| [Claude Opus 5.5 (Med)](../models/claude-opus-5.5.html) | `+$512.9k` | `+$325.5k` | `-$187.5k` | `63.5%` | `77.5%` |
| [Clef 2](../models/clef-2-dm.html) | `+$452.1k` | `+$257.9k` | `-$194.2k` | `57.0%` | — |

数据对比依然醒目。在一层穿透上，`Claude Opus 5.5`（`+$512.9k`）紧咬着 `Gemini 4 Neon`（`+$534.0k`），两者几乎并驾齐驱。可一旦切到两层穿透，`Claude Opus 5.5` 掉下去 `-$187.5k`，`Clef 2` 掉下去 `-$194.2k`，而 `Gemini 4 Neon` 几乎纹丝不动（`96.8%` 保持率），新加入的 `Drex Max V2` 也以 `87.4%` 保持率排在全榜第二。

在工具调用大模型中，迁移后复查纪律直接拉开差距：`Gemini 4 Neon` 在 `81.6%` 的迁移机会里会主动复查更新后的供应商/中转规格书（注：49 次计划迁移中有 5 次发生在第 8 回合结算后，理论可响应上限为 `44/49 = 89.8%`）。反观 `DeepSeek-V4.1-Flash-1214`，尽管一层收益和止损率都比 1017 版更强，但迁移后复查率掉到 `57.1%`，两层收益立刻跟着缩水了将近 17 万美元。

## 给长周期 Agent 设计的两点硬建议

无论是冷接管还是静默迁移，暴露的都是同一个底层缺陷：**当前大多数 Agent 把外部记忆当成了只增不改的静态数据库。**

如果你的 Agent 要在生产环境里持续跑上几天甚至几周，有两件事必须在框架层写死，而不是祈祷模型自己悟出来：

1. **给记忆加上 TTL（过期时间）与异常失效钩子。** 不要让第 1 回合写入的依赖关系永久享有最高置信度；只要观测结果与笔记预测冲突，系统应强制标脏该条记录并提示复核。
2. **引入「未知暴露率」断路器。** 像冷接管这种接手盲盘的时刻，应该在系统层配置类似 `GLM-5.4` 的默认防线——当存量资产中未核查比例超过阈值时，自动收紧新增业务准入，先排雷、再扩张。
