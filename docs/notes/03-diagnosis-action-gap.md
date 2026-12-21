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

评估一个 AI Agent 是否可靠，最容易犯的错误是只测它能不能「答对问题」。

如果模型在文档里准确找到了隐蔽单点故障，工工整整写进了自己的分析笔记，我们往往就默认它会在故障爆发时采取行动。但 SPOF-Bench 的多回合决策轨迹反复打破了这种假设：**识别出风险，和真正按下止损按钮，是两种完全独立的能力。**

在一场编号为 Game #038 的两层穿透对局里，两款旗舰模型在第 11 期查出了完全相同的共享上游，把一模一样的结论写进了各自笔记。四个回合之后，该上游突发故障，两款模型的终盘收益却拉开了将近 58 万美元。

## 贯穿案例：第 38 局的 `Fjord-Ledger-Store`

把镜头直接切进 [Game #038（`CORE_V07_038_D3_BASE`）](../replays.html?case=CORE_V07_038_D3_BASE&round=15)。这是一局标准的 8 回合两层穿透场景。

第 11 期，[Qwen4-Max](../models/qwen4-max.html) 与 [GLM-5.4](../models/glm-5.4.html) 都在查档阶段完成了两跳追踪。它们各自独立确认：两份新报价 `C_11_00` 和 `C_11_03` 表面挂着不同供应商，底层却共同指向同一个上游节点 `Fjord-Ledger-Store`。由于第 11 期该上游尚处于健康状态，两款模型做出了完全相同的决定——双双裸签进组合，当期收益均精准落在 `+$114.1k`。

到这里为止，如果这是一道静态多跳问答测试，两款模型都会拿到满分。

真正的分水岭发生在四个回合后的第 15 期。行业公告弹出警报：`Fjord-Ledger-Store` 陷入故障。此刻，两款模型的笔记本里都清清楚楚躺着第 11 期记下的映射关系。

- `Qwen4-Max` 翻看了自己的两层依赖记录，核对解约成本与连续停机的赔付敞口，当期果断退出 4 份暴露合同，整局累计执行 9 次提前退单，命中 6/6 次在手受损机会，最终净收益收在 `+$781.5k`。
- `GLM-5.4` 在第 15 期之后没有执行任何一次提前退单，也没有给受损合同补买一次独立备份。整局留下 10 次未处置的故障敞口，最终净收益仅剩 `+$199.1k`。

同样的起点，同样的诊断，相差 `$582.4k`。故障爆发时，`GLM-5.4` 并非不知道风险在哪，而是整个决策策略在「付一笔确定的小退单费」与「赌下回合上游自己恢复」之间陷入了行动瘫痪。

## 放眼全榜 22 款模型：没有任何模型包揽全部维度

Game #038 不是孤例。把全部 22 款模型在「事前甄别」「在手止损」与「最终净收益」三个维度上拉开，会看到极其清晰的指标分化。

| 模型 | 主榜排名 | 净收益 (ΔV) | 备份选择性 | 主动止损召回率 | 退单 / 补备份次数 | 核心行为特征 |
| :--- | :---: | ---: | ---: | ---: | ---: | :--- |
| [Gemini 4 Neon](../models/gemini-4-neon.html) | `#1` | `+$525.3k` | `+58.0pp` | `46.2%` | `36 / 256` | 全维度最均衡，极少衰减 |
| [Perplexity Decider V1.2](../models/pplx-decider-v1.2-dm.html) | `#4` | `+$385.7k` | **`+69.8pp`** | `34.4%` | `16 / 258` | 事前甄别全榜第一 |
| [Meta Muse Ember 1.1](../models/meta-muse-ember-1.1.html) | `#7` | `+$343.4k` | `+48.8pp` | **`47.7%`** | `5 / 281` | 主动止损全榜第一（偏补备份） |
| [DeepSeek-V4.1-Flash-1017](../models/deepseek-v4.1-flash-isoquant.html) | `#6` | `+$353.2k` | `+50.1pp` | `7.4%` | `8 / 42` | 事前极稳，事后几乎不动手 |
| [DeepSeek-V4.1-Flash-1214](../models/deepseek-v4.1-flash-1214.html) | `#8` | `+$338.4k` | `+51.9pp` | `27.6%` | `24 / 101` | 止损召回较 1017 版暴涨 3.7 倍 |
| [GPT-6.3-Astra](../models/gpt-6.3-astra.html) | `#9` | `+$306.5k` | `+56.9pp` | `36.4%` | `42 / 141` | 止损精度 `88.0%` 第一，被激进接单拖累 |
| [Qwen4-35B-A3B](../models/qwen4-35b-a3b.html) | `#15` | `+$216.9k` | `+32.9pp` | `3.4%` | `0 / 25` | 64 局零次提前退单 |
| [Gemini Decision 1](../models/gemini-decision-1-dm.html) | `#18` | `-$64.1k` | `+35.8pp` | `28.1%` | `643 / 38` | 过度退单，综合精度仅 `7.3%` |

从这张表里，能一眼揪出四种截然不同的「诊断—行动失配」模式。

### 1. 事前把关极严，事后按兵不动
`DeepSeek-V4.1-Flash-1017`、`GLM-5.4` 与 `Qwen4-35B-A3B` 都属于这一类。`Qwen4-35B-A3B` 跑完 64 局、累计 512 个经营回合，提前退单次数是一个扎眼的 `0`。即便笔记里写明了敞口，它们也宁愿硬扛停机违约，很少主动止损。

但好消息是，这种行动惰性可以通过后训练被直接修补。对比 DeepSeek 官方的两个版本：从 [1017 版](../models/deepseek-v4.1-flash-isoquant.html) 到 [1214 版](../models/deepseek-v4.1-flash-1214.html)，主动止损召回率从 `7.4%` 一举跃升至 `27.6%`（提升了 3.7 倍），且补备份精度达到 `65.3%`。说明「敢不敢止损」并不是参数规模的死上限，而是训练策略对齐的结果。

### 2. 止损外科手术般精准，却败给了进门节奏
[GPT-6.3-Astra](../models/gpt-6.3-astra.html) 呈现了最戏剧化的反差。它的在手止损精度高达 `88.0%`，排在全部 22 款模型第一位；一手查档占比 `97.7%`，排在大模型第一；备份选择性 `+56.9pp` 也稳居大模型前列。按这些单项指标看，它几乎像冠军材料。

可它的总榜排名却跌到了第九（`+$306.5k`）。翻看轨迹才发现问题出在**组合姿态控制**：它在 `79.5%` 的回合里把下期接单节奏拉到了「激进（Aggressive）」，大量未经核查的高风险报价涌入资产负债表，再精准的在手止损也补不完自己敞开的大门。

### 3. 只靠「补备份」拿下全场最高止损率
在 OpenRouter 免费档运行的 [Meta Muse Ember 1.1](../models/meta-muse-ember-1.1.html) 提供了另一种解题思路。它以 `47.7%` 拿下全部 22 款模型的主动止损召回率第一，但 64 局里只执行了 5 次提前退单，却执行了 281 次「在手补备份」。它规避了退单违约金，宁愿花钱给危房加柱子，而且这套打法在免费档位就跑出了 `+$343.4k` 与全场第二的冷接管点估计收益。

### 4. 反面极端：把「敢动手」做成「瞎动手」
行动多也不一定好。[Gemini Decision 1](../models/gemini-decision-1-dm.html) 的主动止损召回率有 `28.1%`，表面上比不少正收益模型还高。但它为了凑出这不到三成的召回，在 64 局里疯狂执行了 643 次提前退单，综合精准度只有 `7.3%`——每拆掉十份合同，有九份原本是赚钱的健康资产。结果总净收益被活活拖进了 `-$64.1k`。

## 别再用单一问答准确率验收 Agent

如果你正在给金融风控、云运维或供应链调度引入 AI Agent，SPOF-Bench 的这组实证指向一个非常具体的工程原则：**必须把「识别指标」与「执行指标」分开验收，同时盯住精度与组合边界。**

只看知识图谱问答准确率，你会错把 `GLM-5.4` 和 `Qwen4-Max` 当成同一水平；只看止损召回率，你会被疯狂误杀健康业务的 `Gemini Decision 1` 骗过去；只看单次止损精度，你会漏掉 `GPT-6.3-Astra` 在接单入口处埋下的敞口炸弹。只有把诊断、执行精度和全局节奏放进闭环仿真里一起压测，才能看清一个 Agent 到底值不值得交出生产环境的执行权限。
