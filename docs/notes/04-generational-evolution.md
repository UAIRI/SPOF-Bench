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

每逢新模型发布，官方博客总会甩出一张柱状图：新版本总分高出旧版本几个百分点。但单一总分几乎没有解释力。新模型到底是查得更准了、少犯低级错误了，还是仅仅换了一套更激进的风险偏好？

因为 SPOF-Bench 对所有模型冻结了完全相同的 64 局存档与随机种子，我们可以把同一家族的上下代模型直接配对做减法，不仅能算出精确的 64 局胜负盘，还能把总分差拆回具体的行为改动。

拆完榜单里 7 组完整的同系迭代样本后，我们发现了一个非常有意思的事实：**同样是「新一代涨分」，每家模型修好的底层毛病完全不同。**

## 七组同系迭代全景对照

下表汇总了 SPOF-Bench 中 7 组同家族模型的配对检验结果（所有差值均为「新版减去旧版」，基于完全一致的 64 局同种子样本，同时给出原始配对 `p_raw` 与全榜 231 对校正的 `p_Holm_all`）。

| 迭代组合（旧版 → 新版） | 配对净收益差 | 64 局胜负 | 显著性 (`p_raw` / `p_Holm_all`) | 备份选择性变化 | 迭代真正修好的核心短板 |
| :--- | ---: | :---: | ---: | ---: | :--- |
| [Gemini Decision 1](../models/gemini-decision-1-dm.html) → [Decision 2](../models/gemini-decision-2-dm.html) | **`+$306.8k`** | `55–9` | `< 0.0001` / `< 0.0001` | `+35.8pp → +65.2pp` | 砍掉 84% 误杀退单 + 拉满一手查档与选择性 |
| [Clef Flash](../models/clef-flash-dm.html) → [Clef 2](../models/clef-2-dm.html) | **`+$248.4k`** | `50–14` | `< 0.0001` / `< 0.0001` | `+35.9pp → +36.0pp` | 选择性原地踏步，但止损精度翻了近五倍 |
| [Qwen-Max (非推理)](../models/qwen-max.html) → [Qwen4-35B-A3B](../models/qwen4-35b-a3b.html) | **`+$237.7k`** | `50–14` | `0.000001` / `0.00008` | `+41.2pp → +32.9pp` | 戒掉二手点评与乱买备份，建立一手查档纪律 |
| [Qwen4-35B-A3B](../models/qwen4-35b-a3b.html) → [Qwen4-Max](../models/qwen4-max.html) | **`+$169.5k`** | `45–19` | `0.000024` / `0.0013` | `+32.9pp → +48.2pp` | 从零退单进化到 42% 主动止损 |
| [Jev-1.13.0](../models/jev-1.13.0-dm.html) → [Jev-1.14.0](../models/jev-1.14.0-dm.html) | **`+$104.1k`** | `46–18` | `< 0.0001` / `< 0.0001` | `+1.7pp → +7.1pp` | 仅 0.01 小版本迭代，显著放宽过度拒签 |
| [Drex Max Finance](../models/drex-max-finance-dm.html) → [Drex Max V2](../models/drex-max-v2-dm.html) | `+$43.5k` | `38–26` | `0.078` / `1.000` (NS) | `+61.2pp → +66.1pp` | 两层穿透显著跃升 `+$82.4k`，总分点估计上升但全量未达 `p<0.05` |
| [DeepSeek-1017](../models/deepseek-v4.1-flash-isoquant.html) → [1214](../models/deepseek-v4.1-flash-1214.html) | `-$14.9k` | `32–32` | `0.702` / `1.000` (NS) | `+50.1pp → +51.9pp` | 总分打平，但内部换成了高止损、低复查策略 |

把这几组数字逐个放到显微镜下，就能看到五种截然不同的模型演化路径。

## 样本一：Gemini Decision 1 → 2，从「惊弓之鸟」到精准风控

榜单上跨度最大的一次换代来自 Google 的决策模型。[Gemini Decision 2](../models/gemini-decision-2-dm.html) 比一代净涨 `+$306.8k`，64 局里赢下了整整 55 局（`t = +8.26`），花费仅 `$1.52`。

一代模型 `Gemini Decision 1` 的死穴非常明确：它在 64 局里盲目触发了 643 次提前退单，命中真实故障的精准度低到 `7.3%`，白白交掉了巨额解约费。到了二代，模型彻底戒掉了恐慌操作：提前退单砍到 102 次，动作精准度翻了四倍至 `29.8%`；同时把 `100.0%` 的查档额度全部投向一手文档，备份签约选择性猛增 `29.4` 个百分点至 `+65.2pp`，位列全部 22 款模型第三位（紧随 `Perplexity Decider V1.2` 与 `Drex Max V2`）。

有意思的是，二代模型并没有变得激进——它在超过九成的回合里依然采取保守接单，因此总净收益暂时停在 `+$242.8k`。一旦在全量对照模式下给足视野，它的收益立刻跃升至 `+$356.1k`，64 局里 62 局赢过一代。这是一次非常扎实的底层能力重建。

## 样本二：Clef Flash → Clef 2，选择性几乎没变，钱是从哪多赚出来的？

Cloudflare 的 [Clef 2](../models/clef-2-dm.html) 在社区引发了不少关注（例如 Bitwidth 在分析 Qwen4-35B-A3B 微调生态时就引用了它与 Qwen4-35B-A3B、Clef Flash 的对比数据）。在 SPOF-Bench 里，`Clef 2` 比前代 `Clef Flash` 多赚了 `+$248.4k`（50 胜 14 负），同时领先开源 MoE 模型 [Qwen4-35B-A3B](../models/qwen4-35b-a3b.html) 达 `+$138.1k`（45 胜 19 负，`p_raw = 0.00017`，`p_Holm_family = 0.0087`，`p_Holm_all = 0.017`）。

但拆开 `Clef Flash` 到 `Clef 2` 的明细，你会看到一个极具迷惑性的数字：两者的备份签约选择性几乎一模一样——前代是 `+35.9pp`，新一代是 `+36.0pp`，只差了 `0.1` 个百分点。

既然事前识别假备份的水平没变，多出来的将近 25 万美元从哪来？答案藏在**无谓损耗的清除**里。`Clef Flash` 在 64 局里给存量合同乱买了 392 次付费备份，真正打在故障敞口上的精度只有 `12.4%`，大部分利润都被无效保费吃掉了；而 `Clef 2` 把在手补备份压减到 15 次、提前退单精准化到 92 次，动作精度飙升近五倍至 `58.9%`，一手文档查档占比也从 `85.8%` 提升至 `99.2%`。少做蠢事，比多猜对一道题赚得多得多。

## 样本三：Qwen 三级跳，拆解「推理范式」与「参数规模」各自贡献了什么

Alibaba Qwen 系列在榜单里恰好凑齐了三个阶梯：非推理的 [Qwen-Max](../models/qwen-max.html)、紧凑推理 MoE [Qwen4-35B-A3B](../models/qwen4-35b-a3b.html)，以及旗舰推理 [Qwen4-Max](../models/qwen4-max.html)。这让我们可以把「加入推理链」和「扩大参数规模」拆开算账。

第一级跳（非推理 → 紧凑推理 MoE）贡献了 `+$237.7k`（50 胜 14 负）。这里最核心的变化不是「更聪明」，而是**停止乱花查档预算和乱买保险**。非推理的 `Qwen-Max` 只有 `13.0%` 的查档投向一手文档，大量时间浪费在二手分析师点评和无效编号上；在 [Game #025](../replays.html?case=CORE_V07_025_D2_BASE&round=6) 里，它甚至一份供应商清单都没看，就在第 6 期一口气给 10 份健康合同买了付费备份，单局比七款推理模型少赚了一百一十多万美元。换成紧凑推理的 `Qwen4-35B-A3B` 后，一手查档占比立刻跳到 `77.9%`，彻底止住了盲目保费失血。

第二级跳（紧凑推理 MoE → 旗舰推理）再贡献 `+$169.5k`（45 胜 19 负）。这一步补齐的是**主动止损能力**：`Qwen4-35B-A3B` 全程 0 次退单（止损召回率 `3.4%`），而旗舰 `Qwen4-Max` 把一手查档推到 `93.0%`，并执行了 76 次退单与 186 次补备份，将主动止损召回率一口气拉到了 `42.0%`。

## 样本四：DeepSeek-V4.1-Flash 1017 → 1214，总分打成 32 平的「隐形大改」

最容易被传统榜单掩盖的迭代，是 [DeepSeek-V4.1-Flash-1017](../models/deepseek-v4.1-flash-isoquant.html) 与官方 [1214 版](../models/deepseek-v4.1-flash-1214.html)。

如果只看总榜净收益，两者分别是 `+$353.2k` 和 `+$338.4k`，差值 `-$14.9k` 完全不显著（`p = 0.702`），64 局胜负恰好是 `32 胜 32 负`。看一眼总榜，大多数人会以为这只是个微调补丁。

但剖开子指标后，这根本是两套性格截然不同的策略。1214 版在一层穿透上进步了 `+$36.0k`（`+$421.4k` vs `+$385.4k`），一手文档查档率升至 `89.2%`，最关键的是主动止损召回率从 `7.4%` 飙升至 `27.6%`（足足翻了 3.7 倍），且运行成本仅 `$7.08`。可与此同时，它在两层静默迁移后的复查率却从 `69.4%` 掉到了 `57.1%`，导致两层穿透回落了 `-$65.8k`，恰好把一层和止损上多赚的钱全抵消了。没有过程诊断指标，这种一升一降的回归在总分上根本看不见。

## 样本五：Jev-1.13.0 → 1.14.0，检验基准能不能分辨「0.01 小版本」

很多 Agent 基准噪声太大，只有隔代大模型才能测出显著差异。TypeSafe 的两个相邻小版本 [Jev-1.13.0](../models/jev-1.13.0-dm.html) 和 [Jev-1.14.0](../models/jev-1.14.0-dm.html) 检验了 SPOF-Bench 的分辨率。

两者都还在亏损区间，且参数体系相同，但同局配对检验干净利落地测出了 `+$104.1k ± 18.4k` 的进步（`t = +5.66`，`p < 10^-6`，46 胜 18 负）。原因一目了然：`1.13.0` 过于僵硬，真双备签约率只有 `6.7%`，几乎把所有好坏合同全拒之门外；`1.14.0` 把真双备签约率提升到 `16.6%`，开始在低风险单上正常赚取保费。哪怕是尚未跨过盈亏线的小版本迭代，同种子配对设计也能把它的改进幅度精确量化出来。
