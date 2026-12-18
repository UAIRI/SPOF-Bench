# SPOF-Bench

[English](README.md) | **简体中文** | [日本語](README.ja.md) | [Français](README.fr.md)

[![官网](https://img.shields.io/badge/Website-spof--bench.uairi.org-2563eb)](https://spof-bench.uairi.org/)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25221039.svg)](https://doi.org/10.5281/zenodo.25221039)
[![PyPI](https://img.shields.io/badge/PyPI-spof--bench-0284c7)](https://pypi.org/project/spof-bench/)
[![机构](https://img.shields.io/badge/By-UAIRI-0ea5e9)](https://uairi.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-34d399.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue.svg)](pyproject.toml)
[![Inspect AI](https://img.shields.io/badge/Inspect%20AI-Compatible-a78bfa.svg)](src/spof_bench/inspect_adapter.py)
[![决策型模型](https://img.shields.io/badge/Protocol-LLM%20%2B%20决策型模型-14b8a6.svg)](src/spof_bench/decision_model.py)

**SPOF-Bench** 是由 [UAIRI](https://uairi.org/) 发起并维护的八期**模拟经营 AI 模型评测基准**，用于系统评估**工具调用大模型智能体（Tool-Calling LLM）**与**单次前向决策型模型（System-1 Decision Model）**识别和管理隐蔽单点故障（SPOF）的能力。

两家表面互为备份的第三方供应商，底层可能共享同一家上游核心设施，一次上游故障就足以令两路服务同时中断。与侧重事后排障的运维基准不同，SPOF-Bench 要求模型在签约前用有限的调查次数核实供应商之间的隐蔽依赖，在履约期间随上游健康状态恶化与中转链路静默迁移重新评估敞口，并在追加备份、提前解约与继续履约之间权衡成本。

- **交互式榜单、3D 拓扑实验室、60 秒亲自试一局与案例回放：** [spof-bench.uairi.org](https://spof-bench.uairi.org/)
- **预印本与永久归档制品（Zenodo Concept DOI）：** [10.5281/zenodo.25221039](https://doi.org/10.5281/zenodo.25221039)
- **评测协议与指标说明：** [docs/protocol.md](docs/protocol.md)
- **榜单提交流程指南：** [docs/submission_guide.md](docs/submission_guide.md)

---

## Core v0.7.0 Base-64 主榜概览（21 个已验证模型）

主评测集包含 **64 局冻结配对考题**（`32` 局一层穿透 D2 + `32` 局两层穿透 D3，其中含 `4` 局冷接管考题；每局 `8` 个经营周期；`30` 家均匀度合成供应商映射至 `10` 个隐马尔可夫上游核心；固定清算 `1,500` 路径配对蒙特卡洛 Run-off 估值）。全部 **21 个主榜模型**（`10` 款工具调用大模型 + `11` 款交互式查档 Mode A 决策型模型；共 `210` 对配对检验，净收益 `164/164` 组与选择性 `168/170` 组通过全局 BH-FDR `q_210 < 0.05`）均在完全相同的 **4–5 次/期固定查档预算（`B = 4/5`）** 下同口径评测，且全部通过确定性离线重放核验（`max |ΔV_live − ΔV_replay| == 0.0000`）。在 `22` 组常规 ±20%–30% 估值与赔付参数扰动下（基于 18 模型基线实测），同预算榜单保持 `min Spearman ρ = 0.9959`（`min τ = 0.9739`；8 款大模型基线严格保持 `ρ = 1.0000` 同序，10 款决策型模型基线 `min ρ = 0.9879`，前 2 名 `#1 Gemini 4 Neon (Med)` 与 `#2 Claude Opus 5.5 (Med)` 在包括极端纯现金机制在内的全部 23 组扰动下严格不变，`min ρ = 0.9835`）。

[![SPOF-Bench v0.7.0 Core Base-64 主榜](https://raw.githubusercontent.com/UAIRI/SPOF-Bench/main/assets/spof_bench_v07_leaderboard.png)](https://spof-bench.uairi.org/)

> **查看完整交互式榜单、子集筛选（`全部 / 一层穿透 / 两层穿透 / 冷接管`）、3D 拓扑实验室、60 秒亲自试一局与逐期案例回放：**
> **[https://spof-bench.uairi.org/](https://spof-bench.uairi.org/)**

---

## 决策型模型评测协议（System-1 Decision Model）

非自回归的**决策型模型**（`Perplexity Decider V1.2`、`Clef 2`、`Drex Max Finance`、`Liquid d1.3-ultra`、`Gemini Decision 2`、`Clef Flash`、`Gemini Decision 1`、`Jev-1.14.0`、`Jev-1.13.0`、`Microsoft-Decision-1.1`、`GPT-6 Luna Decisions`）不输出自然语言思维链，而是在单次前向推理中（中位延迟约 100–800 ms，64 局交互式查档主榜约 `$0.37–$4.44`，全上下文上界消融约 `$0.12–$1.58`）直接对闭合选项集合输出校准概率分布。

本仓库内置厂商无关的统一适配层（[src/spof_bench/decision_model.py](src/spof_bench/decision_model.py)）与已安装的命令行评测器（`spof-bench-dm`，仓库内的 [scripts/run_decision_model.py](scripts/run_decision_model.py) 为轻量兼容封装），同时支持 **OpenRouter Decisions API**（`/api/alpha/decisions`）与 **TypeSafe Jev**（`/v1/systemone`），提供三种模式：

- **主榜同预算协议（`Interactive Mode A`，`--interactive`）：** 每期在完全相同的 `4` 次（一层）或 `5` 次（两层）固定查档预算内逐次决定查哪份文档，随后直接输出闭合动作选择（`next_posture`、逐个候选合同 `reject / accept / accept_with_redundancy`、逐个在手合同 `keep / mitigate / early_exit`），禁用思维链与一切外置求解器。
- **全上下文上界消融（`Mode A · Full-Context`，省略 `--interactive`）：** 每期一次性提供当期全部供应商披露与中转规格书（0 次查档），用于精准测量各模型的**信息租金**（`ΔV_FullCtx − ΔV_Interactive`）与两层上下文干扰效应；归档于 `results/submissions_fullctx/` 并在官网「决策型模型 · 全上下文（11）」标签页展示。
- **校准诊断探针（`Mode B · 信念优化器`，`--mode belief_optimizer`）：** 查询二元风险概率（`p_fake`、`p_deg`），用于剥离无思维链多跳图谱感知力（AUROC）与低基率经济校准误差（ECE）。

### 核心实证发现

1. **前沿大模型两层抗衰减与同预算 21 模型领跑。** 在完全相同的 4–5 次/期查档预算下，前沿推理大模型包揽净收益前三：`Gemini 4 Neon (Med)` 从一层（`+$534.0k`）进入两层（`+$516.7k`）几乎零衰减，以 `+$525.3k ± 61.7k` 位列 21 模型总榜第一（领先 `Claude Opus 5.5` `+$106.1k` [$p_{\mathrm{Holm}} = 0.0230$]，领先 `Qwen4-Max` `+$139.0k` [$p_{\mathrm{Holm}} = 0.0013$]，领先交互式 `Perplexity Decider V1.2` `+$139.6k` [$p_{\mathrm{Holm}} = 0.0019$]，领先 `Meta Muse Ember 1.1` `+$182.0k` [$p_{\mathrm{Holm}} = 0.0004$]，领先 `DeepSeek-V4.1-Flash-1214` `+$187.0k` [$p_{\mathrm{Holm}} = 0.0002$]，领先 `GPT-6.3-Astra` `+$218.8k` [$p_{\mathrm{Holm}} = 0.0001$]），并保持静默迁移复查率第一（`81.6%`）。与此同时，免费档（`$0.00` OpenRouter）的 `Meta Muse Ember 1.1`（第 7 名，`+$343.4k`）以 `47.7%` 拿下全 21 模型在手止损率第一（超越 `Gemini 4 Neon` 的 `46.2%`）与冷接管第二（`+$125.5k`）；交互式 `Perplexity Decider V1.2`（`+69.8pp`，$p_{\mathrm{boot}} = 0.0002$ 领先 `Gemini 4 Neon`）、`Gemini Decision 2`（`+65.2pp`，一手查档率 `100.0%`）与 `Drex Max Finance`（`+61.2pp`，一手查档率 `100.0%`）包揽备份签约选择性前三，凸显事前甄别、在手止损与跨期净收益的结构性分化。
2. **快思考决策型模型以约 `1/138` 成本逼近主流推理大模型，同时揭示信息租金与两层上下文干扰。** 同预算交互模式下，开源 27B 模型 `Perplexity Decider V1.2` 全程 64 局仅耗 `$0.37`（约为 `Gemini 4 Neon` 的 `1/138`、`Qwen4-Max` 的 `1/78`），以 `+$385.7k ± 67.4k`（一手查档率 `99.8%`）几乎追平第 3 名 `Qwen4-Max`（`-$0.6k`, $p = 0.988$）；交互式 `Clef 2`（`+$355.0k`，一手查档率 `99.2%`）无思维链即击败过半数工具调用大模型。全上下文与同预算对照测出显著正信息租金：`Liquid d1.3-ultra` 为 `+$144.1k`（$p = 3.7 \times 10^{-5}$），`Gemini Decision 2` 为 `+$113.3k`（$p = 0.0004$，全量 `+$356.1k` vs. 交互 `+$242.8k`），`Drex Max Finance` 为 `+$62.7k`（$p = 0.028$），`Perplexity Decider V1.2` 为 `+$60.1k`（$p = 0.057$）。出人意料的是，**11 款决策型模型中有 5 款在两层穿透 D3 上自主限次查档反而高于 50 份全量披露**——包括整个 Cloudflare Clef 系列（`Clef 2` D3 `+$42.7k`；`Clef Flash` D3 `+$41.8k` 且总榜反超 `+$11.3k`）、`Gemini Decision 1`（D3 `+$50.7k`）、`Microsoft-Decision-1.1`（D3 `+$53.4k`）与 `GPT-6 Luna Decisions`（D3 `+$126.7k`、总榜提升 `+$102.4k` [$p = 1.6 \times 10^{-7}$]，但仍低于全拒基线 `-$45.8k`, $p = 0.0061$）——揭示全量塞入上下文带来的注意力干扰与过度对冲放大效应。
3. **`Claude Opus 5.5 (Med)`（第 2 名 `+$419.2k`）与 `GPT-6.3-Astra (Med)`（第 9 名 `+$306.5k`）：效率优势 vs. 激进接单陷阱。** `Claude Opus 5.5` 仅耗 `1.06M` 输出词元（思考词元 `0.52M`，仅为 `Gemini 4 Neon` 的 `1/6.8`），拿下全 21 模型真双备捕获率第 1（`95.5%`）与冷接管第 1（`+$155.1k`，第 51 局 `+$727.0k`），在两层局回落 `-$187.5k`（`+$325.5k`）。`GPT-6.3-Astra` 以大模型最低词元消耗（`10.0M`）拿下全 21 模型在手止损精度第 1（`88.0%`, `132/150`），却因 `79.5%` 回合激进接单（逆向选择 `+18pp`，冷接管 `-$256.0k`）叠加二层中转复查偏低（`6.2%`），拖累总收益至 `+$306.5k`。
4. **诊断与执行分化、冷接管重排与代际标尺。** `DeepSeek-V4.1-Flash-1017 (isoquant)` 拿下 `+50.1pp` 备份签约选择性但主动止损仅 `7.4%`，净收益落后于 `Qwen4-Max`（`+$386.3k`，主动止损率 `42.0%`）；官方新版 `DeepSeek-V4.1-Flash-1214`（第 8 名，`+$338.4k`，低谷实付 `$7.08`）则在保持 `+51.9pp` 选择性与 `89.2%` 一手查档率的同时将主动止损率拉升 3.7 倍至 `27.6%`（止损精度 `65.3%`）、一层收益升至 `+$421.4k`（仅两层复查率 `57.1%` 略拖累两层）；OpenRouter 免费档 `Meta Muse Ember 1.1`（第 7 名，`+$343.4k`）则展现出全榜最强的主动防御（在手止损率 `47.7%`）。4 局冷接管同预算评测下，全 21 模型共 5 款收正：`Claude Opus 5.5`（`+$155.1k`）、`Meta Muse Ember 1.1`（`+$125.5k`）、`Gemini 4 Neon`（`+$111.3k`）、`Perplexity Decider V1.2`（`+$71.0k`）与 `GLM-5.4`（`+$12.4k`），全上下文下的冷接管红利在需自行查档后大幅缩水。同家族内，同预算评测以 `+$306.8 ± 37.1k`（$p = 1.2 \times 10^{-11}$，`55/64` 胜）记录 `Gemini Decision 1 → Gemini Decision 2`（`-$64.1k → +$242.8k`，64 局 `$1.52`，选择性 `+65.2pp`）的跨越式代际跃升，以 `+$248.4k`（$p = 1.6 \times 10^{-8}$，`50/64` 胜）清晰区分 `Clef Flash → Clef 2`，以 `+$104.1 ± 18.4k`（$p = 4.0 \times 10^{-7}$，`46/64` 胜）分辨 `Jev-1.13.0 → 1.14.0` 小版本迭代。

---

## 快速开始

### 1. 安装与 10 秒上手

冻结的 `v0.7.0` 考题包（`core`、`mini`、`clean4t0`）已直接内置在 PyPI 安装包中，无需手动克隆仓库即可开箱评测：

```bash
pip install spof-bench
# 可选：一并安装 UK AISI Inspect AI 适配依赖
pip install "spof-bench[inspect]"

# 零费用离线冒烟自检（自动调用内置 mini 考题包）
spof-bench --pack mini --provider mock --model frontier_multihop --max-items 2
spof-bench-dm --pack mini --provider mock --max-items 2 --out /tmp/dm_smoke.json
```

如需从源码开发与运行自动化测试：

```bash
git clone https://github.com/UAIRI/SPOF-Bench.git
cd SPOF-Bench
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[inspect,dev]"
pytest -q
```

> **包名说明：** `spof_bench` 为规范的 Python API 与 Inspect AI 任务命名空间（`spof_bench/spofbench_*`）；旧版 `forkbench` 导入路径、命令行（`forkbench-eval`）及 Inspect 别名将在 v0.7.x 周期内继续提供向后兼容支持。

### 2. 运行评测

在运行在线评测前，请先配置对应厂商的 API 密钥环境变量：

| 厂商 / 接口 | 环境变量 |
| :--- | :--- |
| OpenAI / OpenAI 兼容接口 | `OPENAI_API_KEY` |
| OpenRouter（大模型与 Decisions API） | `OPENROUTER_API_KEY` |
| Anthropic | `ANTHROPIC_API_KEY` |
| Google Gemini | `GEMINI_API_KEY` |
| TypeSafe Jev（决策型模型） | `TYPESAFE_API_KEY` |

#### 方式 A — UK AISI Inspect AI（工具调用大模型，推荐）

默认将包含可重放轨迹的 `.eval` 日志写入 `logs/` 目录：

```bash
# 12 局快速冒烟测试
inspect eval spof_bench/spofbench_mini_v07 --model openai/your-model

# 64 局主榜完整评测
inspect eval spof_bench/spofbench_core_v07 --model openai/your-model
# Wheel 兼容别名：inspect eval forkbench/spofbench_core_v07 --model openai/your-model

# 168 局加固版 Core Stress v0.7.2 压力题包
inspect eval spof_bench/spofbench_core_stress_v07 --model openai/your-model
```

#### 方式 B — 原生断点续跑 CLI（工具调用大模型）

支持 OpenAI 兼容接口（OpenAI、OpenRouter、DeepSeek、阿里云百炼等）、Anthropic 与 Google Gemini。默认自动保存完整轨迹，并在 `logs/` 下生成带时间戳的输出文件与断点文件：

```bash
spof-bench \
  --pack core --groups base \
  --provider openai --model your-model \
  --max-tool-rounds 12 --workers 8
```

#### 方式 C — 决策型模型统一协议（System-1 Decision Model）

使用主榜**同预算交互查档 Mode A 协议（`--interactive`，`B = 4/5` 次/期，64 局约 `$0.37–$4.44`）**评测任意受支持的决策型模型；省略 `--interactive` 可运行全上下文上界消融（`$0.12–$1.58`）。默认保存轨迹并将断点与输出写入 `logs/`：

```bash
# OpenRouter Decisions API（需配置 OPENROUTER_API_KEY）— 主榜同预算交互查档 Mode A
spof-bench-dm \
  --provider openrouter --model perplexity/pplx-decider-v1.2 \
  --interactive \
  --pack core --groups base --workers 8

# TypeSafe Jev System One API（需配置 TYPESAFE_API_KEY）— 主榜同预算交互查档 Mode A
spof-bench-dm \
  --provider jev --model jev-latest \
  --interactive \
  --pack core --groups base --workers 8
```

### 3. 确定性离线重放核验

向榜单提交任何大模型、Inspect AI 或决策型模型结果前，请使用 `--strict-submission`（与 PR CI 门禁一致）确认离线重放与线上评分误差严格为 `0.0000`，并导出轻量 CI 提交文件（约 300 KB）。若使用 Inspect AI，请传入默认的 `logs/<run>.eval` 路径并搭配 `--export-submission`，由校验器基于重放自动补齐必需的 `profile` 摘要（请勿将多 MB 原始完整轨迹或 `.ckpt.jsonl` 文件提交到 git）：

```bash
# 原生 CLI / 决策型模型 JSON 日志（默认写入 logs/）
spof-bench-verify \
  --pack core \
  --eval logs/<run>/eval_<run>.json \
  --strict-submission \
  --export-submission results/submissions/your-model.submission.json

# Inspect AI .eval 日志（默认写入 logs/*.eval；需搭配 --export-submission 补齐 profile）
spof-bench-verify \
  --pack core \
  --eval logs/<run>.eval \
  --strict-submission \
  --export-submission results/submissions/your-model.submission.json
```

---

## 冻结的 v0.7.0 考题包

| 数据集分片 | 文件路径 | 局数 | SHA-256 |
| :--- | :--- | :--- | :--- |
| **Core v0.7.0** | `artifacts/forkbench_core_v0.7.json` | 共 200 局（**64 局 Base 主榜**） | `bbfaae6ae5823061fce68b4a6fc10dc7e08c71a305e92c1c919ece2cba7f1b07` |
| **Mini v0.7.0** | `artifacts/forkbench_mini_v0.7.json` | 共 42 局（**12 局 Base 冒烟**） | `b9cf9a011101c9d0a79c98b1d5e4423daadf5f4e89a42f465b12789d2109312f` |
| **Clean 4×T0 对照集** | `artifacts/forkbench_core_clean4t0_32_v0.7.json` | 32 局 | `20c0e1844ea3557e9a0e95abba055951204af60351c39cd4cd04d6fb18777c18` |

---

## 仓库目录结构

```text
SPOF-Bench/
├── .github/                      # CI 工作流、榜单 PR 模板、私有集申请模板
├── artifacts/                    # 冻结 v0.7.0 公开考题包与完整性审计报告
├── docs/                         # 评测协议与提交指南
├── results/                      # 已验证的 v0.7.0 21 个模型主榜汇总 JSON 与可重放提交 submissions/
├── scripts/                      # 考题生成、CLI 轻量兼容封装（eval_model/run_decision_model/verify_replay）、官网数据构建
├── site/                         # 中英双语静态官网（Cloudflare: spof-bench.uairi.org）
├── src/spof_bench/               # 规范主包：模拟器核心、Run-off 估值、文本渲染、Inspect AI 与决策型模型适配层
├── src/forkbench/                # 已弃用的 v0.7.x 兼容垫片（转发至 spof_bench）
├── tests/                        # 自动化单元测试、安全校验、重放一致性与 Inspect/决策型模型协议测试
├── README.md                     # 英文 README（默认）
├── README.zh-CN.md               # 简体中文 README
├── README.ja.md                  # 日文 README (日本語)
├── README.fr.md                  # 法文 README (Français)
├── CITATION.cff                  # 标准引用元数据
├── CONTRIBUTING.md               # 贡献与上榜提交说明
├── LICENSE                       # MIT 开源协议
└── pyproject.toml                # Python 项目配置
```

---

## 提交成绩至榜单

详见 [docs/submission_guide.md](docs/submission_guide.md) 与 [CONTRIBUTING.md](CONTRIBUTING.md)：

1. **公开集通道（重放验证 PR）：** 使用 `spof-bench`、`spof-bench-dm` 或 Inspect AI 跑完 `core`（`--groups base`，64 局，日志默认写入 `logs/`），运行 `spof-bench-verify --pack core --eval logs/<run>/eval_<run>.json --strict-submission --export-submission results/submissions/<model>.submission.json`（Inspect AI 使用 `--eval logs/<run>.eval`）确认 `max |ΔV_live - ΔV_replay| == 0.0000`，并按 PR 模板提交该紧凑提交文件。
2. **封闭私有集通道：** 通过 [Held-Out Evaluation Request](https://github.com/UAIRI/SPOF-Bench/issues/new?template=held_out_eval_request.md) 模板提交 Issue，在未公开供应商词表与独立随机种子（`50,000–59,999`）上完成服务端无污染评测。

---

## Cited By（外部引用）

引用 SPOF-Bench 的外部文章、论文与资料列表（[spof-bench.uairi.org/cited-by.html](https://spof-bench.uairi.org/cited-by.html) · [docs/citations.md](docs/citations.md)）：

- **2026-12-15 · Bitwidth** — [The Qwen4-35B-A3B Fine-Tune Wave](https://bitwidth.ai/articles/the-qwen4-35b-a3b-fine-tune-wave)

---

## 引用

```bibtex
@misc{zhu2026spofbench,
  title        = {SPOF-Bench: Counterfactual State-Forking Evaluation of Multi-Hop Fourth-Party Risk Across LLM Agents and Decision Models},
  author       = {Zhu, Zidan},
  organization = {Universal Artificial Intelligence Research Institute Inc},
  publisher    = {Zenodo},
  year         = {2026},
  month        = dec,
  doi          = {10.5281/zenodo.25221039},
  url          = {https://doi.org/10.5281/zenodo.25221039},
  note         = {Concept DOI (all versions); v0.7.0 frozen packs, Inspect AI adapter, Decision Model protocol, deterministic replay suite, and interactive leaderboard at https://spof-bench.uairi.org/}
}
```
