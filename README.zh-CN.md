# SPOF-Bench

[English](README.md) | **简体中文** | [日本語](README.ja.md) | [Français](README.fr.md)

[![官网](https://img.shields.io/badge/Website-spof--bench.uairi.org-2563eb)](https://spof-bench.uairi.org/)
[![PyPI](https://img.shields.io/badge/PyPI-spof--bench-0284c7)](https://pypi.org/project/spof-bench/)
[![机构](https://img.shields.io/badge/By-UAIRI-0ea5e9)](https://uairi.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-34d399.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue.svg)](pyproject.toml)
[![Inspect AI](https://img.shields.io/badge/Inspect%20AI-Compatible-a78bfa.svg)](src/spof_bench/inspect_adapter.py)
[![决策型模型](https://img.shields.io/badge/Protocol-LLM%20%2B%20决策型模型-14b8a6.svg)](src/spof_bench/decision_model.py)

**SPOF-Bench** 是由 [UAIRI](https://uairi.org/) 发起并维护的八期**模拟经营 AI 模型评测基准**，用于系统评估**工具调用大模型智能体（Tool-Calling LLM）**与**单次前向决策型模型（System-1 Decision Model）**识别和管理隐蔽单点故障（SPOF）的能力。

两家表面互为备份的第三方供应商，底层可能共享同一家上游核心设施，一次上游故障就足以令两路服务同时中断。与侧重事后排障的运维基准不同，SPOF-Bench 要求模型在签约前用有限的调查次数核实供应商之间的隐蔽依赖，在履约期间随上游健康状态恶化与中转链路静默迁移重新评估敞口，并在追加备份、提前解约与继续履约之间权衡成本。

- **交互式榜单、3D 拓扑实验室、60 秒亲自试一局与案例回放：** [spof-bench.uairi.org](https://spof-bench.uairi.org/)
- **评测协议与指标说明：** [docs/protocol.md](docs/protocol.md)
- **榜单提交流程指南：** [docs/submission_guide.md](docs/submission_guide.md)

---

## Core v0.7.0 Base-64 主榜概览（18 个已验证模型）

主评测集包含 **64 局冻结配对考题**（`32` 局一层穿透 D2 + `32` 局两层穿透 D3，其中含 `4` 局冷接管考题；每局 `8` 个经营周期；`30` 家均匀度合成供应商映射至 `10` 个隐马尔可夫上游核心；固定清算 `1,500` 路径配对蒙特卡洛 Run-off 估值）。所有上榜模型均通过确定性离线重放核验（`max |ΔV_live − ΔV_replay| == 0.0000`）。在全部 `22` 组常规 ±20%–30% 估值与赔付参数扰动下，18 模型榜单保持 `min Spearman ρ = 0.9856`（`min τ = 0.9346`；8 款工具调用大模型严格保持 `ρ = 1.0000` 同序，前 3 名 `#1 Gemini 4 Neon (Med)`、`#2 Perplexity Decider V1.2` 与 `#3 Claude Opus 5.5 (Med)` 在全部 22 组扰动下严格不变；计入极端纯现金机制后共 `12/23` 组保持完整 18 模型同序，`min ρ = 0.9422`）。

[![SPOF-Bench v0.7.0 Core Base-64 主榜](https://raw.githubusercontent.com/UAIRI/SPOF-Bench/main/assets/spof_bench_v07_leaderboard.png)](https://spof-bench.uairi.org/)

> **查看完整交互式榜单、子集筛选（`全部 / 一层穿透 / 两层穿透 / 冷接管`）、3D 拓扑实验室、60 秒亲自试一局与逐期案例回放：**
> **[https://spof-bench.uairi.org/](https://spof-bench.uairi.org/)**

---

## 决策型模型评测协议（System-1 Decision Model）

非自回归的**决策型模型**（`Perplexity Decider V1.2`、`Liquid d1.3-ultra`、`Clef 2`、`Drex Max Finance`、`Clef Flash`、`Gemini Decision 1`、`Jev-1.14.0`、`Jev-1.13.0`、`Microsoft-Decision-1.1`、`GPT-6 Luna Decisions`）不输出自然语言思维链，而是在单次前向推理中（中位延迟约 100–800 ms，跑满 64 局约 `$0.12–$1.58`）直接对闭合选项集合输出校准概率分布。

本仓库内置厂商无关的统一适配层（[src/spof_bench/decision_model.py](src/spof_bench/decision_model.py)）与已安装的命令行评测器（`spof-bench-dm`，仓库内的 [scripts/run_decision_model.py](scripts/run_decision_model.py) 为轻量兼容封装），同时支持 **OpenRouter Decisions API**（`/api/alpha/decisions`）与 **TypeSafe Jev**（`/v1/systemone`），提供两种模式：

- **官方榜单协议（`Mode A · 全量披露闭合决策`，默认）：** 每期一次性提供当前状态与当期全部供应商披露及中转规格书，模型直接输出闭合动作选择（`next_posture`、逐个候选合同 `reject / accept / accept_with_redundancy`、逐个在手合同 `keep / mitigate / early_exit`），禁用一切外置求解器与手工规则。
- **校准诊断探针（`Mode B · 信念优化器`，`--mode belief_optimizer`）：** 查询二元风险概率（`p_fake`、`p_deg`），用于剥离无思维链多跳图谱感知力（AUROC）与低基率经济校准误差（ECE）。

### 核心实证发现

1. **前沿大模型两层抗衰减与 18 模型总榜领跑。** 三大西方前沿大模型在工具调用大模型事前备份签约选择性上统计学并列首位（`Gemini 4 Neon +58.0pp`、`GPT-6.3-Astra +56.9pp`、`Claude Opus 5.5 +56.7pp`，两两 $p \ge 0.60$），但在净收益上拉开 `$218.8k` 差距（$p_{\mathrm{Holm}} = 0.0001$）。即便在每期 4–5 次固定查档预算下，`Gemini 4 Neon (Med)` 从一层（`+$534.0k`）进入两层（`+$516.7k`）仍几乎零衰减，以 `+$525.3k ± 61.7k` 位列 18 模型总榜第一（领先全上下文 `Perplexity Decider V1.2` `+$79.5k` [$p = 0.0222$]，领先 `Claude Opus 5.5` `+$106.1k` [$p_{\mathrm{Holm}} = 0.0230$]，领先 `Qwen4-Max` `+$139.0k` [$p_{\mathrm{Holm}} = 0.0013$]），并在 8 款工具调用大模型中领先在手止损率（`46.2%`）与静默迁移复查率（`81.6%`）。
2. **`Claude Opus 5.5 (Med)`（第 3 名 `+$419.2k`）与 `GPT-6.3-Astra (Med)`（第 9 名 `+$306.5k`）：效率优势 vs. 激进接单陷阱。** `Claude Opus 5.5` 仅耗 `1.06M` 输出词元（思考词元 `0.52M`，仅为 `Gemini 4 Neon` 的 `1/6.8`），拿下全 18 模型真双备捕获率第 1（`95.5%`）与工具调用大模型冷接管第 1（`+$155.1k`，第 51 局 `+$727.0k`），但在两层穿透局回落 `-$187.5k`（`+$325.5k`）。`GPT-6.3-Astra` 以大模型最低词元消耗（`10.0M`）拿下全 18 模型在手止损精度第 1（`88.0%`, `132/150`）与工具调用大模型一手查档率（`97.7%`）、安全单备捕获率（`80.6%`）第 1，却因 `79.5%` 回合激进接单（逆向选择 `+18pp`，冷接管 `-$256.0k`）叠加二层中转复查偏低（`6.2%`），拖累总收益至 `+$306.5k`。
3. **10 款 System-1 决策型模型呈现 `$845.4k` 巨大分化（`+$445.8k` 至 `-$399.6k`）。** 在全量披露上下文下，开源 27B 模型 `Perplexity Decider V1.2` 全程 64 局仅耗 `$0.12`（比 `Gemini 4 Neon` 低 `425×`），以 `+$445.8k ± 58.6k` 拿下总榜第 2，并包揽全 18 模型备份签约选择性（`+83.8pp`）、冷接管（`+$285.0k`）与安全单备捕获率（`84.9%`）三项第 1，两层穿透仍稳守 `+$416.6k`。`Liquid d1.3-ultra`（`+$388.5k`，`$0.26`）拿下总榜第 4、冷接管第 2（`+$174.8k`）且两层衰减仅 `-$30.7k`；金融精调 `Drex Max Finance`（`+$312.1k`，`$0.33`）以 `+80.8pp` 拿下选择性第 2（假备份裸签率仅 `7.0%`）并实现正冷接管（`+$88.3k`）。相比之下，`Clef 2`（`+$382.0k`，`$1.58`）虽以 `+$548.9k` 夺得一层第 1（止损精度 `76.9%`），但在两层局暴跌 `-$333.7k`；而通用旗舰厂商的决策分支则因极端厌恶风险崩盘：`Gemini Decision 1`（`-$40.9k`，`$0.47`，93.2% 最高召回但 609 次退单精度仅 9.9%）落后同门 `Gemini 4 Neon` 达 `-$566.3k`（$p < 10^{-10}$），`GPT-6 Luna Decisions`（`-$399.6k`，`$0.38`，拒单率 97.5%、止损精度 7.2%）甚至低于全拒基线 `-$148.1k`。
4. **诊断与执行分化、冷接管重排与代际标尺。** `DeepSeek-V4.1-Flash-1017 (isoquant)` 拿下 `+50.1pp` 备份签约选择性但主动止损仅 `7.4%`，净收益落后于 `Qwen4-Max`（`+$386.3k`，主动止损率 `42.0%`）。第 38 局中，`Qwen4-Max` 与 `GLM-5.4` 第 11 期均查清 `Fjord-Ledger-Store`，但第 15 期故障后前者退单收于 `+$781.5k`，后者零干预收于 `+$199.1k`。4 局冷接管中，全 18 模型共有 6 款收正：`Perplexity Decider V1.2`（`+$285.0k`）、`Liquid d1.3-ultra`（`+$174.8k`）、`Claude Opus 5.5`（`+$155.1k`）、`Gemini 4 Neon`（`+$111.3k`）、`Drex Max Finance`（`+$88.3k`）与 `GLM-5.4`（`+$12.4k`）。同家族内，该基准以 `+$286.7k`（$p = 9.4 \times 10^{-9}$）清晰区分 `Clef Flash → Clef 2`，并以 `+$115.5 ± 20.2k`（$p = 3.2 \times 10^{-7}$，`49/64` 胜）分辨 `Jev-1.13.0 → 1.14.0` 小版本迭代。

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

```bash
# 12 局快速冒烟测试
inspect eval spof_bench/spofbench_mini_v07 --model openai/your-model

# 64 局主榜完整评测（默认保存可重放轨迹）
inspect eval spof_bench/spofbench_core_v07 --model openai/your-model
# Wheel 兼容别名：inspect eval forkbench/spofbench_core_v07 --model openai/your-model
```

#### 方式 B — 原生断点续跑 CLI（工具调用大模型）

支持 OpenAI 兼容接口（OpenAI、OpenRouter、DeepSeek、阿里云百炼等）、Anthropic 与 Google Gemini：

```bash
export OPENAI_API_KEY="sk-..."   # 或 OPENROUTER_API_KEY / ANTHROPIC_API_KEY / GEMINI_API_KEY
spof-bench \
  --pack core --groups base \
  --provider openai --model your-model \
  --max-tool-rounds 12 --workers 8 \
  --checkpoint ckpt_core_base64.jsonl \
  --save-transcripts --out eval_out.json
```

#### 方式 C — 决策型模型统一协议（System-1 Decision Model）

使用官方默认 **Mode A 全量披露闭合决策协议** 评测任意受支持的决策型模型（64 局全量约 `$0.12–$1.58`）：

```bash
# OpenRouter Decisions API（例如 perplexity/pplx-decider-v1.2, liquid/d1.3-ultra, cloudflare/clef-2, nace-ai/drex-max-finance）
export OPENROUTER_API_KEY="sk-or-..."
spof-bench-dm \
  --provider openrouter --model perplexity/pplx-decider-v1.2 \
  --pack core --groups base --workers 8 \
  --checkpoint ckpt_pplx12.jsonl --save-transcripts --out eval_pplx12_core_base64.json

# TypeSafe Jev System One API（例如 jev-latest, jev-1.13.0）
export TYPESAFE_API_KEY="..."
spof-bench-dm \
  --provider jev --model jev-latest \
  --pack core --groups base --workers 8 \
  --checkpoint ckpt_jev.jsonl --save-transcripts --out eval_jev_core_base64.json
```

### 3. 确定性离线重放核验

向榜单提交任何大模型或决策型模型结果前，请确认离线重放与线上评分误差严格为 `0.0000`，并导出轻量 CI 提交文件（请勿将多 MB 原始完整轨迹或 `.ckpt.jsonl` 文件提交到 git）：

```bash
spof-bench-verify \
  --pack core \
  --eval eval_out.json \
  --tol 1e-4 \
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
├── results/                      # 已验证的 v0.7.0 18 模型主榜汇总 JSON 与可重放提交 submissions/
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

1. **公开集通道（重放验证 PR）：** 使用工具调用 LLM 或决策型模型协议跑完 `forkbench_core_v0.7.json`（`--groups base`，64 局），确认 `verify_replay.py` 输出 `max |ΔV_live - ΔV_replay| == 0.0000`，并按 PR 模板提交。
2. **封闭私有集通道：** 通过 [Held-Out Evaluation Request](https://github.com/UAIRI/SPOF-Bench/issues/new?template=held_out_eval_request.md) 模板提交 Issue，在未公开供应商词表与独立随机种子（`50,000–59,999`）上完成服务端无污染评测。

---

## 引用

```bibtex
@misc{spofbench2026uairi,
  title        = {SPOF-Bench: Eight-Round Simulated-Operations AI Benchmark for Detecting and Managing Hidden Single Points of Failure},
  author       = {Universal Artificial Intelligence Research Institute (UAIRI)},
  organization = {UAIRI},
  year         = {2026},
  note         = {v0.7.0 frozen packs, Inspect AI adapter, Decision Model protocol, and deterministic replay suite},
  url          = {https://spof-bench.uairi.org/}
}
```
