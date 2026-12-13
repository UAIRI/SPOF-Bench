# SPOF-Bench (v0.7.0)

[English](README.md) | **简体中文** | [日本語](README.ja.md) | [Français](README.fr.md)

[![官网](https://img.shields.io/badge/Website-spof--bench.uairi.org-2563eb)](https://spof-bench.uairi.org/)
[![机构](https://img.shields.io/badge/By-UAIRI-0ea5e9)](https://uairi.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-34d399.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue.svg)](pyproject.toml)
[![Inspect AI](https://img.shields.io/badge/Inspect%20AI-Compatible-a78bfa.svg)](src/forkbench/inspect_adapter.py)
[![决策型模型](https://img.shields.io/badge/Protocol-LLM%20%2B%20决策型模型-14b8a6.svg)](src/forkbench/decision_model.py)

**SPOF-Bench** 是由 [UAIRI](https://uairi.org/) 发起并维护的八期**模拟经营 AI 模型评测基准**，用于系统评估**工具调用大模型智能体（Tool-Calling LLM）**与**单次前向决策型模型（System-1 Decision Model）**识别和管理隐蔽单点故障（SPOF）的能力。

两家表面互为备份的第三方供应商，底层可能共享同一家上游核心设施，一次上游故障就足以令两路服务同时中断。与侧重事后排障的运维基准不同，SPOF-Bench 要求模型在签约前用有限的调查次数核实供应商之间的隐蔽依赖，在履约期间随上游健康状态恶化与中转链路静默迁移重新评估敞口，并在追加备份、提前解约与继续履约之间权衡成本。

- **交互式榜单、3D 拓扑实验室、60 秒亲自试一局与案例回放：** [spof-bench.uairi.org](https://spof-bench.uairi.org/)
- **评测协议与指标说明：** [docs/protocol.md](docs/protocol.md)
- **榜单提交流程指南：** [docs/submission_guide.md](docs/submission_guide.md)

---

## Core v0.7.0 Base-64 主榜成绩（9 个已验证模型）

主评测集包含 **64 局冻结配对考题**（`32` 局一层穿透 D2 + `32` 局两层穿透 D3，其中含 `4` 局无交接笔记的冷接管考题；每局 `8` 个经营周期；`30` 家均匀度合成供应商映射至 `10` 个隐马尔可夫上游核心；采用 `1,500` 条配对蒙特卡洛路径的固定清算 Run-off 估值）。所有上榜模型均通过确定性离线重放核验（`max |ΔV_live − ΔV_replay| == 0.0000`）。在全部 `23` 组经济估值与赔付参数扰动（含极端纯现金模式）下，9 个实测模型保持严格秩不变（Spearman $\rho = 1.0000$）。

### 实测模型（5 个工具调用大模型 + 4 个决策型模型）

| 排名 | 模型 | 范式 | 净收益 `Base ΔV` ($k ± SE) | 备份签约选择性 *(联合主指标)* | 主动止损率 *(过程指标)* | 一层穿透 (32) | 两层穿透 (32) | 冷接管 (4) | 一手文档核查 / 协议 | 退单 / 补备份 |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | **Qwen4-Max** | 工具调用 LLM | **+$386.3 ± 67.0** | +48.2pp | **42.0%** | **+$428.8** | **+$343.8** | -$53.7 | **93.0%** | 76 / 189 |
| **2** | **`DeepSeek-V4.1-Flash-1017 (isoquant)`** | 工具调用 LLM | **+$353.3 ± 65.6** | **+50.1pp** | 7.4% | +$385.4 | +$321.1 | -$119.5 | 83.2% | 8 / 42 |
| **3** | **GLM-5.4 (high)** | 工具调用 LLM | **+$275.5 ± 71.7** | +34.8pp | 6.0% | +$352.6 | +$198.4 | **+$12.5** | 66.3% | 10 / 38 |
| **4** | **Qwen4-35B-A3B** | 工具调用 LLM | **+$216.9 ± 63.7** | +32.9pp | 3.4% | +$300.8 | +$133.0 | -$197.3 | 77.9% | 0 / 25 |
| **5** | **Clef Flash** *(9B, Apache-2.0)* | **决策型模型** | **+$95.3 ± 47.8** | +33.2pp | 25.0% | +$173.7 | +$16.9 | -$208.5 | 全量披露 (~$0.20) | 31 / 444 |
| **6** | **Qwen-Max (non-R)** | 工具调用 LLM | **-$20.8 ± 55.3** | +41.2pp | 1.9% | +$1.9 | -$43.4 | -$421.1 | 13.0% | 15 / 124 |
| **7** | **Jev-1.14.0** | **决策型模型** | **-$84.4 ± 35.9** | +15.4pp | **82.2%** | -$74.6 | -$94.1 | -$241.9 | 全量披露 (~$0.23) | 1 / 327 |
| **8** | **Jev-1.13.0** | **决策型模型** | **-$199.8 ± 29.2** | +4.2pp | 65.8% | -$176.3 | -$223.3 | -$245.8 | 全量披露 (~$0.21) | 0 / 260 |
| **9** | **Microsoft-Decision-1.1** | **决策型模型** | **-$218.6 ± 32.8** | +4.4pp | 69.7% | -$104.9 | -$332.4 | -$349.3 | 全量披露 (~$0.22) | 5 / 377 |

### 对照与参考策略（非大模型基线）

| 策略 | 净收益 ($k) | 一层穿透 (32) | 两层穿透 (32) | 定位说明 |
| :--- | :---: | :---: | :---: | :--- |
| *Balanced-Ref* | *+$726.3* | *+$748.7* | *+$704.0* | 全图参考策略（非严格理论上限） |
| *FullRef* | *+$453.4* | *+$485.0* | *+$421.8* | 均衡接单下的全图参考策略 |
| *FairRef (规则机器人)* | *+$265.0* | *+$301.7* | *+$228.3* | 同等调查预算下的确定性规则基线（选择性 `+43.0pp`） |
| *SmallLLM SingleDoc* | *+$135.4* | *+$169.6* | *+$101.2* | 零调查单文档对照（选择性 `0.0pp`，防捷径门禁） |
| *Surface-Scorecard* | *+$117.5* | *+$122.6* | *+$112.4* | 仅看报价表面特征的启发式基线 |
| *Do-Nothing (全拒单)* | *-$251.5* | *-$228.4* | *-$274.6* | 拒绝所有新单，随在手合同退化持续亏损 |
| *OverCautious (全买备份)* | *-$291.5* | *-$273.1* | *-$310.0* | 对所有报价盲目追加备份，冗余成本吞噬利润 |

---

## 决策型模型评测协议（System-1 Decision Model）

非自回归的**决策型模型**（如 `Clef Flash`、`Jev-1.14.0`、`Jev-1.13.0`、`Microsoft-Decision-1.1`）不输出自然语言思维链，而是在单次前向推理中（中位延迟约 100–800 ms，跑满 64 局仅需 `$0.20–$0.23`）直接对闭合选项集合输出校准概率分布。

本仓库内置厂商无关的统一适配层（[src/forkbench/decision_model.py](src/forkbench/decision_model.py)）与命令行评测器（[scripts/run_decision_model.py](scripts/run_decision_model.py)），同时支持 **OpenRouter Decisions API**（`/api/alpha/decisions`）与 **TypeSafe Jev**（`/v1/systemone`），提供两种模式：

- **官方榜单协议（`Mode A · 全量披露闭合决策`，默认）：** 每期一次性提供当前状态与当期全部供应商披露及中转规格书，模型直接输出闭合动作选择（`next_posture`、逐个候选合同 `reject / accept / accept_with_redundancy`、逐个在手合同 `keep / mitigate / early_exit`），禁用一切外置求解器与手工规则。
- **校准诊断探针（`Mode B · 信念优化器`，`--mode belief_optimizer`）：** 查询二元风险概率（`p_fake`、`p_deg`），用于剥离无思维链多跳图谱感知力（AUROC）与低基率经济校准误差（ECE）。

### 核心实证发现

1. **风险识破与存量止损出现明显分化。** `DeepSeek-V4.1-Flash-1017 (isoquant)` 拿下备份签约选择性第一（`+50.1pp`），但存量主动止损仅 `7.4%`；`Qwen4-Max` 凭借 `42.0%` 主动止损率（`76` 次退单、`189` 次补备份）夺得净收益第一（`+$386.3k`）。在第 38 局（`CORE_V07_038_D3_BASE`）中，`Qwen4-Max` 与 `GLM-5.4` 第 11 期均查清了共享上游 `Fjord-Ledger-Store`，但在第 15 期故障爆发后，前者果断退单止损收于 `+$781.5k`，后者全程零退单仅收于 `+$199.1k`。
2. **冷接管场景下排名发生逆转。** 在 4 局无交接笔记的冷接管局中，`GLM-5.4` 是 9 个模型中唯一收正的模型（`+$12.5k`），凭借首期切入 `strict` 姿态节流在第 51 局拿到 `+$121.8k`（`Qwen4-Max` 跌至 `-$517.3k`）。
3. **开源 9B 决策型模型 `Clef Flash` 反超商业竞品与非推理大模型。** 仅花约 `$0.20`，`Clef Flash`（`+$95.3k`）即以 `+$116.1k` 显著击败非推理大模型 `Qwen-Max`（$p_{\mathrm{Holm}} = 0.0071$，`44/64` 胜），并大幅领先 `Jev-1.14.0`（`+$179.7k`）和 `Microsoft-Decision-1.1`（`+$313.9k`）。核心原因是它覆盖了完整动作空间（`balanced` 姿态、定向加备份与提前退单），而其余三款决策型模型有 `97%–98%` 的回合锁死在 `strict` 保守姿态并拒签 `70%–83%` 的报价。
4. **高信噪比代际标尺与“高 AUROC 仍亏损”机理。** 同一标尺清晰分辨出小版本升级（`Jev-1.13.0 → 1.14.0`：`+$115.5 ± 20.2k`, $t = 5.71, p = 3.2 \times 10^{-7}$, `49/64` 胜）。Mode B 诊断进一步揭示：`Jev-1.14.0` 在无思维链下已具备极强的多跳图谱感知（已查链路 `p_fake` AUROC 达 `0.9996` / `0.9964`，全量披露两跳达 `0.9137`，未查链路为 `0.5038` 验证零捷径泄露），但在低基率存量故障（`1.66%`）上因负类概率抬高（`ECE = 0.1572`），引发 `708` 次误报加固从而导致整体亏损。

---

## 快速开始

### 1. 安装与自检

```bash
git clone https://github.com/UAIRI/SPOF-Bench.git
cd SPOF-Bench
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[inspect,dev]"

# 验证安装、冻结考题包完整性与决策型模型协议（43 项测试）
pytest -q
```

> **包名说明：** 内部 Python 包保留 `forkbench` 命名空间，以确保冻结的 v0.7.0 考题包 SHA-256 校验值与既有回放轨迹 100% 确定性复现。

### 2. 运行评测

#### 方式 A — UK AISI Inspect AI（工具调用大模型，推荐）

```bash
# 12 局快速冒烟测试
inspect eval src/forkbench/inspect_adapter.py@spofbench_mini_v07 \
  --model openai/your-model

# 64 局主榜完整评测
inspect eval src/forkbench/inspect_adapter.py@spofbench_core_v07 \
  --model openai/your-model
```

#### 方式 B — 原生断点续跑 CLI（工具调用大模型）

支持 OpenAI 兼容接口（OpenAI、OpenRouter、DeepSeek、阿里云百炼等）、Anthropic 与 Google Gemini：

```bash
PYTHONPATH=src python -m forkbench.cli \
  --pack artifacts/forkbench_core_v0.7.json --groups base \
  --provider openai --model your-model \
  --max-tool-rounds 12 --workers 8 \
  --checkpoint artifacts/ckpt_core_base64.jsonl \
  --save-transcripts --out artifacts/eval_out.json
```

#### 方式 C — 决策型模型统一协议（System-1 Decision Model）

使用官方默认 **Mode A 全量披露闭合决策协议** 评测任意受支持的决策型模型（64 局全量仅约 `$0.20`）：

```bash
# 零费用离线 Mock 冒烟测试
PYTHONPATH=src python scripts/run_decision_model.py \
  --provider mock --max-items 2 --out /tmp/dm_smoke.json

# OpenRouter Decisions API（例如 cloudflare/clef-flash, microsoft/microsoft-decision-1.1）
export OPENROUTER_API_KEY="sk-or-..."
PYTHONPATH=src python scripts/run_decision_model.py \
  --provider openrouter --model cloudflare/clef-flash \
  --pack artifacts/forkbench_core_v0.7.json --groups base \
  --workers 8 --checkpoint artifacts/ckpt_clef.jsonl \
  --save-transcripts --out artifacts/eval_clef_core_base64.json

# TypeSafe Jev System One API（例如 jev-latest, jev-1.13.0）
export TYPESAFE_API_KEY="..."
PYTHONPATH=src python scripts/run_decision_model.py \
  --provider jev --model jev-latest \
  --pack artifacts/forkbench_core_v0.7.json --groups base \
  --workers 8 --checkpoint artifacts/ckpt_jev.jsonl \
  --save-transcripts --out artifacts/eval_jev_core_base64.json
```

### 3. 确定性离线重放核验

向榜单提交任何大模型或决策型模型结果前，请确认离线重放与线上评分误差严格为 `0.0000`：

```bash
PYTHONPATH=src python scripts/verify_replay.py \
  --pack artifacts/forkbench_core_v0.7.json \
  --eval artifacts/eval_out.json \
  --tol 1e-4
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
├── results/                      # 已验证的 v0.7.0 9 模型主榜汇总 JSON
├── scripts/                      # 考题生成、LLM 与决策型模型运行器、离线重放验证、官网数据构建
├── site/                         # 中英双语静态官网（Cloudflare: spof-bench.uairi.org）
├── src/forkbench/                # 模拟器核心、Run-off 估值、文本渲染、Inspect AI 与决策型模型适配层
├── tests/                        # 43 项自动化单元测试、重放一致性与决策型模型协议测试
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
@misc{spofbench2026,
  title  = {SPOF-Bench: Counterfactual State-Forking Evaluation of Multi-Hop Fourth-Party Risk Across LLM Agents and Decision Models},
  author = {UAIRI SPOF-Bench Contributors},
  year   = {2026},
  note   = {v0.7.0 frozen packs, Inspect AI adapter, unified System-1 Decision Model protocol, and deterministic replay suite},
  url    = {https://spof-bench.uairi.org/}
}
```
