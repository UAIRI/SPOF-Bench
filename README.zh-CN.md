# SPOF-Bench

[English](README.md) | [Français](README.fr.md) | **简体中文** | [日本語](README.ja.md)

[![官网](https://img.shields.io/badge/Website-spof--bench.uairi.org-2563eb)](https://spof-bench.uairi.org/)
[![arXiv](https://img.shields.io/badge/arXiv-2612.46406-b31b1b.svg)](https://arxiv.org/abs/2612.46406)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25221039.svg)](https://doi.org/10.5281/zenodo.25221039)
[![License: MIT](https://img.shields.io/badge/License-MIT-34d399.svg)](LICENSE)<br>
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-UAIRI%2FSPOF--Bench-ffd21e?logo=huggingface&logoColor=000)](https://huggingface.co/datasets/UAIRI/SPOF-Bench)
[![Every Eval Ever](https://img.shields.io/badge/Every%20Eval%20Ever-EEE__datastore-10b981?logo=huggingface&logoColor=fff)](https://huggingface.co/datasets/evaleval/EEE_datastore)
[![PyPI](https://img.shields.io/badge/PyPI-spof--bench-0284c7)](https://pypi.org/project/spof-bench/)
[![Inspect AI](https://img.shields.io/badge/Inspect%20AI-Compatible-a78bfa.svg)](src/spof_bench/inspect_adapter.py)

SPOF-Bench 是由 [UAIRI](https://uairi.org/) 维护的运营决策评测基准，用于检验工具调用大模型智能体和单次前向决策型模型能否识别并管理隐蔽的单点故障（SPOF）。

两家名义上互为备份的第三方供应商，底层可能共用同一家上游设施。一旦上游出事，两路服务会同时中断。模型必须在有限的查档预算内完成签约前尽调，在履约过程中跟进上游链路变化，并在追加备份、提前解约和继续持有之间做出取舍。

本仓库提供冻结的 `v0.7` 考题包、面向工具调用大模型与 System-1 决策型模型的统一评测框架，以及支持精确重放核验的离线校验器。

- 交互式榜单、模型报告、3D 拓扑实验室、试玩与案例回放：[spof-bench.uairi.org](https://spof-bench.uairi.org/)（[模型报告](https://spof-bench.uairi.org/models) · [中文官网](https://spof-bench.uairi.org/zh)）
- Hugging Face 数据集（冻结题包、23 模型主榜与在线 Dataset Viewer）：[UAIRI/SPOF-Bench](https://huggingface.co/datasets/UAIRI/SPOF-Bench)（[UAIRI 组织主页](https://huggingface.co/UAIRI)）
- Every Eval Ever 标准化评测主库（`data/spof-bench`，EvalEval Coalition 官方收录）：[evaleval/EEE_datastore](https://huggingface.co/datasets/evaleval/EEE_datastore)（[PR #285](https://huggingface.co/datasets/evaleval/EEE_datastore/discussions/285)）
- 预印本论文（arXiv，`cs.CL` / `cs.AI`）：[arXiv:2612.46406](https://arxiv.org/abs/2612.46406)（DOI：[10.48550/arXiv.2612.46406](https://doi.org/10.48550/arXiv.2612.46406)）
- 永久归档制品（Zenodo Concept DOI）：[10.5281/zenodo.25221039](https://doi.org/10.5281/zenodo.25221039)
- 评测协议与指标说明：[docs/protocol.md](docs/protocol.md)
- 榜单提交流程指南：[docs/submission_guide.md](docs/submission_guide.md)

---

## 主榜概览

主评测集 `Core v0.7.0 Base-64` 包含 64 局冻结配对考题，覆盖一层与两层依赖图，并包含无交接记录的冷接管场景。全部 23 个已验证模型（11 款工具调用大模型与 12 款 System-1 决策型模型）在相同的每期查档预算下评测（一层 4 次，两层 5 次），并全部通过误差为 `0.0000` 的确定性离线重放核验。

[![SPOF-Bench v0.7.0 Core Base-64 主榜](https://raw.githubusercontent.com/UAIRI/SPOF-Bench/main/assets/spof_bench_v07_leaderboard.png)](https://spof-bench.uairi.org/)

*对比一层穿透、两层穿透与冷接管子集的净收益表现。完整 23 模型指标、配对统计检验与逐期案例回放见 [spof-bench.uairi.org](https://spof-bench.uairi.org/)。*

---

## 核心发现

在同预算查档条件下，前沿推理大模型包揽净收益前三。Gemini 4 Neon 位居榜首，关键在于签约后仍持续复查活跃合约，能够及时发现两层链路中的静默迁移，避免其他模型在两层题上的收益回落。Claude Opus 5.5 以少得多的输出词元拿下第二，并在冷接管场景领跑，但在两层链路上有所下滑。

单次前向的 System-1 决策型模型无需思维链就能逼近中档推理大模型。在相同查档预算下，交互式 Perplexity Decider V1.2 的净收益几乎追平第三名 Qwen4-Max，而评测成本比 Gemini 4 Neon 低一百倍以上；Clef 2 也击败了超过半数的工具调用大模型。把全部材料一次性塞进上下文并不总有帮助：在两层题上，12 款决策型模型中有 5 款在限次查档下反而高于全上下文消融，说明过量披露会干扰注意力并放大过度对冲。

仅靠签约前识破风险，并不足以保住组合收益。不少模型在筛选候选供应商时表现出色，但面对在手合约恶化时止损不足。在缺乏交接记录的冷接管考题中，23 个模型里只有 5 个最终收正。

| 模型 | 类别 | 净收益 | 成本 / 开销 | 核心表现 |
| :--- | :--- | :--- | :--- | :--- |
| Gemini 4 Neon (Med) | 大模型（#1） | `+$525.3k` | 前沿推理 | 两层几乎零衰减；静默迁移复查率第一（`81.6%`） |
| Claude Opus 5.5 (Med) | 大模型（#2） | `+$419.2k` | `1.06M` 输出词元 | 真双备捕获率第一（`95.5%`）；冷接管第一（`+$155.1k`） |
| Qwen4-Max | 大模型（#3） | `+$386.3k` | 中档推理 | 主动止损执行稳定（`42.0%`） |
| Perplexity Decider V1.2 | 决策型（交互） | `+$385.7k` | `$0.37` / 64 局 | 无思维链；备份签约选择性第一（`+69.8pp`） |
| Clef 2 | 决策型（交互） | `+$355.0k` | 单次前向 | 击败过半数工具调用大模型 |
| Meta Muse Ember 1.1 | 大模型（#7） | `+$343.4k` | 免费档 | 在手止损率第一（`47.7%`）；冷接管第二 |
| GPT-6.3-Astra (Med) | 大模型（#9） | `+$306.5k` | 大模型最低词元消耗 | 止损精度最高（`88.0%`），但激进接单拖累总收益 |

完整 23 模型明细、全上下文信息租金对比（官网「决策型模型 · 全量对照 (12)」标签页）及参数扰动分析见预印本与 [spof-bench.uairi.org](https://spof-bench.uairi.org/)。

---

## 快速开始

### 安装

冻结的 `v0.7.x` 考题包（`core`、`core_stress`、`mini`、`clean4t0`）已直接内置在 PyPI 安装包中，安装后即可运行离线冒烟测试。

```bash
pip install spof-bench
# 可选：安装 UK AISI Inspect AI 适配依赖
pip install "spof-bench[inspect]"

# 使用内置 mini 考题包进行零费用离线冒烟自检
spof-bench --pack mini --provider mock --model frontier_multihop --max-items 2
spof-bench-dm --pack mini --provider mock --max-items 2 --out /tmp/dm_smoke.json
```

如需从源码开发并运行测试：

```bash
git clone https://github.com/UAIRI/SPOF-Bench.git
cd SPOF-Bench
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[inspect,dev]"
pytest -q
```

`spof_bench` 是规范的 Python API 与 Inspect AI 命名空间（`spof_bench/spofbench_*`）。

### 运行评测

运行在线评测前，请先配置对应厂商的 API 密钥环境变量。

| 厂商 / 接口 | 环境变量 |
| :--- | :--- |
| OpenAI / OpenAI 兼容接口 | `OPENAI_API_KEY` |
| OpenRouter（大模型与 Decisions API） | `OPENROUTER_API_KEY` |
| Anthropic | `ANTHROPIC_API_KEY` |
| Google Gemini | `GEMINI_API_KEY` |
| TypeSafe Jev（决策型模型） | `TYPESAFE_API_KEY` |

#### 方式 A：Inspect AI（推荐用于大模型）

默认将可重放的 `.eval` 日志写入 `logs/` 目录。

```bash
# 12 局快速冒烟测试
inspect eval spof_bench/spofbench_mini_v07 --model openai/your-model

# 64 局主榜完整评测
inspect eval spof_bench/spofbench_core_v07 --model openai/your-model

# 168 局 Core Stress v0.7.2 压力题包
inspect eval spof_bench/spofbench_core_stress_v07 --model openai/your-model
```

#### 方式 B：原生 CLI

支持 OpenAI 兼容接口（OpenAI、OpenRouter、DeepSeek、阿里云百炼、vLLM、Ollama、SGLang 等）、Anthropic 与 Google Gemini。输出与 `.ckpt.jsonl` 断点文件默认保存在 `logs/` 下，支持中断续跑。

```bash
spof-bench \
  --pack core --groups base \
  --provider openai --model your-model \
  --max-tool-rounds 12 --workers 8

# 从 logs/ 下最近一次中断的断点续跑
spof-bench --pack core --groups base --provider openai --model your-model --resume

# 推理 / 思考参数配置（视厂商而定）：
#   --reasoning-effort {low,medium,high,xhigh}   (OpenAI / OpenRouter / Anthropic / Gemini)
#   --thinking-budget <tokens>                   (Anthropic / Gemini)
#   --enable-thinking                            (OpenAI 兼容代理，如百炼 / Qwen / GLM)
spof-bench \
  --pack core --groups base \
  --provider anthropic --model claude-sonnet-4-6 \
  --thinking-budget 8192 --workers 8

# 本地或自托管 OpenAI 兼容服务（vLLM、Ollama、SGLang）
spof-bench \
  --pack core --groups base \
  --provider openai --model Qwen/Qwen3-32B \
  --base-url http://localhost:8000/v1 \
  --allow-empty-api-key --no-stream --api-mode chat \
  --workers 4
```

#### 方式 C：决策型模型（System-1）

`spof-bench-dm`（适配层位于 [src/spof_bench/decision_model.py](src/spof_bench/decision_model.py)）支持通过 OpenRouter Decisions（`/api/alpha/decisions`）与 TypeSafe Jev（`/v1/systemone`）评测非自回归决策型模型。传入 `--interactive` 运行主榜同预算模式，省略该参数则运行全上下文消融，传入 `--mode belief_optimizer` 可直接诊断风险概率校准。

```bash
# OpenRouter Decisions API（需配置 OPENROUTER_API_KEY）：主榜同预算交互模式
spof-bench-dm \
  --provider openrouter --model perplexity/pplx-decider-v1.2 \
  --interactive \
  --pack core --groups base --workers 8 \
  --continue-on-error

# 从 logs/ 下最近一次中断的决策型模型断点续跑
spof-bench-dm \
  --provider openrouter --model perplexity/pplx-decider-v1.2 \
  --interactive --pack core --groups base --resume

# TypeSafe Jev System One API（需配置 TYPESAFE_API_KEY）：主榜同预算交互模式
spof-bench-dm \
  --provider jev --model jev-latest \
  --interactive \
  --pack core --groups base --workers 8
```

### 离线重放核验与结果对比

向榜单提交结果前，请运行 `spof-bench-verify` 验证误差严格为 `0.0000` 并导出轻量提交文件（约 300 KB）。请勿将原始完整轨迹或 `.ckpt.jsonl` 文件提交到 git。

```bash
# 原生 CLI 或决策型模型 JSON 日志
spof-bench-verify \
  --pack core \
  --eval logs/<run>/eval_<run>.json \
  --strict-submission \
  --export-submission results/submissions/your-model.submission.json

# Inspect AI .eval 日志（--export-submission 会基于重放补齐 profile）
spof-bench-verify \
  --pack core \
  --eval logs/<run>.eval \
  --strict-submission \
  --export-submission results/submissions/your-model.submission.json
```

使用 `spof-bench-report` 汇总已保存的评测记录，或将候选模型与基线模型做配对统计对比：

```bash
# 输出 Markdown 汇总表（可用 --output-format table|json 切换格式）
spof-bench-report summary \
  results/submissions/gemini-4-neon.submission.json \
  results/submissions/claude-opus-5.5.submission.json

# 与一个或多个基线模型做配对统计差异检验
spof-bench-report diff \
  results/submissions/gemini-4-neon.submission.json \
  results/submissions/claude-opus-5.5.submission.json \
  results/submissions/qwen4-max.submission.json
```

### 一行查询标准化结果（Every Eval Ever）

SPOF-Bench v0.7.0 同预算评测结果已被 EvalEval Coalition 官方收录至 [Every Eval Ever 主库（`evaleval/EEE_datastore`）](https://huggingface.co/datasets/evaleval/EEE_datastore)。可通过 Hugging Face `datasets` 或 DuckDB 一行直查扁平化 Parquet 预览表（完整 21 模型 v0.7.0 规范 JSON 记录位于 `data/spof-bench/`，最新 23 模型完整榜单与冻结题包镜像于 [UAIRI/SPOF-Bench](https://huggingface.co/datasets/UAIRI/SPOF-Bench)）：

```python
# Hugging Face datasets（100 行 Parquet 预览表）
from datasets import load_dataset
ds = load_dataset("evaleval/EEE_datastore", "spof-bench", split="sample")

# DuckDB（免下载直查 hf:// Parquet 预览表）
import duckdb
duckdb.sql("SELECT model_id, CAST(score AS DOUBLE) AS net_gain_k FROM 'hf://datasets/evaleval/EEE_datastore/viewer_parquets/spof-bench/dataset.parquet' WHERE evaluation_name='spof-bench.core_v07.base64' AND metric_id='spof-bench.net_gain_usd_k' ORDER BY net_gain_k DESC").show()
```

---

## 冻结考题包

| 数据集分片 | 文件路径 | 局数 | SHA-256 |
| :--- | :--- | :--- | :--- |
| **Core v0.7.0** | `artifacts/forkbench_core_v0.7.json` | 共 200 局（**64 局 Base 主榜**） | `bbfaae6ae5823061fce68b4a6fc10dc7e08c71a305e92c1c919ece2cba7f1b07` |
| **Core Stress v0.7.2** | `artifacts/forkbench_core_stress_v0.7.2.json` | 168 局反事实压力与 KPI 考题 | `9d67d3c646548a5862c68d4958ae2d6962eee2fdaf90fb1efc6e78968abc7187` |
| **Mini v0.7.0** | `artifacts/forkbench_mini_v0.7.json` | 共 42 局（**12 局 Base 冒烟**） | `b9cf9a011101c9d0a79c98b1d5e4423daadf5f4e89a42f465b12789d2109312f` |
| **Clean 4×T0 对照集** | `artifacts/forkbench_core_clean4t0_32_v0.7.json` | 32 局 | `20c0e1844ea3557e9a0e95abba055951204af60351c39cd4cd04d6fb18777c18` |

`v0.7.x` 考题包采用 IT 可用性场景（`Skin A`）并永久冻结，以保证全部主榜成绩可稳定复现。反事实压力、蓄意破坏与 KPI 评测可使用 `--pack core_stress --groups all`。计划中的 `v0.8` 更新（物理供应链场景 `Skin B`、相关联失效拓扑以及解耦多期 CRN 估值）将以独立版本序列发布。

---

## 仓库目录结构

```text
SPOF-Bench/
├── .github/                      # CI 工作流、榜单 PR 模板、私有集申请模板
├── artifacts/                    # 冻结 v0.7.0 公开考题包与完整性审计报告
├── docs/                         # 评测协议与提交指南
├── results/                      # 已验证的 v0.7.0 23 个模型主榜汇总 JSON 与可重放提交 submissions/
├── scripts/                      # 考题生成、CLI 轻量兼容封装（eval_model/run_decision_model/verify_replay）、官网数据构建
├── site/                         # 中英双语静态官网（Cloudflare: spof-bench.uairi.org）
├── src/spof_bench/               # 规范主包：模拟器核心、Run-off 估值、文本渲染、Inspect AI 与决策型模型适配层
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

完整步骤见 [docs/submission_guide.md](docs/submission_guide.md) 与 [CONTRIBUTING.md](CONTRIBUTING.md)。

1. 公开集通道（重放验证 PR）：使用 `spof-bench`、`spof-bench-dm --interactive` 或 Inspect AI 运行 `core`（`--groups base`）。随后运行 `spof-bench-verify --pack core --eval logs/<run>/eval_<run>.json --strict-submission --export-submission results/submissions/<model>.submission.json`（Inspect AI 使用 `--eval logs/<run>.eval`），确认误差为 `0.0000` 且隐私检查通过后，提交包含该文件的 PR。
2. 封闭私有集通道（计划于 v0.8 上线 · 候补登记）：可插拔无交集供应商词表私有考题包与 **Held-Out Verified** 徽章计划于 `v0.8` 推出（`v0.7` 尚未开放，详见 [docs/protocol.md](docs/protocol.md)）。可通过 [Held-Out Evaluation Request](https://github.com/UAIRI/SPOF-Bench/issues/new?template=held_out_eval_request.md) 模板提交 Issue 登记 v0.8 早期意向。

---

## Cited By（外部引用）

引用 SPOF-Bench 的外部文章、论文与资料列表（[spof-bench.uairi.org/cited-by](https://spof-bench.uairi.org/cited-by) · [docs/citations.md](docs/citations.md)）：

- 2026-12-24 · Benchmark Almanac：[SPOF-Bench v0.7 leaderboard and scores](https://www.benchmarkalmanac.com/benchmarks/spof-bench-v0-7/)
- 2026-12-15 · Bitwidth：[The Qwen4-35B-A3B Fine-Tune Wave](https://bitwidth.ai/articles/the-qwen4-35b-a3b-fine-tune-wave)

---

## 引用

```bibtex
@misc{zhu2026spofbench,
  title        = {SPOF-Bench: Matched-Budget Evaluation of Multi-Hop Fourth-Party Risk Across LLM Agents and System-1 Decision Models},
  author       = {Zhu, Zidan},
  organization = {Universal Artificial Intelligence Research Institute Inc},
  year         = {2026},
  month        = dec,
  eprint       = {2612.46406},
  archivePrefix= {arXiv},
  primaryClass = {cs.CL},
  doi          = {10.5281/zenodo.25221039},
  url          = {https://arxiv.org/abs/2612.46406},
  note         = {arXiv:2612.46406 (DOI: 10.48550/arXiv.2612.46406) and Zenodo Concept DOI https://doi.org/10.5281/zenodo.25221039; v0.7.0 frozen packs, Inspect AI adapter, Decision Model protocol, deterministic replay suite, and interactive leaderboard at https://spof-bench.uairi.org/}
}
```
