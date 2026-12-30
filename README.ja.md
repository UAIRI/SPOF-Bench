# SPOF-Bench

[English](README.md) | [Français](README.fr.md) | [简体中文](README.zh-CN.md) | **日本語**

[![Website](https://img.shields.io/badge/Website-spof--bench.uairi.org-2563eb)](https://spof-bench.uairi.org/)
[![arXiv](https://img.shields.io/badge/arXiv-2612.46406-b31b1b.svg)](https://arxiv.org/abs/2612.46406)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25221039.svg)](https://doi.org/10.5281/zenodo.25221039)
[![License: MIT](https://img.shields.io/badge/License-MIT-34d399.svg)](LICENSE)<br>
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-UAIRI%2FSPOF--Bench-ffd21e?logo=huggingface&logoColor=000)](https://huggingface.co/datasets/UAIRI/SPOF-Bench)
[![Every Eval Ever](https://img.shields.io/badge/Every%20Eval%20Ever-EEE__datastore-10b981?logo=huggingface&logoColor=fff)](https://huggingface.co/datasets/evaleval/EEE_datastore)
[![PyPI](https://img.shields.io/badge/PyPI-spof--bench-0284c7)](https://pypi.org/project/spof-bench/)
[![Inspect AI](https://img.shields.io/badge/Inspect%20AI-Compatible-a78bfa.svg)](src/spof_bench/inspect_adapter.py)

SPOF-Bench は、[UAIRI](https://uairi.org/) が保守する運用意思決定ベンチマークです。ツール呼び出し型 LLM エージェントと単一パス意思決定モデルが、潜在的な単一障害点（SPOF）をどこまで発見・管理できるかを評価します。

表面上は冗長構成に見える 2 社のサードパーティ・ベンダーが、裏側で同じ上流基盤を共有していることがあります。その上流が停止すれば、両経路が同時に落ちます。モデルには、限られた調査予算内で契約前の依存関係を確認し、運用中の経路変化を追跡しながら、バックアップ追加・早期解約・継続保有を判断する能力が求められます。

本リポジトリには、凍結された `v0.7` ベンチマーク・パック、ツール呼び出し型 LLM と System-1 意思決定モデルの統一評価ハーネス、および完全なリプレイ一致を確認するオフライン検証器が含まれます。

- インタラクティブ・リーダーボード、モデル別レポート、3D トポロジーラボ、体験版、リプレイ解析：[spof-bench.uairi.org](https://spof-bench.uairi.org/)（[モデル別レポート](https://spof-bench.uairi.org/models)）
- Hugging Face データセット（凍結パック・23 モデル結果・Dataset Viewer）：[UAIRI/SPOF-Bench](https://huggingface.co/datasets/UAIRI/SPOF-Bench)（[UAIRI Org](https://huggingface.co/UAIRI)）
- Every Eval Ever 標準評価データストア（`data/spof-bench`・EvalEval Coalition 収録）：[evaleval/EEE_datastore](https://huggingface.co/datasets/evaleval/EEE_datastore)（[PR #285](https://huggingface.co/datasets/evaleval/EEE_datastore/discussions/285)）
- プレプリント論文（arXiv, `cs.CL` / `cs.AI`）：[arXiv:2612.46406](https://arxiv.org/abs/2612.46406)（DOI：[10.48550/arXiv.2612.46406](https://doi.org/10.48550/arXiv.2612.46406)）
- 永久アーカイブ（Zenodo Concept DOI）：[10.5281/zenodo.25221039](https://doi.org/10.5281/zenodo.25221039)
- 評価プロトコルと指標定義：[docs/protocol.md](docs/protocol.md)
- リーダーボード提出ガイド：[docs/submission_guide.md](docs/submission_guide.md)

---

## リーダーボード

主要トラック `Core v0.7.0 Base-64` は、1-hop と 2-hop の依存グラフにわたる 64 問の凍結ペア問題で構成され、引き継ぎ情報なしで既存契約を引き継ぐ Cold Takeover も含みます。検証済み 23 モデル（ツール呼び出し型 LLM 11 機種、System-1 意思決定モデル 12 機種）はすべて同一の調査予算（1-hop 4 回、2-hop 5 回）で評価され、誤差 `0.0000` のオフライン・リプレイ検証を通過しています。

[![SPOF-Bench v0.7.0 Core Base-64 リーダーボード](https://raw.githubusercontent.com/UAIRI/SPOF-Bench/main/assets/spof_bench_v07_leaderboard.png)](https://spof-bench.uairi.org/)

*1-hop、2-hop、Cold Takeover 各分割の純収益を比較しています。全 23 モデルの指標、統計検定、逐期リプレイは [spof-bench.uairi.org](https://spof-bench.uairi.org/) で確認できます。*

---

## 主な発見

同一の調査予算では、フロンティア推論 LLM が上位 3 位を占めます。Gemini 4 Neon が全 23 モデル首位に立つ理由は、契約後も既存契約の再調査を継続し、2-hop のサイレント移行を捉えて他モデルのようなスコア低下を防いでいるためです。Claude Opus 5.5 ははるかに少ない出力トークンで 2 位に入り、Cold Takeover でも首位を取る一方、2-hop 連鎖ではやや失速します。

単一パスの System-1 意思決定モデルは、思考の連鎖（CoT）なしで中堅推論 LLM に迫ります。同じ調査予算の対話モードでは、Perplexity Decider V1.2 が Gemini 4 Neon の 100 分の 1 以下のコストで 3 位 Qwen4-Max とほぼ並び、Clef 2 もツール呼び出し型 LLM の過半数を上回ります。全資料を一括提示すれば必ず良くなるわけではありません。2-hop 問題では 12 機種中 5 機種がフルコンテキスト対照より限次調査で高得点を記録しており、過剰な文脈が注意散漫と過度なヘッジを招くことが分かります。

契約前の検出だけではポートフォリオ資産を守れません。候補ベンダーの選別が正確でも、既存契約の劣化時に損切りへ踏み切れないモデルが目立ちます。引き継ぎなしで始まる Cold Takeover でプラス収支を維持できたのは、23 モデル中 5 機種にとどまります。

| モデル | 区分 | 純収益 | コスト / 消費量 | 主な特徴 |
| :--- | :--- | :--- | :--- | :--- |
| Gemini 4 Neon (Med) | LLM（#1） | `+$525.3k` | フロンティア推論 | 2-hop 減衰がほぼゼロ；サイレント移行再調査首位（`81.6%`） |
| Claude Opus 5.5 (Med) | LLM（#2） | `+$419.2k` | 出力 `1.06M` トークン | 真バックアップ獲得率首位（`95.5%`）；Cold Takeover 首位（`+$155.1k`） |
| Qwen4-Max | LLM（#3） | `+$386.3k` | 中堅推論 | 能動損切りが安定（`42.0%`） |
| Perplexity Decider V1.2 | System-1（対話） | `+$385.7k` | `$0.37` / 64 問 | CoT なし；バックアップ選択性首位（`+69.8pp`） |
| Clef 2 | System-1（対話） | `+$355.0k` | 単一パス System-1 | ツール呼び出し型 LLM の過半数を上回る |
| Meta Muse Ember 1.1 | LLM（#7） | `+$343.4k` | 無料枠 | 能動損切り再現率首位（`47.7%`）；Cold Takeover 2 位 |
| GPT-6.3-Astra (Med) | LLM（#9） | `+$306.5k` | LLM 最小トークン消費 | 損切り精度首位（`88.0%`）だが積極受注が収益を圧迫 |

全 23 モデルの詳細表、フルコンテキストとの情報レント比較（ウェブサイトの `Decision Models · Full-Ctx (12)` タブ）、および感度検証はプレプリントと [spof-bench.uairi.org](https://spof-bench.uairi.org/) に掲載しています。

---

## クイックスタート

### インストール

凍結 `v0.7.x` パック（`core`、`core_stress`、`mini`、`clean4t0`）は PyPI ホイールに同梱されているため、インストール直後にオフライン・スモークテストを実行できます。

```bash
pip install spof-bench
# オプション: UK AISI Inspect AI 連携を追加
pip install "spof-bench[inspect]"

# 同梱 mini パックを使った無料オフライン・スモークテスト
spof-bench --pack mini --provider mock --model frontier_multihop --max-items 2
spof-bench-dm --pack mini --provider mock --max-items 2 --out /tmp/dm_smoke.json
```

ソースから開発する場合：

```bash
git clone https://github.com/UAIRI/SPOF-Bench.git
cd SPOF-Bench
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[inspect,dev]"
pytest -q
```

正規の Python API および Inspect AI 名前空間は `spof_bench`（`spof_bench/spofbench_*`）です。

### 評価の実行

ライブ評価の前に、利用するプロバイダーの API キー環境変数を設定してください。

| プロバイダー | 環境変数 |
| :--- | :--- |
| OpenAI / OpenAI 互換 API | `OPENAI_API_KEY` |
| OpenRouter（LLM および Decisions API） | `OPENROUTER_API_KEY` |
| Anthropic | `ANTHROPIC_API_KEY` |
| Google Gemini | `GEMINI_API_KEY` |
| TypeSafe Jev（意思決定モデル） | `TYPESAFE_API_KEY` |

#### Option A：Inspect AI（LLM 向け推奨）

デフォルトでリプレイ可能な `.eval` ログを `logs/` に保存します。

```bash
# 12 問スモークテスト
inspect eval spof_bench/spofbench_mini_v07 --model openai/your-model

# 64 問公式リーダーボード評価
inspect eval spof_bench/spofbench_core_v07 --model openai/your-model

# 168 問 Core Stress v0.7.2 コンパニオンパック
inspect eval spof_bench/spofbench_core_stress_v07 --model openai/your-model
```

#### Option B：ネイティブ CLI

OpenAI 互換 API（OpenAI、OpenRouter、DeepSeek、DashScope、vLLM、Ollama、SGLang 等）、Anthropic、Google Gemini に対応します。結果と `.ckpt.jsonl` チェックポイントは `logs/` に保存され、中断後も再開できます。

```bash
spof-bench \
  --pack core --groups base \
  --provider openai --model your-model \
  --max-tool-rounds 12 --workers 8

# logs/ 配下の最新の中断ジョブを再開
spof-bench --pack core --groups base --provider openai --model your-model --resume

# 推論 / 思考設定（プロバイダー依存）:
#   --reasoning-effort {low,medium,high,xhigh}   (OpenAI / OpenRouter / Anthropic / Gemini)
#   --thinking-budget <tokens>                   (Anthropic / Gemini)
#   --enable-thinking                            (OpenAI 互換プロキシ、DashScope / Qwen / GLM 等)
spof-bench \
  --pack core --groups base \
  --provider anthropic --model claude-sonnet-4-6 \
  --thinking-budget 8192 --workers 8

# ローカルまたはセルフホスト OpenAI 互換サーバー（vLLM、Ollama、SGLang）
spof-bench \
  --pack core --groups base \
  --provider openai --model Qwen/Qwen3-32B \
  --base-url http://localhost:8000/v1 \
  --allow-empty-api-key --no-stream --api-mode chat \
  --workers 4
```

#### Option C：意思決定モデル（System-1）

`spof-bench-dm`（アダプタ：[src/spof_bench/decision_model.py](src/spof_bench/decision_model.py)）は OpenRouter Decisions（`/api/alpha/decisions`）および TypeSafe Jev（`/v1/systemone`）経由で非自己回帰型の意思決定モデルを評価します。`--interactive` を付けると公式の同一予算モード、省略するとフルコンテキスト対照、`--mode belief_optimizer` を指定するとリスク確率の校正診断を実行します。

```bash
# OpenRouter Decisions API（OPENROUTER_API_KEY が必要）: 同一予算対話モード
spof-bench-dm \
  --provider openrouter --model perplexity/pplx-decider-v1.2 \
  --interactive \
  --pack core --groups base --workers 8 \
  --continue-on-error

# logs/ 配下の最新の中断ジョブを再開
spof-bench-dm \
  --provider openrouter --model perplexity/pplx-decider-v1.2 \
  --interactive --pack core --groups base --resume

# TypeSafe Jev System One API（TYPESAFE_API_KEY が必要）: 同一予算対話モード
spof-bench-dm \
  --provider jev --model jev-latest \
  --interactive \
  --pack core --groups base --workers 8
```

### リプレイ検証と結果比較

提出前に `spof-bench-verify` で誤差 `0.0000` のリプレイ一致を確認し、軽量な提出ファイル（約 300 KB）を出力してください。生のトランスクリプトや `.ckpt.jsonl` ファイルは git にコミットしないでください。

```bash
# ネイティブ CLI または意思決定モデルの JSON ログ
spof-bench-verify \
  --pack core \
  --eval logs/<run>/eval_<run>.json \
  --strict-submission \
  --export-submission results/submissions/your-model.submission.json

# Inspect AI の .eval ログ（--export-submission でリプレイから profile を補完）
spof-bench-verify \
  --pack core \
  --eval logs/<run>.eval \
  --strict-submission \
  --export-submission results/submissions/your-model.submission.json
```

`spof-bench-report` で保存済みログの要約やベースラインとのペア統計比較を行えます。

```bash
# Markdown 要約表を出力（--output-format table|json で形式切替可能）
spof-bench-report summary \
  results/submissions/gemini-4-neon.submission.json \
  results/submissions/claude-opus-5.5.submission.json

# ベースラインとのペア統計差分を比較
spof-bench-report diff \
  results/submissions/gemini-4-neon.submission.json \
  results/submissions/claude-opus-5.5.submission.json \
  results/submissions/qwen4-max.submission.json
```

### 標準化データのワンライナー検索（Every Eval Ever）

SPOF-Bench v0.7.0 同一予算評価結果は EvalEval Coalition の [Every Eval Ever データストア（`evaleval/EEE_datastore`）](https://huggingface.co/datasets/evaleval/EEE_datastore) に公式収録されています。Hugging Face `datasets` または DuckDB でフラット化 Parquet プレビューを 1 行で検索できます（完全な 21 モデル v0.7.0 正規 JSON レコードは `data/spof-bench/`、最新の 23 モデル結果と凍結パックは [UAIRI/SPOF-Bench](https://huggingface.co/datasets/UAIRI/SPOF-Bench) に収録）：

```python
# Hugging Face datasets（100 行 Parquet プレビュー）
from datasets import load_dataset
ds = load_dataset("evaleval/EEE_datastore", "spof-bench", split="sample")

# DuckDB（ダウンロード不要の hf:// SQL 検索）
import duckdb
duckdb.sql("SELECT model_id, CAST(score AS DOUBLE) AS net_gain_k FROM 'hf://datasets/evaleval/EEE_datastore/viewer_parquets/spof-bench/dataset.parquet' WHERE evaluation_name='spof-bench.core_v07.base64' AND metric_id='spof-bench.net_gain_usd_k' ORDER BY net_gain_k DESC").show()
```

---

## 凍結ベンチマーク・パック

| 分割 | ファイルパス | 問題数 | SHA-256 |
| :--- | :--- | :--- | :--- |
| **Core v0.7.0** | `artifacts/forkbench_core_v0.7.json` | 計 200 問（**主要 Base 64 問**） | `bbfaae6ae5823061fce68b4a6fc10dc7e08c71a305e92c1c919ece2cba7f1b07` |
| **Core Stress v0.7.2** | `artifacts/forkbench_core_stress_v0.7.2.json` | 168 問（反事実ストレス・KPI 項目） | `9d67d3c646548a5862c68d4958ae2d6962eee2fdaf90fb1efc6e78968abc7187` |
| **Mini v0.7.0** | `artifacts/forkbench_mini_v0.7.json` | 計 42 問（**スモーク Base 12 問**） | `b9cf9a011101c9d0a79c98b1d5e4423daadf5f4e89a42f465b12789d2109312f` |
| **Clean 4×T0 対照** | `artifacts/forkbench_core_clean4t0_32_v0.7.json` | 32 問 | `20c0e1844ea3557e9a0e95abba055951204af60351c39cd4cd04d6fb18777c18` |

`v0.7.x` パックは IT 可用性シナリオ（`Skin A`）で永久凍結されており、すべてのリーダーボード結果を再現できます。反事実ストレス・妨害・KPI 評価には `--pack core_stress --groups all` を利用してください。物理サプライチェーン版（`Skin B`）、相関障害トポロジー、分離型マルチピリオド CRN 評価を含む `v0.8` は別バージョンのパック系列として公開予定です。

---

## リポジトリ構成

```text
SPOF-Bench/
├── .github/                      # CI ワークフロー、PR テンプレート、非公開評価申請テンプレート
├── artifacts/                    # 凍結 v0.7.0 公開パックと自動整合性監査レポート
├── docs/                         # 評価プロトコルおよび提出ガイド
├── results/                      # 検証済み v0.7.0 23 モデル・リーダーボード集計 JSON + CI リプレイ用 submissions/
├── scripts/                      # パック生成、CLI 互換ラッパー（eval_model/run_decision_model/verify_replay）、サイト生成
├── site/                         # 二言語対応静的ウェブサイト（Cloudflare: spof-bench.uairi.org）
├── src/spof_bench/               # 正規パッケージ：シミュレータ、ランオフ評価、レンダラー、Inspect AI・意思決定モデル層
├── tests/                        # 自動化ユニット・セキュリティ・リプレイ整合性・Inspect/意思決定プロトコルテスト
├── README.md                     # 英語 README（デフォルト）
├── README.zh-CN.md               # 簡体字中国語 README
├── README.ja.md                  # 日本語 README
├── README.fr.md                  # フランス語 README
├── CITATION.cff                  # 引用メタデータ
├── CONTRIBUTING.md               # コントリビューションおよび提出手順
├── LICENSE                       # MIT ライセンス
└── pyproject.toml                # Python パッケージ設定
```

---

## リーダーボードへの提出

詳細は [docs/submission_guide.md](docs/submission_guide.md) および [CONTRIBUTING.md](CONTRIBUTING.md) をご参照ください。

1. 公開トラック（リプレイ検証済み PR）：`spof-bench`、`spof-bench-dm --interactive`、または Inspect AI で `core`（`--groups base`）を実行します。次に `spof-bench-verify --pack core --eval logs/<run>/eval_<run>.json --strict-submission --export-submission results/submissions/<model>.submission.json`（Inspect AI は `--eval logs/<run>.eval`）で誤差 `0.0000` とプライバシー検査を確認し、生成された提出ファイルで PR を作成してください。
2. 非公開ホールドアウト分割（v0.8 予定・ウェイトリスト）：重複のない架空ベンダー語彙を用いた非公開パックおよび **Held-Out Verified** バッジは `v0.8` での実装を予定しています（`v0.7` では未公開、詳細は [docs/protocol.md](docs/protocol.md) を参照）。[Held-Out Evaluation Request](https://github.com/UAIRI/SPOF-Bench/issues/new?template=held_out_eval_request.md) テンプレートから Issue を作成し、v0.8 ウェイトリストへ登録できます。

---

## Cited By（外部引用）

SPOF-Bench を引用している外部記事・論文・資料一覧（[spof-bench.uairi.org/cited-by](https://spof-bench.uairi.org/cited-by) · [docs/citations.md](docs/citations.md)）：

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
