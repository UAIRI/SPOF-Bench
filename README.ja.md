# SPOF-Bench

[English](README.md) | [简体中文](README.zh-CN.md) | **日本語** | [Français](README.fr.md)

[![Website](https://img.shields.io/badge/Website-spof--bench.uairi.org-2563eb)](https://spof-bench.uairi.org/)
[![PyPI](https://img.shields.io/badge/PyPI-spof--bench-0284c7)](https://pypi.org/project/spof-bench/)
[![Organization](https://img.shields.io/badge/By-UAIRI-0ea5e9)](https://uairi.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-34d399.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue.svg)](pyproject.toml)
[![Inspect AI](https://img.shields.io/badge/Inspect%20AI-Compatible-a78bfa.svg)](src/spof_bench/inspect_adapter.py)
[![Decision Models](https://img.shields.io/badge/Protocol-LLMs%20%2B%20Decision%20Models-14b8a6.svg)](src/spof_bench/decision_model.py)

**SPOF-Bench** は、[UAIRI](https://uairi.org/) が開発・保守する 8 ラウンド制の**シミュレーション経営 AI ベンチマーク**です。**ツール呼び出し型 LLM エージェント**および**単一パス System-1 意思決定モデル（Decision Model）**が、潜在的な単一障害点（SPOF）をどの程度検出し管理できるかを評価します。

表面上は冗長構成に見える 2 社のサードパーティ・ベンダーが、裏側で同一のフォースパーティ上流基盤に依存している場合、1 箇所の障害で両経路が同時に停止します。障害発生後の事後対応を測る従来の SRE ベンチマークとは異なり、SPOF-Bench では契約前に限られた調査予算内で依存関係を検証し、運用中に上流の劣化やリレーのサイレント移行に応じてリスクを再評価しながら、バックアップ追加・早期解約・継続保有のトレードオフを判断する能力を問います。

- **インタラクティブ・リーダーボード、3D トポロジーラボ、60 秒体験版、リプレイ解析：** [spof-bench.uairi.org](https://spof-bench.uairi.org/)
- **評価プロトコルと指標定義：** [docs/protocol.md](docs/protocol.md)
- **リーダーボード提出ガイド：** [docs/submission_guide.md](docs/submission_guide.md)

---

## Core v0.7.0 Base-64 リーダーボード（検証済み 18 モデル）

主要トラックは **凍結された 64 組のペア問題**（1-Hop D2 32 問 + 2-Hop D3 32 問、Cold Takeover 4 問を含む；各 8 ラウンド；10 個の隠れマルコフ上流コアに均一次数で接続された 30 社の合成ベンダー；1,500 パスのペア・モンテカルロ固定清算ランオフ評価）で構成されます。全モデルが決定論的オフライン・リプレイ検証（`max |ΔV_live − ΔV_replay| == 0.0000`）を通過し、現実的な `22` 通りの ±20%–30% 経済パラメータ摂動すべてで `min Spearman ρ = 0.9856`（`min τ = 0.9346`；ツール呼び出し型 LLM 8 機種はすべて `ρ = 1.0000` で完全同順、上位 3 機種 `1 位 Gemini 4 Neon (Med)`・`2 位 Perplexity Decider V1.2`・`3 位 Claude Opus 5.5 (Med)` は全 22 条件で完全不変；極端な現金のみ条件を含む全 23 条件でも `12/23` 完全一致、`min ρ = 0.9422`）を維持します。

[![SPOF-Bench v0.7.0 Core Base-64 リーダーボード](https://raw.githubusercontent.com/UAIRI/SPOF-Bench/main/assets/spof_bench_v07_leaderboard.png)](https://spof-bench.uairi.org/)

> **詳細なインタラクティブ・リーダーボード、分割フィルター（`All / 1-Hop / 2-Hop / Cold`）、3D トポロジーラボ、60 秒体験版、リプレイ解析はこちら：**
> **[https://spof-bench.uairi.org/](https://spof-bench.uairi.org/)**

---

## 意思決定モデル評価プロトコル（System-1 Decision Model）

非自己回帰型の **System-1 意思決定モデル**（`Perplexity Decider V1.2`、`Liquid d1.3-ultra`、`Clef 2`、`Drex Max Finance`、`Clef Flash`、`Gemini Decision 1`、`Jev-1.14.0`、`Jev-1.13.0`、`Microsoft-Decision-1.1`、`GPT-6 Luna Decisions`）は、思考の連鎖（CoT）を生成せず、単一フォワードパス（中央値レイテンシ約 100–800 ms、64 問あたり `$0.12–$1.58`）で型付き閉集合スキーマの校正確率を直接出力します。

SPOF-Bench は、**OpenRouter Decisions API**（`/api/alpha/decisions`）および **TypeSafe Jev**（`/v1/systemone`）の双方に対応するベンダー中立アダプタ（[src/spof_bench/decision_model.py](src/spof_bench/decision_model.py)）とインストール済み CLI ランナー（`spof-bench-dm`、互換ラッパーは [scripts/run_decision_model.py](scripts/run_decision_model.py)）を提供します。

- **公式スコアボード・プロトコル（`Mode A · Full-Context Direct Action Head`、デフォルト）：** 各ラウンドで現在状態と全ベンダー開示書・リレー仕様書を一括提示し、外部ソルバーや手書きルールを一切使わずに閉集合アクション（`next_posture`、候補契約ごとの `reject / accept / accept_with_redundancy`、既存契約ごとの `keep / mitigate / early_exit`）を直接選択します。
- **校正診断プローブ（`Mode B · Belief Optimizer`、`--mode belief_optimizer`）：** 二値リスク確率（`p_fake`、`p_deg`）を対話的またはフルコンテキストで照会し、CoT なしのマルチホップ識別性能（AUROC）と低頻度事象の経済校正誤差（ECE）を分離計測します。

### 主な実証結果

1. **フロンティア LLM の 2-Hop 耐性と全 18 モデル首位：** 欧米フロンティア LLM 3 機種はいずれもツール呼び出し型 LLM の事前バックアップ選択性で統計的同率首位（`Gemini 4 Neon +58.0pp`、`GPT-6.3-Astra +56.9pp`、`Claude Opus 5.5 +56.7pp`、すべて $p \ge 0.60$）ながら、純資産では `$218.8k` の大差（$p_{\mathrm{Holm}} = 0.0001$）がつきます。調査予算（4–5 回/期）の制約下でも `Gemini 4 Neon (Med)` は 1-Hop（`+$534.0k`）から 2-Hop（`+$516.7k`）までほぼ無減衰を維持し、総合首位 `+$525.3k ± 61.7k`（フルコンテキスト `Perplexity Decider V1.2` に `+$79.5k` [$p = 0.0222$]、`Claude Opus 5.5` に `+$106.1k` [$p_{\mathrm{Holm}} = 0.0230$]、`Qwen4-Max` に `+$139.0k` [$p_{\mathrm{Holm}} = 0.0013$]）を確立するとともに、ツール呼び出し型 LLM 8 機種中で能動損切り再現率（`46.2%`）およびサイレント移行再調査率（`81.6%`）首位を占めます。
2. **`Claude Opus 5.5 (Med)`（3 位 `+$419.2k`）と `GPT-6.3-Astra (Med)`（9 位 `+$306.5k`）：トークン効率 vs. 積極受注の罠：** `Claude Opus 5.5` は出力わずか `1.06M`（思考 `0.52M`：`Gemini 4 Neon` の `1/6.8`）で全 18 モデル真バックアップ獲得率首位（`95.5%`）およびツール呼び出し型 LLM Cold Takeover 首位（`+$155.1k`、第 51 局 `+$727.0k`）を達成。一方 `GPT-6.3-Astra` は LLM 最小トークン量（`10.0M`）で全 18 モデル能動損切り精度首位（`88.0%`、`132/150`）および LLM 一次資料調査率（`97.7%`）・安全単独獲得率（`80.6%`）首位を取りながら、`79.5%` のラウンドで積極受注を選び（Cold Takeover `-$256.0k`）、リレー再調査が `6.2%` に落ちた結果 2-Hop（`+$218.5k`）で失速します。
3. **System-1 意思決定モデル 10 機種間の `$845.4k` 大分岐（`+$445.8k` ～ `-$399.6k`）：** フルコンテキスト条件・64 問わずか `$0.12`（`Gemini 4 Neon` の `1/425` の費用）で、オープンウェイト 27B の `Perplexity Decider V1.2` が総合 2 位（`+$445.8k ± 58.6k`）に入るとともに全 18 モデル中バックアップ選択性（`+83.8pp`）、Cold Takeover（`+$285.0k`）、安全単独獲得率（`84.9%`）の 3 冠を獲得し、2-Hop でも `+$416.6k` を維持します。`Liquid d1.3-ultra`（`+$388.5k`、`$0.26`）は総合 4 位・Cold Takeover 2 位（`+$174.8k`）・2-Hop 減衰わずか `-$30.7k`、`Drex Max Finance`（`+$312.1k`、`$0.33`）も選択性 2 位（`+80.8pp`、偽バックアップ裸契約率 `7.0%`）と正の Cold Takeover（`+$88.3k`）を記録します。対照的に `Clef 2`（`+$382.0k`、`$1.58`）は 1-Hop 首位（`+$548.9k`、精度 `76.9%`）の後に 2-Hop で `-$333.7k` 急落し、さらに汎用フロンティア系の意思決定版は過度なリスク回避で失速します：`Gemini Decision 1`（`-$40.9k`、`$0.47`、再現率首位 `93.2%` ながら 609 件早期解約の精度 `9.9%`）は `Gemini 4 Neon` に `-$566.3k`（$p < 10^{-10}$）後れを取り、`GPT-6 Luna Decisions`（`-$399.6k`、`$0.38`、拒否率 `97.5%`、精度 `7.2%`）は Do-Nothing を `-$148.1k` 下回ります。
4. **診断と実行の乖離、Cold Takeover 逆転、世代解像度：** `DeepSeek-V4.1-Flash-1017 (isoquant)` は高いバックアップ選択性（`+50.1pp`）ながら能動損切り `7.4%` に留まり、`Qwen4-Max`（`+$386.3k`、能動損切り `42.0%`）に純利益で後れを取ります。Cold Takeover 4 局でプラス収支となったのは全 18 モデル中 6 機種（`Perplexity Decider V1.2` `+$285.0k`、`Liquid d1.3-ultra` `+$174.8k`、`Claude Opus 5.5` `+$155.1k`、`Gemini 4 Neon` `+$111.3k`、`Drex Max Finance` `+$88.3k`、`GLM-5.4` `+$12.4k`）です。同系列モデル間では `Clef Flash → Clef 2` を `+$286.7k`（$p = 9.4 \times 10^{-9}$）、マイナー更新 `Jev-1.13.0 → 1.14.0` を `+$115.5 ± 20.2k`（$p = 3.2 \times 10^{-7}$、`49/64` 勝）で明瞭に分離します。

---

## クイックスタート

### 1. インストール（10 秒クイックスタート）

凍結 `v0.7.0` パック（`core`、`mini`、`clean4t0`）は PyPI パッケージに同梱されているため、クローン不要で即座に実行できます：

```bash
pip install spof-bench
# オプション: UK AISI Inspect AI 連携を追加
pip install "spof-bench[inspect]"

# 無料オフライン・スモークテスト（同梱 mini パックを使用）
spof-bench --pack mini --provider mock --model frontier_multihop --max-items 2
spof-bench-dm --pack mini --provider mock --max-items 2 --out /tmp/dm_smoke.json
```

開発用にソースからインストールする場合：

```bash
git clone https://github.com/UAIRI/SPOF-Bench.git
cd SPOF-Bench
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[inspect,dev]"
pytest -q
```

> **パッケージ名前空間について：** `spof_bench` が正規の Python API および Inspect AI タスク名前空間（`spof_bench/spofbench_*`）です。旧来の `forkbench` インポート、CLI（`forkbench-eval`）、および Inspect エイリアスは v0.7.x 系を通じて後方互換のために引き続きサポートされます。

### 2. 評価の実行

ライブ評価を実行する前に、使用するプロバイダーの API キー環境変数を設定してください：

| プロバイダー | 環境変数 |
| :--- | :--- |
| OpenAI / OpenAI 互換 API | `OPENAI_API_KEY` |
| OpenRouter（LLM および Decisions API） | `OPENROUTER_API_KEY` |
| Anthropic | `ANTHROPIC_API_KEY` |
| Google Gemini | `GEMINI_API_KEY` |
| TypeSafe Jev（意思決定モデル） | `TYPESAFE_API_KEY` |

#### Option A — UK AISI Inspect AI（ツール呼び出し LLM、推奨）

```bash
# 12 問スモークテスト
inspect eval spof_bench/spofbench_mini_v07 --model openai/your-model

# 64 問公式リーダーボード評価（デフォルトで再現用トランスクリプト保存）
inspect eval spof_bench/spofbench_core_v07 --model openai/your-model
# Wheel 互換エイリアス: inspect eval forkbench/spofbench_core_v07 --model openai/your-model
```

#### Option B — ネイティブ CLI（チェックポイント再開対応）

OpenAI 互換 API（OpenAI、OpenRouter、DeepSeek、DashScope 等）、Anthropic、Google Gemini に対応しています：

```bash
export OPENAI_API_KEY="sk-..."   # または OPENROUTER_API_KEY / ANTHROPIC_API_KEY / GEMINI_API_KEY
spof-bench \
  --pack core --groups base \
  --provider openai --model your-model \
  --max-tool-rounds 12 --workers 8 \
  --checkpoint ckpt_core_base64.jsonl \
  --save-transcripts --out eval_out.json
```

#### Option C — 意思決定モデル統一プロトコル（System-1 Decision Model）

標準化された **Mode A フルコンテキスト閉集合ポリシー** で意思決定モデルを評価します（64 問で `$0.12–$1.58`）：

```bash
# OpenRouter Decisions API（例: perplexity/pplx-decider-v1.2, liquid/d1.3-ultra, cloudflare/clef-2, nace-ai/drex-max-finance）
export OPENROUTER_API_KEY="sk-or-..."
spof-bench-dm \
  --provider openrouter --model perplexity/pplx-decider-v1.2 \
  --pack core --groups base --workers 8 \
  --checkpoint ckpt_pplx12.jsonl --save-transcripts --out eval_pplx12_core_base64.json

# TypeSafe Jev System One API（例: jev-latest, jev-1.13.0）
export TYPESAFE_API_KEY="..."
spof-bench-dm \
  --provider jev --model jev-latest \
  --pack core --groups base --workers 8 \
  --checkpoint ckpt_jev.jsonl --save-transcripts --out eval_jev_core_base64.json
```

### 3. 決定論的オフライン・リプレイ検証

リーダーボード提出前に、凍結パックとの評価誤差が厳密に `0.0000` であることを確認し、軽量な CI 検証用ファイルを出力してください（数 MB の生トランスクリプトや `.ckpt.jsonl` ファイルは git にコミットしないでください）：

```bash
spof-bench-verify \
  --pack core \
  --eval eval_out.json \
  --tol 1e-4 \
  --export-submission results/submissions/your-model.submission.json
```

---

## 凍結 v0.7.0 ベンチマーク・パック

| 分割 | ファイルパス | 問題数 | SHA-256 |
| :--- | :--- | :--- | :--- |
| **Core v0.7.0** | `artifacts/forkbench_core_v0.7.json` | 計 200 問（**主要 Base 64 問**） | `bbfaae6ae5823061fce68b4a6fc10dc7e08c71a305e92c1c919ece2cba7f1b07` |
| **Mini v0.7.0** | `artifacts/forkbench_mini_v0.7.json` | 計 42 問（**スモーク Base 12 問**） | `b9cf9a011101c9d0a79c98b1d5e4423daadf5f4e89a42f465b12789d2109312f` |
| **Clean 4×T0 対照** | `artifacts/forkbench_core_clean4t0_32_v0.7.json` | 32 問 | `20c0e1844ea3557e9a0e95abba055951204af60351c39cd4cd04d6fb18777c18` |

---

## リポジトリ構成

```text
SPOF-Bench/
├── .github/                      # CI ワークフロー、PR テンプレート、非公開評価申請テンプレート
├── artifacts/                    # 凍結 v0.7.0 公開パックと自動整合性監査レポート
├── docs/                         # 評価プロトコルおよび提出ガイド
├── results/                      # 検証済み v0.7.0 18 モデル・リーダーボード集計 JSON + CI リプレイ用 submissions/
├── scripts/                      # パック生成、CLI 互換ラッパー（eval_model/run_decision_model/verify_replay）、サイト生成
├── site/                         # 二言語対応静的ウェブサイト（Cloudflare: spof-bench.uairi.org）
├── src/spof_bench/               # 正規パッケージ：シミュレータ、ランオフ評価、レンダラー、Inspect AI・意思決定モデル層
├── src/forkbench/                # 非推奨の v0.7.x 互換シム（spof_bench へ委譲）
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

1. **公開トラック（リプレイ検証済み PR）：** LLM または意思決定モデルプロトコルで `forkbench_core_v0.7.json`（`--groups base`、64 問）を実行し、`verify_replay.py` で `max |ΔV_live - ΔV_replay| == 0.0000` を確認のうえ PR テンプレートから提出します。
2. **非公開ホールドアウト分割：** [Held-Out Evaluation Request](https://github.com/UAIRI/SPOF-Bench/issues/new?template=held_out_eval_request.md) テンプレートから Issue を作成すると、非公開語彙と独立シード（`50,000–59,999`）によるデータ汚染のないサーバー側検証を受けられます。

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
