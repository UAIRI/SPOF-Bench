# SPOF-Bench

[English](README.md) | [简体中文](README.zh-CN.md) | **日本語** | [Français](README.fr.md)

[![Website](https://img.shields.io/badge/Website-spof--bench.uairi.org-2563eb)](https://spof-bench.uairi.org/)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25221039.svg)](https://doi.org/10.5281/zenodo.25221039)
[![PyPI](https://img.shields.io/badge/PyPI-spof--bench-0284c7)](https://pypi.org/project/spof-bench/)
[![Organization](https://img.shields.io/badge/By-UAIRI-0ea5e9)](https://uairi.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-34d399.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue.svg)](pyproject.toml)
[![Inspect AI](https://img.shields.io/badge/Inspect%20AI-Compatible-a78bfa.svg)](src/spof_bench/inspect_adapter.py)
[![Decision Models](https://img.shields.io/badge/Protocol-LLMs%20%2B%20Decision%20Models-14b8a6.svg)](src/spof_bench/decision_model.py)

**SPOF-Bench** は、[UAIRI](https://uairi.org/) が開発・保守する 8 ラウンド制の**シミュレーション経営 AI ベンチマーク**です。**ツール呼び出し型 LLM エージェント**および**単一パス System-1 意思決定モデル（Decision Model）**が、潜在的な単一障害点（SPOF）をどの程度検出し管理できるかを評価します。

表面上は冗長構成に見える 2 社のサードパーティ・ベンダーが、裏側で同一のフォースパーティ上流基盤に依存している場合、1 箇所の障害で両経路が同時に停止します。障害発生後の事後対応を測る従来の SRE ベンチマークとは異なり、SPOF-Bench では契約前に限られた調査予算内で依存関係を検証し、運用中に上流の劣化やリレーのサイレント移行に応じてリスクを再評価しながら、バックアップ追加・早期解約・継続保有のトレードオフを判断する能力を問います。

- **インタラクティブ・リーダーボード、3D トポロジーラボ、60 秒体験版、リプレイ解析：** [spof-bench.uairi.org](https://spof-bench.uairi.org/)
- **プレプリントおよび永久アーカイブ（Zenodo Concept DOI）：** [10.5281/zenodo.25221039](https://doi.org/10.5281/zenodo.25221039)
- **評価プロトコルと指標定義：** [docs/protocol.md](docs/protocol.md)
- **リーダーボード提出ガイド：** [docs/submission_guide.md](docs/submission_guide.md)

---

## Core v0.7.0 Base-64 リーダーボード（検証済み 21 モデル）

主要トラックは **凍結された 64 組のペア問題**（1-Hop D2 32 問 + 2-Hop D3 32 問、Cold Takeover 4 問を含む；各 8 ラウンド；10 個の隠れマルコフ上流コアに均一次数で接続された 30 社の合成ベンダー；1,500 パスのペア・モンテカルロ固定清算ランオフ評価）で構成されます。主要リーダーボードの**全 21 モデル**（ツール呼び出し型 LLM 10 機種 + 対話的調査 Mode A の System-1 意思決定モデル 11 機種；計 `210` ペア、Net Gain `164/164` ペア・Selectivity `168/170` ペアがグローバル BH-FDR `q_210 < 0.05` を通過）は、同一の**調査予算（4–5 回/期、`B = 4/5`）**の下で評価され、決定論的オフライン・リプレイ検証（`max |ΔV_live − ΔV_replay| == 0.0000`）を通過しています。現実的な `22` 通りの ±20%–30% 経済パラメータ摂動（18 モデル基準で計測）では `min Spearman ρ = 0.9959`（`min τ = 0.9739`；LLM 8 機種基準は `ρ = 1.0000` 完全同順、意思決定モデル 10 機種基準は `min ρ = 0.9879`、`1 位 Gemini 4 Neon (Med)`・`2 位 Claude Opus 5.5 (Med)` は極端な現金のみ条件を含む全 23 条件で完全不変、`min ρ = 0.9835`）を維持します。

[![SPOF-Bench v0.7.0 Core Base-64 リーダーボード](https://raw.githubusercontent.com/UAIRI/SPOF-Bench/main/assets/spof_bench_v07_leaderboard.png)](https://spof-bench.uairi.org/)

> **詳細なインタラクティブ・リーダーボード、分割フィルター（`All / 1-Hop / 2-Hop / Cold`）、3D トポロジーラボ、60 秒体験版、リプレイ解析はこちら：**
> **[https://spof-bench.uairi.org/](https://spof-bench.uairi.org/)**

---

## 意思決定モデル評価プロトコル（System-1 Decision Model）

非自己回帰型の **System-1 意思決定モデル**（`Perplexity Decider V1.2`、`Clef 2`、`Drex Max Finance`、`Liquid d1.3-ultra`、`Gemini Decision 2`、`Clef Flash`、`Gemini Decision 1`、`Jev-1.14.0`、`Jev-1.13.0`、`Microsoft-Decision-1.1`、`GPT-6 Luna Decisions`）は、思考の連鎖（CoT）を生成せず、単一フォワードパス（中央値レイテンシ約 100–800 ms、対話的調査 64 問あたり `$0.37–$4.44`、フルコンテキスト対照 `$0.12–$1.58`）で型付き閉集合スキーマの校正確率を直接出力します。

SPOF-Bench は、**OpenRouter Decisions API**（`/api/alpha/decisions`）および **TypeSafe Jev**（`/v1/systemone`）の双方に対応するベンダー中立アダプタ（[src/spof_bench/decision_model.py](src/spof_bench/decision_model.py)）とインストール済み CLI ランナー（`spof-bench-dm`、互換ラッパーは [scripts/run_decision_model.py](scripts/run_decision_model.py)）を提供します。

- **公式同一予算プロトコル（`Interactive Mode A`、`--interactive`）：** 各ラウンドでツール呼び出し型 LLM と同一の調査予算（1-Hop 4 回 / 2-Hop 5 回）内で調査文書を逐次選択し、外部ソルバーや CoT を一切使わずに閉集合アクション（`next_posture`、候補契約ごとの `reject / accept / accept_with_redundancy`、既存契約ごとの `keep / mitigate / early_exit`）を直接出力します。
- **フルコンテキスト上限アブレーション（`Mode A · Full-Context`、`--interactive` 省略）：** 全開示書を一括提示（調査 0 回）して各モデルの**情報レント**（`ΔV_FullCtx − ΔV_Interactive`）および 2-Hop 文脈妨害を測定します。結果は `results/submissions_fullctx/` に保存され、ウェブサイトの `Decision Models · Full-Ctx (11)` タブで比較できます。
- **校正診断プローブ（`Mode B · Belief Optimizer`、`--mode belief_optimizer`）：** 二値リスク確率（`p_fake`、`p_deg`）を対話的またはフルコンテキストで照会し、CoT なしのマルチホップ識別性能（AUROC）と低頻度事象の経済校正誤差（ECE）を分離計測します。

### 主な実証結果

1. **フロンティア LLM の 2-Hop 耐性と同一予算 21 モデル首位：** 同一の調査予算（`B = 4/5`）の下で、フロンティア推論 LLM が純資産トップ 3 を独占します。`Gemini 4 Neon (Med)` は 1-Hop（`+$534.0k`）から 2-Hop（`+$516.7k`）までほぼ無減衰で全 21 モデル首位 `+$525.3k ± 61.7k`（`Claude Opus 5.5` に `+$106.1k` [$p_{\mathrm{Holm}} = 0.0230$]、`Qwen4-Max` に `+$139.0k` [$p_{\mathrm{Holm}} = 0.0013$]、対話型 `Perplexity Decider V1.2` に `+$139.6k` [$p_{\mathrm{Holm}} = 0.0019$]、`Meta Muse Ember 1.1` に `+$182.0k` [$p_{\mathrm{Holm}} = 0.0004$]、`DeepSeek-V4.1-Flash-1214` に `+$187.0k` [$p_{\mathrm{Holm}} = 0.0002$]、`GPT-6.3-Astra` に `+$218.8k` [$p_{\mathrm{Holm}} = 0.0001$]）を達成し、サイレント移行再調査率（`81.6%`）でも首位を維持します。一方、OpenRouter 無料枠（`$0.00`）の `Meta Muse Ember 1.1`（7 位、`+$343.4k`）が能動損切り再現率で全 21 モデル首位（`47.7%`、`Gemini 4 Neon` の `46.2%` を上回る）かつ Cold Takeover 2 位（`+$125.5k`）を獲得し、バックアップ選択性では対話型 `Perplexity Decider V1.2`（`+69.8pp`）、`Gemini Decision 2`（`+65.2pp`、一次資料 `100.0%`）、`Drex Max Finance`（`+61.2pp`、一次資料 `100.0%`）がトップ 3 を占めます。
2. **低コスト System-1 モデルの健闘、情報レント、そして 2-Hop 文脈妨害の発見：** 64 問わずか `$0.37`（`Gemini 4 Neon` の約 `1/138`）の対話型 `Perplexity Decider V1.2`（`+$385.7k ± 67.4k`、一次資料 `99.8%`）は 3 位 `Qwen4-Max` とほぼ同点（`-$0.6k`, $p = 0.988$）に達し、対話型 `Clef 2`（`+$355.0k`、一次資料 `99.2%`）は CoT なしでツール呼び出し型 LLM の過半数を上回ります。フルコンテキストとの比較では `Liquid d1.3-ultra`（`+$144.1k`, $p = 3.7 \times 10^{-5}$）、`Gemini Decision 2`（`+$113.3k`, $p = 0.0004$）、`Drex Max Finance`（`+$62.7k`, $p = 0.028$）に大きな情報レントが現れる一方、**意思決定モデル 11 機種中 5 機種が 2-Hop D3 でフルコンテキスト（50 文書一括）より予算付き調査（`B = 5`）で高得点を記録**しました（`Clef 2` D3 `+$42.7k`、`Clef Flash` D3 `+$41.8k`・総合 `+$11.3k`、`Gemini Decision 1` D3 `+$50.7k`、`Microsoft-Decision-1.1` D3 `+$53.4k`、`GPT-6 Luna Decisions` D3 `+$126.7k`・総合 `+$102.4k` [$p = 1.6 \times 10^{-7}$]、ただし Do-Nothing より依然 `-$45.8k` [$p = 0.0061$]）。
3. **`Claude Opus 5.5 (Med)`（2 位 `+$419.2k`）と `GPT-6.3-Astra (Med)`（9 位 `+$306.5k`）：トークン効率 vs. 積極受注の罠：** `Claude Opus 5.5` は出力わずか `1.06M`（思考 `0.52M`：`Gemini 4 Neon` の `1/6.8`）で全 21 モデル真バックアップ獲得率首位（`95.5%`）と Cold Takeover 首位（`+$155.1k`、第 51 局 `+$727.0k`）を達成。`GPT-6.3-Astra` は LLM 最小トークン量（`10.0M`）で能動損切り精度首位（`88.0%`、`132/150`）を取りながら、`79.5%` 積極受注（Cold Takeover `-$256.0k`）とリレー再調査 `6.2%` が響き 2-Hop（`+$218.5k`）で失速します。
4. **診断と実行の乖離、Cold Takeover 逆転、世代解像度：** `DeepSeek-V4.1-Flash-1017 (isoquant)` は高い選択性（`+50.1pp`）ながら能動損切り `7.4%` に留まり `Qwen4-Max`（`+$386.3k`、`42.0%`）に後れを取る一方、公式新版 `DeepSeek-V4.1-Flash-1214`（8 位、`+$338.4k`、オフピーク `$7.08`）は能動損切り再現率を 3.7 倍の `27.6%`（精度 `65.3%`）、1-Hop を `+$421.4k` へ引き上げ、無料枠の `Meta Muse Ember 1.1`（7 位、`+$343.4k`）は全モデル首位の能動損切り再現率（`47.7%`）を示します。同一予算の Cold Takeover 4 局でプラス収支となったのは全 21 モデル中 5 機種（`Claude Opus 5.5` `+$155.1k`、`Meta Muse Ember 1.1` `+$125.5k`、`Gemini 4 Neon` `+$111.3k`、`Perplexity Decider V1.2` `+$71.0k`、`GLM-5.4` `+$12.4k`）です。同系列間では `Gemini Decision 1 → Gemini Decision 2` を `+$306.8 ± 37.1k`（$p = 1.2 \times 10^{-11}$、`55/64` 勝、`+$242.8k`、`$1.52`）、`Clef Flash → Clef 2` を `+$248.4k`（$p = 1.6 \times 10^{-8}$、`50/64` 勝）、`Jev-1.13.0 → 1.14.0` を `+$104.1 ± 18.4k`（$p = 4.0 \times 10^{-7}$、`46/64` 勝）で明瞭に分離します。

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

デフォルトで再現用トランスクリプトを含む `.eval` ログを `logs/` 配下に保存します：

```bash
# 12 問スモークテスト
inspect eval spof_bench/spofbench_mini_v07 --model openai/your-model

# 64 問公式リーダーボード評価
inspect eval spof_bench/spofbench_core_v07 --model openai/your-model
# Wheel 互換エイリアス: inspect eval forkbench/spofbench_core_v07 --model openai/your-model

# 168 問 Core Stress v0.7.2 コンパニオンパック
inspect eval spof_bench/spofbench_core_stress_v07 --model openai/your-model
```

#### Option B — ネイティブ CLI（チェックポイント再開対応）

OpenAI 互換 API（OpenAI、OpenRouter、DeepSeek、DashScope 等）、Anthropic、Google Gemini に対応しています。トランスクリプトはデフォルトで保存され、タイムスタンプ付きの出力ファイルとチェックポイントが `logs/` 配下に自動作成されます：

```bash
spof-bench \
  --pack core --groups base \
  --provider openai --model your-model \
  --max-tool-rounds 12 --workers 8
```

#### Option C — 意思決定モデル統一プロトコル（System-1 Decision Model）

主要リーダーボードの**同一予算 Interactive Mode A（`--interactive`、`B = 4/5` 回/期、64 問 `$0.37–$4.44`）**で評価します（`--interactive` を省略するとフルコンテキスト上限アブレーション `$0.12–$1.58` を実行）。トランスクリプト、チェックポイント、出力はデフォルトで `logs/` に保存されます：

```bash
# OpenRouter Decisions API（OPENROUTER_API_KEY が必要）— 主要 Interactive Mode A
spof-bench-dm \
  --provider openrouter --model perplexity/pplx-decider-v1.2 \
  --interactive \
  --pack core --groups base --workers 8

# TypeSafe Jev System One API（TYPESAFE_API_KEY が必要）— 主要 Interactive Mode A
spof-bench-dm \
  --provider jev --model jev-latest \
  --interactive \
  --pack core --groups base --workers 8
```

### 3. 決定論的オフライン・リプレイ検証

リーダーボード提出前に、PR CI と同じ `--strict-submission` を付けて凍結パックとの評価誤差が厳密に `0.0000` であることを確認し、軽量な CI 検証用ファイル（約 300 KB）を出力してください。Inspect AI ログの場合は、デフォルトの `logs/<run>.eval` に `--export-submission` を併用してリプレイから必須の `profile` を生成します（数 MB の生トランスクリプトや `.ckpt.jsonl` ファイルは git にコミットしないでください）：

```bash
# ネイティブ CLI / 意思決定モデルの JSON ログ（デフォルトで logs/ に出力）
spof-bench-verify \
  --pack core \
  --eval logs/<run>/eval_<run>.json \
  --strict-submission \
  --export-submission results/submissions/your-model.submission.json

# Inspect AI の .eval ログ（デフォルトで logs/*.eval に出力；--export-submission で profile を補完）
spof-bench-verify \
  --pack core \
  --eval logs/<run>.eval \
  --strict-submission \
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
├── results/                      # 検証済み v0.7.0 21 モデル・リーダーボード集計 JSON + CI リプレイ用 submissions/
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

1. **公開トラック（リプレイ検証済み PR）：** `spof-bench`、`spof-bench-dm`、または Inspect AI（ログはデフォルトで `logs/` に出力）で `core`（`--groups base`、64 問）を実行し、`spof-bench-verify --pack core --eval logs/<run>/eval_<run>.json --strict-submission --export-submission results/submissions/<model>.submission.json`（Inspect AI は `--eval logs/<run>.eval`）で `max |ΔV_live - ΔV_replay| == 0.0000` を確認のうえ PR テンプレートから提出します。
2. **非公開ホールドアウト分割：** [Held-Out Evaluation Request](https://github.com/UAIRI/SPOF-Bench/issues/new?template=held_out_eval_request.md) テンプレートから Issue を作成すると、非公開語彙と独立シード（`50,000–59,999`）によるデータ汚染のないサーバー側検証を受けられます。

---

## Cited By（外部引用）

SPOF-Bench を引用している外部記事・論文・資料一覧（[spof-bench.uairi.org/cited-by.html](https://spof-bench.uairi.org/cited-by.html) · [docs/citations.md](docs/citations.md)）：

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
