# SPOF-Bench (v0.7.0)

[English](README.md) | [简体中文](README.zh-CN.md) | **日本語** | [Français](README.fr.md)

[![Website](https://img.shields.io/badge/Website-spof--bench.uairi.org-2563eb)](https://spof-bench.uairi.org/)
[![Organization](https://img.shields.io/badge/By-UAIRI-0ea5e9)](https://uairi.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-34d399.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue.svg)](pyproject.toml)
[![Inspect AI](https://img.shields.io/badge/Inspect%20AI-Compatible-a78bfa.svg)](src/forkbench/inspect_adapter.py)
[![Decision Models](https://img.shields.io/badge/Protocol-LLMs%20%2B%20Decision%20Models-14b8a6.svg)](src/forkbench/decision_model.py)

**SPOF-Bench** は、[UAIRI](https://uairi.org/) が開発・保守する 8 ラウンド制の**シミュレーション経営 AI ベンチマーク**です。**ツール呼び出し型 LLM エージェント**および**単一パス System-1 意思決定モデル（Decision Model）**が、潜在的な単一障害点（SPOF）をどの程度検出し管理できるかを評価します。

表面上は冗長構成に見える 2 社のサードパーティ・ベンダーが、裏側で同一のフォースパーティ上流基盤に依存している場合、1 箇所の障害で両経路が同時に停止します。障害発生後の事後対応を測る従来の SRE ベンチマークとは異なり、SPOF-Bench では契約前に限られた調査予算内で依存関係を検証し、運用中に上流の劣化やリレーのサイレント移行に応じてリスクを再評価しながら、バックアップ追加・早期解約・継続保有のトレードオフを判断する能力を問います。

- **インタラクティブ・リーダーボード、3D トポロジーラボ、60 秒体験版、リプレイ解析：** [spof-bench.uairi.org](https://spof-bench.uairi.org/)
- **評価プロトコルと指標定義：** [docs/protocol.md](docs/protocol.md)
- **リーダーボード提出ガイド：** [docs/submission_guide.md](docs/submission_guide.md)

---

## Core v0.7.0 Base-64 リーダーボード（検証済み 9 モデル）

主要トラックは **凍結された 64 組のペア問題**（1-Hop D2 32 問 + 2-Hop D3 32 問、引き継ぎメモなしの Cold Takeover 4 問を含む；各 8 ラウンド；10 個の隠れマルコフ上流コアに均一次数で接続された 30 社の合成ベンダー；1,500 パスのペア・モンテカルロ固定清算ランオフ評価）で構成されます。全モデルの記録は決定論的オフライン・リプレイ検証（`max |ΔV_live − ΔV_replay| == 0.0000`）を通過しており、極端な現金のみ評価を含む `23` 通りの経済パラメータ摂動すべてで 9 モデルの順位は完全に一致します（Spearman $\rho = 1.0000$）。

### 評価済みモデル（ツール呼び出し LLM 5 種 + 意思決定モデル 4 種）

| 順位 | モデル | パラダイム | 純利益 `Base ΔV` ($k ± SE) | バックアップ選択性 *(共同主指標)* | 能動的損切り率 *(プロセス)* | 1-Hop (32) | 2-Hop (32) | Cold (4) | 一次資料率 / プロトコル | 解約 / 補強 |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | **Qwen4-Max** | Tool LLM | **+$386.3 ± 67.0** | +48.2pp | **42.0%** | **+$428.8** | **+$343.8** | -$53.7 | **93.0%** | 76 / 189 |
| **2** | **`DeepSeek-V4.1-Flash-1017 (isoquant)`** | Tool LLM | **+$353.3 ± 65.6** | **+50.1pp** | 7.4% | +$385.4 | +$321.1 | -$119.5 | 83.2% | 8 / 42 |
| **3** | **GLM-5.4 (high)** | Tool LLM | **+$275.5 ± 71.7** | +34.8pp | 6.0% | +$352.6 | +$198.4 | **+$12.5** | 66.3% | 10 / 38 |
| **4** | **Qwen4-35B-A3B** | Tool LLM | **+$216.9 ± 63.7** | +32.9pp | 3.4% | +$300.8 | +$133.0 | -$197.3 | 77.9% | 0 / 25 |
| **5** | **Clef Flash** *(9B, Apache-2.0)* | **Decision Model** | **+$95.3 ± 47.8** | +33.2pp | 25.0% | +$173.7 | +$16.9 | -$208.5 | Full-Ctx (~$0.20) | 31 / 444 |
| **6** | **Qwen-Max (non-R)** | Tool LLM | **-$20.8 ± 55.3** | +41.2pp | 1.9% | +$1.9 | -$43.4 | -$421.1 | 13.0% | 15 / 124 |
| **7** | **Jev-1.14.0** | **Decision Model** | **-$84.4 ± 35.9** | +15.4pp | **82.2%** | -$74.6 | -$94.1 | -$241.9 | Full-Ctx (~$0.23) | 1 / 327 |
| **8** | **Jev-1.13.0** | **Decision Model** | **-$199.8 ± 29.2** | +4.2pp | 65.8% | -$176.3 | -$223.3 | -$245.8 | Full-Ctx (~$0.21) | 0 / 260 |
| **9** | **Microsoft-Decision-1.1** | **Decision Model** | **-$218.6 ± 32.8** | +4.4pp | 69.7% | -$104.9 | -$332.4 | -$349.3 | Full-Ctx (~$0.22) | 5 / 377 |

### 対照・参照ポリシー（非 LLM ベースライン）

| ポリシー | 純利益 ($k) | 1-Hop (32) | 2-Hop (32) | 役割 |
| :--- | :---: | :---: | :---: | :--- |
| *Balanced-Ref* | *+$726.3* | *+$748.7* | *+$704.0* | 全グラフ参照ポリシー（理論上限の証明ではない） |
| *FullRef* | *+$453.4* | *+$485.0* | *+$421.8* | バランス受注下の全グラフ参照ポリシー |
| *FairRef (ルールボット)* | *+$265.0* | *+$301.7* | *+$228.3* | 同一調査予算下の決定論的ルール（選択性 `+43.0pp`） |
| *SmallLLM SingleDoc* | *+$135.4* | *+$169.6* | *+$101.2* | 調査なし単一文書対照（選択性 `0.0pp`；ショートカット検証） |
| *Surface-Scorecard* | *+$117.5* | *+$122.6* | *+$112.4* | 依存関係を見ない表面特徴ヒューリスティック |
| *Do-Nothing (全却下)* | *-$251.5* | *-$228.4* | *-$274.6* | 全案件を却下し既存契約の劣化により損失 |
| *OverCautious (全補強)* | *-$291.5* | *-$273.1* | *-$310.0* | 全案件に有料バックアップを付与し費用で赤字化 |

---

## 意思決定モデル評価プロトコル（System-1 Decision Model）

非自己回帰型の **System-1 意思決定モデル**（`Clef Flash`、`Jev-1.14.0`、`Jev-1.13.0`、`Microsoft-Decision-1.1`）は、思考の連鎖（CoT）を生成せず、単一フォワードパス（中央値レイテンシ約 100–800 ms、64 問あたり `$0.20–$0.23`）で型付き閉集合スキーマの校正確率を直接出力します。

SPOF-Bench は、**OpenRouter Decisions API**（`/api/alpha/decisions`）および **TypeSafe Jev**（`/v1/systemone`）の双方に対応するベンダー中立アダプタ（[src/forkbench/decision_model.py](src/forkbench/decision_model.py)）と CLI ランナー（[scripts/run_decision_model.py](scripts/run_decision_model.py)）を提供します。

- **公式スコアボード・プロトコル（`Mode A · Full-Context Direct Action Head`、デフォルト）：** 各ラウンドで現在状態と全ベンダー開示書・リレー仕様書を一括提示し、外部ソルバーや手書きルールを一切使わずに閉集合アクション（`next_posture`、候補契約ごとの `reject / accept / accept_with_redundancy`、既存契約ごとの `keep / mitigate / early_exit`）を直接選択します。
- **校正診断プローブ（`Mode B · Belief Optimizer`、`--mode belief_optimizer`）：** 二値リスク確率（`p_fake`、`p_deg`）を対話的またはフルコンテキストで照会し、CoT なしのマルチホップ識別性能（AUROC）と低頻度事象の経済校正誤差（ECE）を分離計測します。

### 主な実証結果

1. **リスク認識とポートフォリオ制御の乖離：** `DeepSeek-V4.1-Flash-1017 (isoquant)` はバックアップ選択性で首位（`+50.1pp`）ながら能動的損切りは `7.4%` に留まり、`Qwen4-Max` が `42.0%` の能動的損切り（早期解約 76 回、補強 189 回）で純利益首位（`+$386.3k`）を獲得しました。第 38 局（`CORE_V07_038_D3_BASE`）では両モデルとも第 11 期に共通上流 `Fjord-Ledger-Store` を特定したものの、第 15 期の障害後に `Qwen4-Max` が即座に解約して `+$781.5k` で終えた一方、`GLM-5.4` は介入ゼロで `+$199.1k` に留まりました。
2. **Cold Takeover での順位逆転：** 引き継ぎメモなしの 4 局では、初手から `strict` 姿勢へ絞った `GLM-5.4` が 9 モデル中唯一のプラス（`+$12.5k`；第 51 局で `+$121.8k` 対 `Qwen4-Max -$517.3k`）を記録しました。
3. **オープンウェイト 9B `Clef Flash` が商用モデルと非推論 LLM を上回る：** 64 問わずか約 `$0.20` で、`Clef Flash`（`+$95.3k`）は非推論 `Qwen-Max` に `+$116.1k` の有意差（$p_{\mathrm{Holm}} = 0.0071$、`44/64` 勝）で勝利し、`Jev-1.14.0`（`+$179.7k` 差）や `Microsoft-Decision-1.1`（`+$313.9k` 差）も上回りました。他 3 種が 97–98% のラウンドで `strict` 拒絶に固着したのに対し、`Clef Flash` は `balanced`・有料バックアップ・早期解約の全行動空間を活用しています。
4. **マイナーバージョン解像度と AUROC 対 ECE ギャップ：** `Jev-1.13.0 → 1.14.0` の世代差を `+$115.5 ± 20.2k`（$t = 5.71, p = 3.2 \times 10^{-7}$、`49/64` 勝）で明瞭に分離します。Mode B 診断では `Jev-1.14.0` が CoT なしで `0.9996`（1-Hop）/ `0.9964`（2-Hop）の調査済み AUROC（未調査ペアは `0.5038` でショートカット不在を実証）を達成する一方、希少故障（発生率 `1.66%`）に対する陰性クラス確率の過大評価（`ECE = 0.1572`）が `708` 件の誤報ヘッジを誘発し赤字につながることを示しました。

---

## クイックスタート

### 1. インストール

```bash
git clone https://github.com/UAIRI/SPOF-Bench.git
cd SPOF-Bench
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[inspect,dev]"

# インストール・凍結パック整合性・意思決定モデルプロトコルの検証（43 テスト）
pytest -q
```

> **パッケージ名前空間について：** 凍結された v0.7.0 パックの SHA-256 ハッシュおよびリプレイ完全再現性を維持するため、内部 Python パッケージ名は `forkbench` を保持しています。

### 2. 評価の実行

#### Option A — UK AISI Inspect AI（ツール呼び出し LLM、推奨）

```bash
# 12 問スモークテスト
inspect eval src/forkbench/inspect_adapter.py@spofbench_mini_v07 \
  --model openai/your-model

# 64 問公式リーダーボード評価
inspect eval src/forkbench/inspect_adapter.py@spofbench_core_v07 \
  --model openai/your-model
```

#### Option B — ネイティブ CLI（チェックポイント再開対応）

OpenAI 互換 API（OpenAI、OpenRouter、DeepSeek、DashScope 等）、Anthropic、Google Gemini に対応しています：

```bash
PYTHONPATH=src python -m forkbench.cli \
  --pack artifacts/forkbench_core_v0.7.json --groups base \
  --provider openai --model your-model \
  --max-tool-rounds 12 --workers 8 \
  --checkpoint artifacts/ckpt_core_base64.jsonl \
  --save-transcripts --out artifacts/eval_out.json
```

#### Option C — 意思決定モデル統一プロトコル（System-1 Decision Model）

標準化された **Mode A フルコンテキスト閉集合ポリシー** で意思決定モデルを評価します（64 問で約 `$0.20`）：

```bash
# 無料オフライン Mock スモークテスト
PYTHONPATH=src python scripts/run_decision_model.py \
  --provider mock --max-items 2 --out /tmp/dm_smoke.json

# OpenRouter Decisions API（例: cloudflare/clef-flash, microsoft/microsoft-decision-1.1）
export OPENROUTER_API_KEY="sk-or-..."
PYTHONPATH=src python scripts/run_decision_model.py \
  --provider openrouter --model cloudflare/clef-flash \
  --pack artifacts/forkbench_core_v0.7.json --groups base \
  --workers 8 --checkpoint artifacts/ckpt_clef.jsonl \
  --save-transcripts --out artifacts/eval_clef_core_base64.json

# TypeSafe Jev System One API（例: jev-latest, jev-1.13.0）
export TYPESAFE_API_KEY="..."
PYTHONPATH=src python scripts/run_decision_model.py \
  --provider jev --model jev-latest \
  --pack artifacts/forkbench_core_v0.7.json --groups base \
  --workers 8 --checkpoint artifacts/ckpt_jev.jsonl \
  --save-transcripts --out artifacts/eval_jev_core_base64.json
```

### 3. 決定論的オフライン・リプレイ検証

リーダーボード提出前に、凍結パックとの評価誤差が厳密に `0.0000` であることを確認してください：

```bash
PYTHONPATH=src python scripts/verify_replay.py \
  --pack artifacts/forkbench_core_v0.7.json \
  --eval artifacts/eval_out.json \
  --tol 1e-4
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
├── results/                      # 検証済み v0.7.0 9 モデル・リーダーボード集計 JSON
├── scripts/                      # パック生成、LLM・意思決定モデルランナー、リプレイ検証、サイト生成
├── site/                         # 二言語対応静的ウェブサイト（Cloudflare: spof-bench.uairi.org）
├── src/forkbench/                # シミュレータ、ランオフ評価、レンダラー、Inspect AI・意思決定モデル層
├── tests/                        # 43 件のユニット・リプレイ整合性・意思決定プロトコルテスト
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
@misc{spofbench2026,
  title  = {SPOF-Bench: Counterfactual State-Forking Evaluation of Multi-Hop Fourth-Party Risk Across LLM Agents and Decision Models},
  author = {UAIRI SPOF-Bench Contributors},
  year   = {2026},
  note   = {v0.7.0 frozen packs, Inspect AI adapter, unified System-1 Decision Model protocol, and deterministic replay suite},
  url    = {https://spof-bench.uairi.org/}
}
```
