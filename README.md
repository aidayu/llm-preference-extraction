# LLM Preference Extraction

**独自の3軸嗜好スキーマに基づき、対話からユーザー嗜好を構造化抽出し、知識グラフを構築するパイプライン**

Liking（快楽的嗜好）/ Wanting（動機的嗜好）/ Need（実利的嗜好）の3軸スキーマを設計し、LLM による Few-shot + Chain-of-Thought 抽出と暗黙的嗜好推論を組み合わせて、対話データからユーザー嗜好を知識グラフとして構造化します。5つのモデル（GPT-5.2 / GPT-4o / GPT-4o-mini / Gemma3:27b / Llama3.1:8b）を用いた定量評価により抽出精度を多角的に検証しています。

![提案手法](docs/images/method_graph.png)

---

## Demo Notebooks
コードを読む前に、実際のデータ処理フローと評価分析を Notebook で確認できます。

- **[01_demo_pipeline.ipynb](notebooks/01_demo_pipeline.ipynb)** :
  - **対話データ → 知識グラフ** への変換プロセスを可視化したデモ。
  - 実際のETLフロー（抽出・推論・構築）と生成されるグラフ構造を確認できます。

- **[02_result_analysis.ipynb](notebooks/02_result_analysis.ipynb)** :
  - 5つのモデル（GPT-5.2 / 4o / Llama3 等）を用いた **定量評価（F1 Score, Accuracy）** の詳細分析。
  - モデルごとの強み・弱みの統計的評価。

## 特徴

- **3軸嗜好スキーマ** — Liking / Wanting / Need の体系で嗜好を分類し、sub_axis・polarity・intensity・context を付与
- **Few-shot + CoT 抽出** — Chain-of-Thought 推論を伴う Few-shot プロンプトで明示的嗜好を構造化抽出
- **暗黙的嗜好推論** — 対話に直接現れない嗜好を LLM で推論し、元の発話と紐づけ
- **知識グラフ構築** — 抽出結果を `(user, relation, entity)` トリプレットに変換
- **多角的評価フレームワーク** — Entity / Axis / Polarity / Intensity / Context の各指標で Micro・Macro・Weighted F1 を算出

---

## 評価結果

DailyDialog コーパスから選定した対話データと、独自アノテーションによる ground truthを用いて、5モデルの抽出精度を比較しています。

### Macro F1 モデル間比較

![Macro F1 モデル間比較](reports/figures/comparison_results_macrof1_comparison.png)

| Model | Entity | Axis | H-Axis | Polarity | Intensity | Context | Perfect |
|-------|--------|------|--------|----------|-----------|---------|---------|
| **gpt-5.2** | **0.664** | **0.653** | **0.653** | **0.715** | 0.520 | 0.517 | **0.192** |
| gpt-4o | 0.594 | 0.540 | 0.440 | 0.660 | **0.569** | 0.507 | 0.157 |
| gpt-4o-mini | 0.530 | 0.406 | 0.419 | 0.556 | 0.472 | 0.381 | 0.096 |
| gemma3:27b | 0.597 | 0.498 | 0.448 | 0.632 | 0.389 | 0.491 | 0.131 |
| llama3.1:8b | 0.559 | 0.453 | 0.323 | 0.654 | 0.226 | 0.460 | 0.070 |

### 階層的嗜好軸評価 (Macro)

Axis → Sub-Axis の階層構造を考慮した Hierarchical Precision / Recall / F1 です。

![階層的嗜好軸評価](reports/figures/hierarchical_axis_macro_prf_hierarchical.png)

| Model | hP | hR | hF1 |
|-------|-----|-----|------|
| **gpt-5.2** | **0.733** | **0.630** | **0.653** |
| gpt-4o | 0.535 | 0.407 | 0.440 |
| gpt-4o-mini | 0.488 | 0.397 | 0.419 |
| gemma3:27b | 0.506 | 0.432 | 0.448 |
| llama3.1:8b | 0.401 | 0.299 | 0.323 |

---

## 知識グラフ出力例

対話から構築された KG トリプレットの例:

```json
{
  "head": "user00",
  "relation": "liking__stimulation",
  "tail": "ジャグリング",
  "type": "explicit",
  "attributes": {
    "polarity": "positive",
    "intensity": "medium",
    "context_tags": [],
    "original_mention": "ジャグリングはできる技を増やす事自体楽しいし, サークルメンバーとの交流も魅力の一つ."
  }
}
```

```json
{
  "head": "user00",
  "relation": "implicit_preference",
  "tail": "友人との交流を重視する傾向がある",
  "type": "implicit",
  "attributes": {
    "original_mention": "お金はあまり使っておらず, 強いて言えば友人との外食に使っている."
  }
}
```

---

## 対話アプリ

上記の嗜好抽出パイプラインを活用した、Streamlit ベースのインタビュー対話システムです。ユーザーとの対話を通じて嗜好を収集し、知識グラフとして蓄積します。

![対話アプリ画面](docs/images/image.png)

```bash
make app    # http://localhost:8501
```

---

## セットアップ

**必要環境**: Python ≥ 3.11 / [uv](https://docs.astral.sh/uv/) / OpenAI API Key または Ollama

```bash
git clone <repository-url>
cd llm-preference-extraction

# 環境構築 (uv)
make setup
source .venv/bin/activate

# .env に OPENAI_API_KEY を設定
cp .env.example .env
# .env を編集し、自分の OpenAI API Key を記入してください

# 環境チェック
make verify
```

> [!NOTE]
> Ollama のモデル (Gemma3:27b / Llama3.1:8b) を使用する場合は、別途 [Ollama](https://ollama.com/) のインストールとモデルの取得が必要です。
> ```bash
> ollama serve
> ollama pull gemma3:27b
> ollama pull llama3.1:8b
> ```

---

## クイックスタート (test.json)

最小構成で動作確認する手順です。`data/ground_truth/test.json` が既定で使われます。

```bash
# 抽出 (OpenAI / Ollama どちらも可)
make extract MODEL=gpt-4o-mini

# 評価: 直近の結果ファイルを指定
make evaluate RESULTS_PATH=data/results/raw/experiments/gpt-4o-mini/experiment_results_YYYYMMDD_HHMMSS.json

# 図の生成: 同じ RESULTS_PATH を渡すと評価CSVを自動検出してグラフ化
make plot RESULTS_PATH=data/results/raw/experiments/gpt-4o-mini/experiment_results_YYYYMMDD_HHMMSS.json
```

## フル再現 (DailyDialog 全量)

```bash
# 全量データで抽出
make extract MODEL=gpt-5.2 DATASET=data/ground_truth/dailydialog_annotated_integrated.json

# 評価
make evaluate RESULTS_PATH=data/results/raw/experiments/gpt-5.2/experiment_results_YYYYMMDD_HHMMSS.json
```

## 実験パイプライン

```bash
# 1. 使用するモデルを選んで抽出（いずれか1つを実行）
make extract                       # デフォルト: gpt-4o-mini (test.json)
make extract MODEL=gpt-4o         # または他のモデルを指定
# 利用可能なモデル: gpt-5.2 / gpt-4o / gpt-4o-mini / gemma3:27b / llama3.1:8b

# 2. 評価・可視化
make evaluate RESULTS_PATH=...           # Ground Truth と比較評価
make plot RESULTS_PATH=...               # 評価CSVを自動検出してグラフ化 → reports/figures/

# オプション: 評価CSVを直接指定する場合
make plot CSV_PATH=data/results/raw/evaluations/<model>/<timestamp>/evaluation_*.csv

# オプション: モデル比較グラフを生成する場合（summary CSV を使用）
make plot CSV_PATH=data/results/summary/comparison_results_macrof1.csv PLOT_COMPARE=1
```

## 発話ごとの抽出

`make extract` は、対話を丸ごと 1 回で LLM に渡します。長い会話では、ユーザーの発話を 1 件ずつ渡して抽出することもできます。プロンプトの定義・規則・見本とスキーマは対話ごとの抽出と同じで、変わるのは「この発話だけから抽出する」と伝える文だけです。

### コードから使う

```python
from llm_preference_extraction.extractors import (
    build_extraction_prompt,
    create_client,
    extract_preferences_per_utterance,
    load_schema,
)

conversation = [
    {"role": "user", "content": "I went to a hot pot place yesterday."},  # 0
    {"role": "assistant", "content": "How was it?"},                      # 1
    {"role": "user", "content": "I loved it!"},                           # 2
]

result = extract_preferences_per_utterance(
    client=create_client(base_url="http://localhost:11434/v1"),  # OpenAI API なら create_client()
    model_name="qwen3.8:27b",
    dialogue_history=conversation,
    dialogue_id=0,
    system_prompt=build_extraction_prompt(),
    schema=load_schema(),
    context_size=4,  # 参考に渡す直前の会話の件数（既定 4）
)
```

この会話では、ユーザーの発話が 2 件あるので LLM を 2 回呼びます。2 回目に渡す文は次のとおりです。

```
Extract preference from the TARGET utterance only.
The CONTEXT is the earlier part of the dialogue. Use it only to understand what words such as "it" or "that" in the TARGET utterance refer to. Do not extract preferences from the CONTEXT.

CONTEXT:
User: I went to a hot pot place yesterday.
System: How was it?

TARGET utterance:
User: I loved it!
```

結果は 1 つの dict にまとまります（値は例）。

```python
{
    "dialogue_id": 0,
    "user_id": "user",
    "preferences": [
        {"utterance_index": 2, "entity": "hot pot", "combined_axis": "liking__aesthetic_sensory",
         "polarity": "positive", "intensity": "high", "context_tags": [], "original_mention": "I loved it"},
    ],
    "utterances": [
        {"utterance_index": 0, "utterance": "I went to a hot pot place yesterday.", "chain_of_thought": "..."},
        {"utterance_index": 2, "utterance": "I loved it!", "chain_of_thought": "..."},
    ],
    "failed_utterances": [],
}
```

- `utterance_index` は、渡した会話の中での位置です。0 から始まり、システムの発話も数えます。
- 抽出に失敗した発話は `failed_utterances` に位置が入り、`utterances` の該当する要素に `error` が付きます。残りの発話の抽出は続きます。
- 同じ嗜好が複数の発話に出てきたときは、まとめずに両方を残します。
- `role` が `user` 以外の発話は、すべて `System:` として参考に渡します。人物紹介のように会話ではない文は、除いてから渡してください。

発話 1 件だけを抽出するときは `extract_preferences_from_utterance` を使います。発話どうしの抽出は互いに独立なので、並列に呼び出せます。

```python
result = extract_preferences_from_utterance(
    client, model_name, utterance="I loved it!", dialogue_id=0,
    system_prompt=system_prompt, schema=schema,
    context=conversation[:2],  # この発話より前の会話。末尾の context_size 件だけを使う
)
```

### 実験スクリプトで使う

```bash
make extract MODEL=qwen3.8:27b DATASET=data/ground_truth/dailydialog_annotated_integrated.json UNIT=utterance
make extract MODEL=qwen3.8:27b DATASET=data/ground_truth/dailydialog_annotated_integrated.json UNIT=utterance CONTEXT_SIZE=2
```

`UNIT` を指定しなければ、今までどおり対話ごとに抽出します。結果の保存先と形は対話ごとのときと同じで、`make evaluate` でそのまま評価できます。発話ごとの結果ファイルには、`experiment_info` に `"extraction_unit": "utterance"` と `context_size` が入ります。

## 結果の保存先

- 抽出結果: `data/results/raw/experiments/<model>/experiment_results_YYYYMMDD_HHMMSS.json`
- 評価結果: `data/results/raw/evaluations/<model>/<timestamp>/evaluation_YYYYMMDD_HHMMSS.csv`
- 可視化: `reports/figures/` (グラフファイルは原則無視。README.md に埋め込んでいる2ファイルのみ git 追跡)

## トラブルシュート

- `make: uv: そのようなファイルやディレクトリはありません`
  - `uv` の PATH が通っていない可能性があります。
  - 例: `export PATH="$HOME/.local/bin:$PATH"` を実行するか、`make setup UV=$HOME/.local/bin/uv` を指定してください。
- `OPENAI_API_KEY` が見つからない
  - `.env` が未作成か、値が空の可能性があります。`cp .env.example .env` を確認してください。
- Ollama がつながらない
  - `ollama serve` が起動しているか、ポート `11434` が開いているか確認してください。

---

## プロジェクト構成

```
llm-preference-extraction/
├── llm_preference_extraction/   # コアパッケージ
│   ├── extractors.py            #   Few-shot 明示的嗜好抽出
│   ├── reasoners.py             #   暗黙的嗜好推論・統合
│   ├── graph_builder.py         #   KG トリプレット構築
│   ├── prompts/                 #   プロンプトテンプレート (CoT / 推論) ※パッケージ同梱
│   └── evaluation/              #   評価サブパッケージ (8モジュール)
│       ├── dialogue_evaluator.py
│       ├── aggregators.py       #     Micro/Macro/Weighted F1
│       ├── matching.py          #     意味的類似度ベース最適マッチング
│       └── ...
│
├── experiments/                 # 実験スクリプト
│   ├── run_extraction.py
│   ├── run_evaluation.py
│   └── plot_evaluation.py
│
├── app/                         # Streamlit 対話アプリ
│   ├── main.py
│   └── components/
│
├── data/
│   ├── ground_truth/            # DailyDialog アノテーション済データ
│   ├── results/                 # 評価結果
│   └── output_samples/          # KG 出力サンプル
│
├── notebooks/                   # 分析ノートブック
├── reports/figures/             # 評価グラフ (PNG / PDF)　※ README.md 参照ファイルのみ git 追跡
└── docs/images/                 # スクリーンショット
```

---

## 技術スタック

| カテゴリ | 技術 |
|----------|------|
| LLM API | OpenAI API (GPT-5.2 / 4o / 4o-mini), Ollama (Gemma3, Llama3.1) |
| 嗜好抽出 | Few-shot Prompting, Chain-of-Thought, JSON Schema 制約付き生成 |
| 類似度計算 | OpenAI Embeddings |
| 評価 | MacroF1, MicroF1, WeightedF1 |
| アプリ | Streamlit |
