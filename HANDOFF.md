# 引き継ぎメモ（2026-12-18 時点）

新しいチャットで作業を再開するときは、まずこのファイルと [EXPERIMENTS.md](EXPERIMENTS.md) の「結果一覧」を読む。
作業の進め方のルールは [CLAUDE.md](CLAUDE.md)。

## 1. 現状のスコア

| | CV | Private LB | Public LB | ファイル |
|---|---|---|---|---|
| **ベスト：exp051**（exp049 の linear_trees ＋ Gemma-2-9B を最後に線形で混ぜる。fold 0・1 だけで重みを決めた） | 0.40867（fold 0・1 の行） | **0.41046** | 0.41344 | `output/exp051/submission_linear_trees_llm_gemma2_9b.csv` |
| exp050（Gemma-2-9B 5 fold を特徴量に入れた linear_trees） | **0.40910** | 0.41063 | 0.41353 | `output/exp050/submission_linear_trees.csv` |
| exp049（LLM 4 本：Qwen3-1.7B・Granite-3.1-2B・Gemma-2-2B・Llama-3.2-3B） | 0.41043 | 0.41229 | 0.41517 | `output/exp049/submission_linear_trees.csv` |
| メンターの最良 | — | 0.41180 | — | — |

- メンターの最良は exp051 で超えた（−0.00134）
- exp050 は CV では exp051 より良いが、LB ではわずかに悪い（差は 0.0001〜0.0002）

## 2. パイプラインの全体像

1. 古典的な特徴量・埋め込み・ファインチューニングした cross-encoder のスコア（exp001〜036）
   - 特徴量の最終形は `data/features/expXXX/`
2. LLM の回帰（[exp/exp039_llm_reg.py](exp/exp039_llm_reg.py)）
   - 構成：LoRA r16 / α32、最後のトークン → 線形層、1 エポック 3,704 ステップ
   - 5 fold の OOF ＋ test の予測を `data/processed/llm_*/` に出す
   - 主なオプション
     - `--bucket`：長さの近い行でバッチを作る
     - `--skip-test`：test を予測しない
     - `--load-4bit`：QLoRA
     - `--predict-batch-size`：8GB のノート PC では 8 にする
3. [exp/exp040_build_features.py](exp/exp040_build_features.py)：LLM のスコアと、同じ検索語の中での相対値 3 列を特徴量に足す
   - 書式：`<llm_dir> --src=expA --dst=expB --col=名前`
   - test の予測が無い fold は、ある fold の平均で代用する
4. [exp/exp031_run.py](exp/exp031_run.py)：LightGBM 単体
5. [exp/exp034_members.py](exp/exp034_members.py)：木の 11 メンバー
   - 新しい exp を作るときは、`FEAT_DIR` の対応表に追加する
6. [exp/exp034_stack.py](exp/exp034_stack.py)：スタッキング。提出は linear_trees
7. 一部の fold だけ終わった LLM を最後に混ぜる：[exp/exp051_blend_partial.py](exp/exp051_blend_partial.py) `<llm_dir>`
   - exp049 の linear_trees と混ぜる。重みは終わった fold の行で、nested 評価で決める
8. 新しい LLM の候補を安く判定する：[exp/exp042_eval_fold0.py](exp/exp042_eval_fold0.py) `--base=expXXX`
   - fold 0 だけで、木の平均に混ぜた効果を測る
   - 例：[exp/exp048_fold0.ps1](exp/exp048_fold0.ps1)

1 本の LLM を足す流れの例は [exp/exp049_pipeline.ps1](exp/exp049_pipeline.ps1) と [exp/exp050_pipeline.ps1](exp/exp050_pipeline.ps1)。

## 3. 計算環境

- **ノート PC**：RTX 5070 Laptop、8GB
  - LLM・ファインチューニングは `.venv-gpu`（Python 3.12、bitsandbytes 入り）
  - 木は system の Python 3.14
  - Windows Update が朝 5 時ごろ勝手に再起動することがある。パイプラインは同じコマンドで再実行すれば続きから再開する
- **サーバー**：`ssh DL380`、A40 46GB、/root/kaggle_homedepo、`.venv`
  - 熱で 210 MHz に落ちていて遅い。Gemma-2-9B は 1 fold に学習 16 時間 ＋ test の予測 11 時間かかった
  - ディスクの空きは約 18GB
  - HF キャッシュ：gemma-2-9b 37GB、Qwen3-8B 16GB、gemma-2-2b 10GB
  - 何かを消すときは必ずユーザーに聞く
  - Gemma-2-27B（fp32 で 109GB）は、ディスクを空ける必要があるため、ユーザーの判断で見送った（2026-12-16）
  - 長いジョブは `nohup setsid bash ... &`
  - コードの同期は `git archive HEAD | ssh DL380 'cd /root/kaggle_homedepo && tar xf -'`
  - ssh で複雑なコマンドを送るときは、PowerShell ではなく Bash ツールの heredoc を使う

## 4. LLM のこれまでの結果（単体 RMSE）

| モデル | 単体 | 場所 | 使い方 |
|---|---|---|---|
| Qwen3-1.7B | 0.42400 | ノート | 5 fold、特徴量（exp040） |
| Granite-3.1-2B | 0.42683 | ノート | 5 fold、特徴量（exp043） |
| Gemma-2-2B | 0.41909 | ノート | 5 fold、特徴量（exp047） |
| Llama-3.2-3B | 0.42048 | ノート | 5 fold、特徴量（exp049） |
| Gemma-2-9B（bf16） | 0.41345（fold 0 は 0.41416） | サーバー | 5 fold（test は fold 0・1 のみ）。exp051 で混ぜる、exp050 で特徴量 |
| Qwen3-8B（bf16） | 0.41788（fold 0 のみ） | サーバー | Gemma-2-9B 入りに足しても効果なし |
| Qwen2.5-7B（**4bit QLoRA**） | 0.41856（fold 0・1） | ノート | Gemma-2-9B 入りに足して −0.00001（exp052） |

分かっていること
- 系統の違う強いモデルを足すと効く
- 弱いモデルや似たモデル（相関 0.96 以上）は効かない
- Gemma 系が強い

## 5. QLoRA（4bit）について

- 実装は [exp/exp039_llm_reg.py](exp/exp039_llm_reg.py) の `--load-4bit`
  - nf4、二重量子化、計算は bf16
  - 4bit では LoRA を本体に統合しない。統合すると予測が崩れる
- 実行用のスクリプトは [exp/exp052_qlora.ps1](exp/exp052_qlora.ps1) `-Model <HF repo> -Dir <出力フォルダ名> [-Folds "0,1"]`
  - fold 0・1 を学習して test も予測し、最後に exp051_blend_partial.py で評価する
- ノート PC での実績（Qwen2.5-7B）
  - メモリのピーク 6.0GB
  - 1 fold に学習約 5.8 時間 ＋ test の予測約 4.9 時間

## 6. 次にやること（ユーザーの希望）

**A. QLoRA をもう少し試す**（2026-12-18 にユーザーが希望。中身は未決定。始める前にユーザーと相談する）

候補（まだ提案していない）
- **同じモデルで bf16 と 4bit を比べる**
  - 例：Gemma-2-9B を 4bit でノート PC の fold 0 に回し、bf16（サーバー、0.41416）と比べる
  - 4bit にしたときの精度の損失が測れる。発表の「限られた計算資源で鍛える」の材料になる
  - Gemma-2-9B の 4bit が 8GB に載るかは未確認（Qwen2.5-7B で 6.0GB）
- **系統の違う 7〜9B を 4bit で fold 0 だけ回し、exp042 方式で判定する**
  - 候補：Llama-3.1-8B、Mistral-7B-v0.3 など
  - Qwen 系は Gemma-2-9B と似ていて効かなかった
- **サーバーで 4bit を使い、より大きいモデルを回す**
  - ディスクと時間の制約が大きい。27B は一度見送っている

**B. 発表の準備**（45 分、ML に詳しくない人も混ざる）
- 軸：**ファインチューニングに焦点を当て、その検証の場としてコンペを使う**。ユーザーの案で、構成案まで合意済み
- 構成案（時間の目安）
  1. 問い：既製品の AI をそのまま使うのと、自分の課題で鍛えるのとでは何が違うか（5 分）
  2. 実験場の紹介：課題の例、模試（CV）と本番（LB）（6 分）
  3. 鍛える前：既製品だけで 0.508 → 0.435。LLM のスペル修正が SymSpell に負けた（5 分）
  4. 鍛えると：exp018 で相関 0.433 → 0.554、LB −0.0064。カンニング防止（OOF）（7 分）
  5. どう鍛えると効くか：入力（説明文）、大きさ、系統の違い（DeBERTa は効いた、種違い・弱いモデルは効かない）（10 分）
  6. 限られた計算資源で鍛える：埋め込み層の固定、8bit AdamW、LoRA、4bit、熱で遅いサーバー（6 分）
  7. LLM を鍛えてメンター超え：LoRA 回帰、Gemma-2-9B、2 fold だけで混ぜる（4 分）
  8. 落とし穴とまとめ：CV と LB のズレ、ラベルのノイズ、教訓 3 つ（2 分）
- 次の一歩：各パートで見せる図や例（実際の検索語の例、スコアの推移のグラフなど）を決める
- メンター向けの進捗報告（exp045〜052）は Claude Docs に作成済み：https://claude.ai/artifact/2tWHf383bKXKW4Vi3J3MHY

## 7. 小さな残り

- exp050 と exp051 の平均の提出（数分でできる。提案済み、未実施）
