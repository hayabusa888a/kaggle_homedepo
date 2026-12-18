# CLAUDE.md

Kaggle「Home Depot Product Search Relevance」（RMSE）に取り組むリポジトリ。

**作業を再開するときは、まず [HANDOFF.md](HANDOFF.md)（現状・次にやること）を読む。**
実験の記録は [EXPERIMENTS.md](EXPERIMENTS.md)（日本語）。

## 進め方のルール

- 新しい方針や実験は、コードを書く・回す前にユーザーと相談して合意する
- 実験が終わるたびに、次の順で進める
  1. 結果を報告する
  2. EXPERIMENTS.md の「結果一覧」に行を足し、その実験の節を書く
  3. commit して push する
- push が通らないときの迂回：
  `git push -q ssh://git@ssh.github.com:443/hayabusa888a/kaggle_homedepo.git main && git fetch -q ssh://git@ssh.github.com:443/hayabusa888a/kaggle_homedepo.git main:refs/remotes/origin/main`
- Kaggle への提出はしない。提出ファイルをユーザーに渡し、ユーザーが提出して LB を教えてくれる
- サーバー（`ssh DL380`）で何かを消すときは、必ず先にユーザーに聞く
- ネットからツールを入れる操作は、ユーザーに実行を頼む
- PowerShell 5.1 で動かす .ps1 は、BOM 付き UTF-8 で保存する（日本語のコメントが化けるため）
- 長い処理は、同じコマンドで再実行すれば続きから再開できる形にする
  - Windows Update の再起動やサーバーの中断に備えるため
