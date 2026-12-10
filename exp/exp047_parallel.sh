#!/usr/bin/env bash
# exp047 の残りの fold を A40 で同時に学習してから、パイプラインの残り（特徴量・木・スタッキング）を回す。
#   - fold は互いに無関係なので、同時に回しても結果は同じ。勾配チェックポイントを外して速くする（計算は同じ、メモリを使うだけ）
#   - 途中で止まっても、もう一度実行すれば各 fold は途中経過から再開し、終わった fold は飛ばす
#   実行：nohup setsid bash exp/exp047_parallel.sh > /dev/null 2>&1 < /dev/null &
set -u
cd "$(dirname "$0")/.."
export PYTHONIOENCODING=utf-8 HF_HUB_DISABLE_SYMLINKS_WARNING=1
PY=.venv/bin/python
LOG=output/exp047_pipeline_log.txt
FOLDS=${FOLDS:-"3 4"}

log() { while IFS= read -r line; do echo "$(date '+%Y-%m-%d %H:%M:%S') $line" >> "$LOG"; done; }

pids=()
for k in $FOLDS; do
    echo "start: gemma2 fold $k (parallel, no grad ckpt)" | log
    ( $PY exp/exp039_llm_reg.py --model google/gemma-2-2b --fold "$k" --out-dir data/processed/llm_gemma2_2b --bucket --no-grad-ckpt 2>&1 |
        grep --line-buffered -E "^(device|trainable|step|fold|predict|resumed|loaded)|Error|Traceback" | sed -u "s/^/[fold $k] /" | log
      exit "${PIPESTATUS[0]}" ) &
    pids+=($!)
done
rc=0
for p in "${pids[@]}"; do wait "$p" || rc=1; done
if [ "$rc" -ne 0 ]; then echo "failed: parallel folds" | log; exit 1; fi
echo "done: parallel folds" | log
exec bash exp/exp047_pipeline.sh
