#!/usr/bin/env bash
# exp047 の Linux（リモートの GPU サーバー）版。中身は exp047_pipeline.ps1 と同じ：
#   1. Gemma-2-2B + LoRA の回帰を fold 0〜4 で学習する（--bucket、test も予測。設定は exp039 と同じ）
#   2. exp043 の特徴量に Gemma のスコアと相対値を加え（exp047）、LightGBM 単体、木の 11 メンバー、スタッキングを学習する
#   中断しても同じコマンドで再実行すれば続きから再開する（終わった fold・段階は飛ばし、途中の fold は途中経過から続ける）
#   実行：nohup bash exp/exp047_pipeline.sh > /dev/null 2>&1 &
set -u
cd "$(dirname "$0")/.."
export PYTHONIOENCODING=utf-8 HF_HUB_DISABLE_SYMLINKS_WARNING=1
PY=.venv/bin/python
LOG=output/exp047_pipeline_log.txt
FOLDS=${FOLDS:-"0 1 2 3 4"}
OUT=data/processed/llm_gemma2_2b
mkdir -p output

log() { while IFS= read -r line; do echo "$(date '+%Y-%m-%d %H:%M:%S') $line" >> "$LOG"; done; }
step() {  # step <名前> <コマンド...>
    local name=$1; shift
    echo "start: $name" | log
    "$@" 2>&1 | grep --line-buffered -E "^(device|trainable|step|fold|predict|resumed|loaded)|rmse|corr|CV|nested|summary|saved|Error|Traceback" | log
    local rc=${PIPESTATUS[0]}
    if [ "$rc" -ne 0 ]; then echo "failed: $name (exit $rc)" | log; exit 1; fi
    echo "done: $name" | log
}

for k in $FOLDS; do
    step "gemma2 fold $k" $PY exp/exp039_llm_reg.py --model google/gemma-2-2b --fold "$k" --out-dir $OUT --bucket
done
if [ -f output/exp047/llm_gemma2_oof.npy ]; then echo "skip: exp047 features (done)" | log
else step "exp047 features" $PY -B exp/exp040_build_features.py llm_gemma2_2b --src=exp043 --dst=exp047 --col=llm_gemma2; fi
mkdir -p output/exp047/members
cp output/exp043/members/llm_qwen3.npz output/exp043/members/llm_granite.npz output/exp047/members/
if [ -f output/exp047/num.npz ]; then echo "skip: exp047 lgb single (done)" | log
else step "exp047 lgb single" $PY -B exp/exp031_run.py exp047; fi
step "exp047 tree members" $PY -B exp/exp034_members.py --exp=exp047 lgb_base lgb_seed7_ff025 lgb_leaves63 lgb_huber lgb_l1 xgb_d6 xgb_d4 lgb_num_emb lgb_class cat_d6 cat_d8
step "exp047 stack" $PY -B exp/exp034_stack.py --exp=exp047
echo "pipeline done" | log
