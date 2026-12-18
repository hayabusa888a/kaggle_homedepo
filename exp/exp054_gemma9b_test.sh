#!/bin/bash
# exp054：Gemma-2-9B の fold 2〜4 で test を予測する（サーバー）
#   exp050 の学習で fold 2〜4 は --skip-test だったため、test のスコアは fold 0・1 のモデルの平均で代用している
#   保存済みの LoRA（lora_fold{k}/head.pt がある）を読み、学習はせずに valid と test を予測する（exp039 の再開の仕組み）
#   中断しても同じコマンドで再実行すれば、終わった fold（test_fold{k}.npy がある）は飛ばす
#   実行：nohup setsid bash exp/exp054_gemma9b_test.sh > /dev/null 2>&1 &
cd /root/kaggle_homedepo
source .venv/bin/activate
D=data/processed/llm_gemma2_9b
LOG=output/exp054_log.txt
mkdir -p $D/oof_backup
for k in 2 3 4; do
  cp -n $D/oof_fold$k.npy $D/oof_backup/  # valid の予測を上書きするので、学習時の OOF を残しておく
  echo "$(date '+%F %T') start fold $k" >> $LOG
  python -u exp/exp039_llm_reg.py --model google/gemma-2-9b --fold $k --out-dir $D --bucket 2>&1 \
    | grep --line-buffered -E "^(device|fold|predict)|Error|Traceback" >> $LOG
  if [ ! -f $D/test_fold$k.npy ]; then echo "$(date '+%F %T') failed fold $k" >> $LOG; exit 1; fi
done
echo "$(date '+%F %T') done" >> $LOG
