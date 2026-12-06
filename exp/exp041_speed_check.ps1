# exp041：学習・予測の速さの設定を短く比べる（各 100 ステップ、長さの近い行でバッチを作る --bucket は全部で使う）
#   A：勾配チェックポイントを外す（--no-grad-ckpt）  B：バッチ 16 × 1（8 × 2 の代わり）  C：予測のバッチ 32 / 64 / 128
param([string]$Model = "HuggingFaceTB/SmolLM2-1.7B")
$log = "output/exp041_speed_check_log.txt"
$tmp = "data/processed/_speed_check"
function Write-Log { process { "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') $_" | Out-File -FilePath $log -Append -Encoding utf8 } }
$runs = @(
  @{ name = "base (bs8x2, ckpt, pred32)";        args = @("--batch-size","8","--grad-accum","2","--predict-batch-size","32") },
  @{ name = "A (bs8x2, no-ckpt, pred64)";        args = @("--batch-size","8","--grad-accum","2","--no-grad-ckpt","--predict-batch-size","64") },
  @{ name = "B (bs16x1, ckpt, pred128)";         args = @("--batch-size","16","--grad-accum","1","--predict-batch-size","128") },
  @{ name = "A+B (bs16x1, no-ckpt, pred32)";     args = @("--batch-size","16","--grad-accum","1","--no-grad-ckpt","--predict-batch-size","32") }
)
"=== model $Model" | Write-Log
foreach ($r in $runs) {
  Remove-Item -Recurse -Force $tmp -ErrorAction SilentlyContinue
  "--- $($r.name)" | Write-Log
  $a = @("exp/exp039_llm_reg.py","--model",$Model,"--fold","0","--out-dir",$tmp,"--bucket","--skip-test","--max-steps","100","--limit-predict","6000") + $r.args
  & .venv-gpu\Scripts\python.exe @a 2>&1 | ForEach-Object { "$_" } | Where-Object { $_ -match "^(step|fold)|Error|out of memory" } | Write-Log
}
Remove-Item -Recurse -Force $tmp -ErrorAction SilentlyContinue
"=== all done" | Write-Log
