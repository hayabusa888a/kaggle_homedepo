# exp050：Gemma-2-9B（サーバーで 5 fold 学習済み。test の予測は fold 0・1 だけ）を 5 本目の LLM として exp049 の特徴量に加える
#   1. exp049 の特徴量に Gemma-2-9B のスコアと相対値を加える（exp050）。test は fold 0・1 のモデルの予測の平均
#   2. LightGBM 単体、木の 11 メンバー、スタッキングを学習する
#   中断しても同じコマンドで再実行すれば続きから再開する
#   実行：powershell -NoProfile -ExecutionPolicy Bypass -File exp\exp050_pipeline.ps1
#   Windows PowerShell 5.1 で日本語のコメントを正しく読むため、このファイルは BOM 付き UTF-8 で保存する
param()
Set-Location (Split-Path $PSScriptRoot -Parent)
$env:PYTHONIOENCODING = "utf-8"; $env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"
$log = "output/exp050_pipeline_log.txt"
function Write-Log { process { "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') $_" | Out-File -FilePath $log -Append -Encoding utf8 } }
function Invoke-Step([string]$name, [scriptblock]$cmd) {
    "start: $name" | Write-Log
    & $cmd 2>&1 | ForEach-Object { "$_" } | Where-Object { $_ -match "^(device|trainable|step|fold|predict|resumed|loaded)|rmse|corr|CV|nested|summary|saved|Error|Traceback" } | Write-Log
    if ($LASTEXITCODE -ne 0) { "failed: $name (exit $LASTEXITCODE)" | Write-Log; exit 1 }
    "done: $name" | Write-Log
}
if (Test-Path output/exp050/llm_gemma2_9b_oof.npy) { "skip: exp050 features (done)" | Write-Log } else {
Invoke-Step "exp050 features" { python -B exp/exp040_build_features.py llm_gemma2_9b --src=exp049 --dst=exp050 --col=llm_gemma2_9b }
}
foreach ($m in "llm_qwen3", "llm_granite", "llm_gemma2", "llm_llama32") { Copy-Item output/exp049/members/$m.npz output/exp050/members/$m.npz }
if (Test-Path output/exp050/num.npz) { "skip: exp050 lgb single (done)" | Write-Log } else {
Invoke-Step "exp050 lgb single" { python -B exp/exp031_run.py exp050 }
}
Invoke-Step "exp050 tree members" { python -B exp/exp034_members.py --exp=exp050 lgb_base lgb_seed7_ff025 lgb_leaves63 lgb_huber lgb_l1 xgb_d6 xgb_d4 lgb_num_emb lgb_class cat_d6 cat_d8 }
Invoke-Step "exp050 stack" { python -B exp/exp034_stack.py --exp=exp050 }
"pipeline done" | Write-Log
