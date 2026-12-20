# exp054：Gemma-2-9B の test のスコアを 5 fold のモデルの平均にして、exp050 を作り直す
#   exp050 は test を fold 0・1 のモデルの平均で代用していた。サーバーで fold 2〜4 の test を予測した（exp054_gemma9b_test.sh）
#   1. exp049 の特徴量に Gemma-2-9B のスコアと相対値を加える（exp054）。OOF は exp050 と同じで、test だけが変わる
#   2. LightGBM 単体、木の 11 メンバー、スタッキングを学習する
#   3. exp051 方式（exp049 の linear_trees に最後に混ぜる）も、5 fold の重みと test 5 本の平均で作る
#   中断しても同じコマンドで再実行すれば続きから再開する
#   実行：powershell -NoProfile -ExecutionPolicy Bypass -File exp\exp054_pipeline.ps1
#   Windows PowerShell 5.1 で日本語のコメントを正しく読むため、このファイルは BOM 付き UTF-8 で保存する
param()
Set-Location (Split-Path $PSScriptRoot -Parent)
$env:PYTHONIOENCODING = "utf-8"
$log = "output/exp054_pipeline_log.txt"
function Write-Log { process { "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') $_" | Out-File -FilePath $log -Append -Encoding utf8 } }
function Invoke-Step([string]$name, [scriptblock]$cmd) {
    "start: $name" | Write-Log
    & $cmd 2>&1 | ForEach-Object { "$_" } | Where-Object { $_ -match "rmse|corr|CV|nested|summary|saved|folds|Error|Traceback" } | Write-Log
    if ($LASTEXITCODE -ne 0) { "failed: $name (exit $LASTEXITCODE)" | Write-Log; exit 1 }
    "done: $name" | Write-Log
}
if (Test-Path output/exp054/llm_gemma2_9b_oof.npy) { "skip: exp054 features (done)" | Write-Log } else {
Invoke-Step "exp054 features" { python -B exp/exp040_build_features.py llm_gemma2_9b_t5 --src=exp049 --dst=exp054 --col=llm_gemma2_9b }
}
foreach ($m in "llm_qwen3", "llm_granite", "llm_gemma2", "llm_llama32") { Copy-Item output/exp049/members/$m.npz output/exp054/members/$m.npz }
if (Test-Path output/exp054/num.npz) { "skip: exp054 lgb single (done)" | Write-Log } else {
Invoke-Step "exp054 lgb single" { python -B exp/exp031_run.py exp054 }
}
Invoke-Step "exp054 tree members" { python -B exp/exp034_members.py --exp=exp054 lgb_base lgb_seed7_ff025 lgb_leaves63 lgb_huber lgb_l1 xgb_d6 xgb_d4 lgb_num_emb lgb_class cat_d6 cat_d8 }
Invoke-Step "exp054 stack" { python -B exp/exp034_stack.py --exp=exp054 }
Invoke-Step "exp051-style blend (5 folds)" { python -B exp/exp051_blend_partial.py llm_gemma2_9b_t5 }
"pipeline done" | Write-Log
