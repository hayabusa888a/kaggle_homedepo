# exp049：Llama-3.2-3B を 4 本目の LLM として 5 fold で学習し、exp047 の特徴量に加える
#   1. Llama-3.2-3B + LoRA の回帰を fold 0〜4 で学習する（--bucket、test も予測。設定は exp039 と同じ）
#      8GB の GPU で予測が共有メモリにはみ出して遅くなったため、予測のバッチを 8 にする（exp048 では 32 で 6 倍遅かった）
#      fold 0 は exp048 で学習済みの重みを使い、予測だけする
#   2. exp047 の特徴量に Llama のスコアと相対値を加え（exp049）、LightGBM 単体、木の 11 メンバー、スタッキングを学習する
#      スタッキングの "all" は、木の 11 メンバー + Qwen 単体 + Granite 単体 + Gemma 単体 + Llama 単体
#   中断しても同じコマンドで再実行すれば続きから再開する（exp047_pipeline.ps1 と同じ仕組み）
#   実行：powershell -NoProfile -ExecutionPolicy Bypass -File exp\exp049_pipeline.ps1 [-Folds "0,1,2,3,4"]
#   Windows PowerShell 5.1 で日本語のコメントを正しく読むため、このファイルは BOM 付き UTF-8 で保存する
param([string]$Folds = "0,1,2,3,4")
Set-Location (Split-Path $PSScriptRoot -Parent)
$env:PYTHONIOENCODING = "utf-8"; $env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"
$log = "output/exp049_pipeline_log.txt"
function Write-Log { process { "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') $_" | Out-File -FilePath $log -Append -Encoding utf8 } }
function Invoke-Step([string]$name, [scriptblock]$cmd) {
    "start: $name" | Write-Log
    & $cmd 2>&1 | ForEach-Object { "$_" } | Where-Object { $_ -match "^(device|trainable|step|fold|predict|resumed|loaded)|rmse|corr|CV|nested|summary|saved|Error|Traceback" } | Write-Log
    if ($LASTEXITCODE -ne 0) { "failed: $name (exit $LASTEXITCODE)" | Write-Log; exit 1 }
    "done: $name" | Write-Log
}
$out = "data/processed/llm_llama32_3b"
foreach ($k in ($Folds -split ",")) {
    if (Test-Path "$out/test_fold$k.npy") { "skip: llama fold $k (done)" | Write-Log; continue }
    Invoke-Step "llama fold $k" { & .\.venv-gpu\Scripts\python.exe exp/exp039_llm_reg.py --model meta-llama/Llama-3.2-3B --fold $k --out-dir $out --bucket --predict-batch-size 8 }
}
if (Test-Path output/exp049/llm_llama32_oof.npy) { "skip: exp049 features (done)" | Write-Log } else {
Invoke-Step "exp049 features" { python -B exp/exp040_build_features.py llm_llama32_3b --src=exp047 --dst=exp049 --col=llm_llama32 }
}
foreach ($m in "llm_qwen3", "llm_granite", "llm_gemma2") { Copy-Item output/exp047/members/$m.npz output/exp049/members/$m.npz }
if (Test-Path output/exp049/num.npz) { "skip: exp049 lgb single (done)" | Write-Log } else {
Invoke-Step "exp049 lgb single" { python -B exp/exp031_run.py exp049 }
}
Invoke-Step "exp049 tree members" { python -B exp/exp034_members.py --exp=exp049 lgb_base lgb_seed7_ff025 lgb_leaves63 lgb_huber lgb_l1 xgb_d6 xgb_d4 lgb_num_emb lgb_class cat_d6 cat_d8 }
Invoke-Step "exp049 stack" { python -B exp/exp034_stack.py --exp=exp049 }
"pipeline done" | Write-Log
