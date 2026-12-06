# exp043：Granite-3.1-2B（exp042 で fold 0 を評価）の残りの fold を学習し、exp040 の特徴量に 2 本目の LLM として加える
#   1. Granite-3.1-2B + LoRA の回帰を fold 1〜4 で学習する（--bucket。保存済みの fold は飛ばす。1 fold 約 5 時間）
#   2. exp040 の特徴量に Granite のスコアと相対値を加え（exp043）、LightGBM 単体、木の 11 メンバー、スタッキングを学習する
#      スタッキングの "all" は、木の 11 メンバー + Qwen 単体 + Granite 単体
#   実行：powershell -NoProfile -ExecutionPolicy Bypass -File exp\exp043_pipeline.ps1
#   Windows PowerShell 5.1 で日本語のコメントを正しく読むため、このファイルは BOM 付き UTF-8 で保存する
param([string]$Folds = "1,2,3,4")
Set-Location (Split-Path $PSScriptRoot -Parent)
$env:PYTHONIOENCODING = "utf-8"; $env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"
$log = "output/exp043_pipeline_log.txt"
function Write-Log { process { "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') $_" | Out-File -FilePath $log -Append -Encoding utf8 } }
function Invoke-Step([string]$name, [scriptblock]$cmd) {
    "start: $name" | Write-Log
    & $cmd 2>&1 | ForEach-Object { "$_" } | Where-Object { $_ -match "^(device|trainable|step|fold|predict)|rmse|corr|CV|nested|summary|saved|Error|Traceback" } | Write-Log
    if ($LASTEXITCODE -ne 0) { "failed: $name (exit $LASTEXITCODE)" | Write-Log; exit 1 }
    "done: $name" | Write-Log
}
foreach ($k in ($Folds -split ",")) {
    Invoke-Step "granite fold $k" { & .\.venv-gpu\Scripts\python.exe exp/exp039_llm_reg.py --model ibm-granite/granite-3.1-2b-base --fold $k --out-dir data/processed/llm_granite3.1_2b --bucket }
}
Invoke-Step "exp043 features" { python -B exp/exp040_build_features.py llm_granite3.1_2b --src=exp040 --dst=exp043 --col=llm_granite }
Copy-Item output/exp040/members/llm_qwen3.npz output/exp043/members/llm_qwen3.npz
Invoke-Step "exp043 lgb single" { python -B exp/exp031_run.py exp043 }
Invoke-Step "exp043 tree members" { python -B exp/exp034_members.py --exp=exp043 lgb_base lgb_seed7_ff025 lgb_leaves63 lgb_huber lgb_l1 xgb_d6 xgb_d4 lgb_num_emb lgb_class cat_d6 cat_d8 }
Invoke-Step "exp043 stack" { python -B exp/exp034_stack.py --exp=exp043 }
"pipeline done" | Write-Log
