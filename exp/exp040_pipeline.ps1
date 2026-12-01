# exp039・exp040 を最後まで通して実行する（fold 0 の結果を確認してから起動する）
#   1. exp039：Qwen3-1.7B + LoRA の回帰を fold 1〜4 で学習する（保存済みの fold は飛ばす。1 fold 約 3 時間）
#   2. exp040：exp036 の特徴量に LLM のスコアと相対値を加え、LightGBM 単体、木の 11 メンバー、スタッキングを学習する
#   実行：powershell -NoProfile -ExecutionPolicy Bypass -File exp\exp040_pipeline.ps1
#   Windows PowerShell 5.1 で日本語のコメントを正しく読むため、このファイルは BOM 付き UTF-8 で保存する
param([string]$Folds = "1,2,3,4")
Set-Location (Split-Path $PSScriptRoot -Parent)
$env:PYTHONIOENCODING = "utf-8"; $env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"
$log = "output/exp040_pipeline_log.txt"
function Write-Log { process { "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') $_" | Out-File -FilePath $log -Append -Encoding utf8 } }
function Invoke-Step([string]$name, [scriptblock]$cmd) {
    "start: $name" | Write-Log
    & $cmd 2>&1 | ForEach-Object { "$_" } | Where-Object { $_ -match "^(device|trainable|step|fold|predict)|rmse|CV|nested|summary|saved|Error|Traceback" } | Write-Log
    if ($LASTEXITCODE -ne 0) { "failed: $name (exit $LASTEXITCODE)" | Write-Log; exit 1 }
    "done: $name" | Write-Log
}
foreach ($k in ($Folds -split ",")) {
    Invoke-Step "exp039 fold $k" { & .\.venv-gpu\Scripts\python.exe exp/exp039_llm_reg.py --model Qwen/Qwen3-1.7B --fold $k --out-dir data/processed/llm_qwen3_1.7b }
}
Invoke-Step "exp040 features" { python -B exp/exp040_build_features.py llm_qwen3_1.7b }
Invoke-Step "exp040 lgb single" { python -B exp/exp031_run.py exp040 }
Invoke-Step "exp040 tree members" { python -B exp/exp034_members.py --exp=exp040 lgb_base lgb_seed7_ff025 lgb_leaves63 lgb_huber lgb_l1 xgb_d6 xgb_d4 lgb_num_emb lgb_class cat_d6 cat_d8 }
Invoke-Step "exp040 stack" { python -B exp/exp034_stack.py --exp=exp040 }
"pipeline done" | Write-Log
