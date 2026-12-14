# exp052：Qwen2.5-7B を 4bit（QLoRA）でノート PC（8GB）に載せ、fold 0・1 だけ学習して test も予測する
#   exp051 と同じく、終わった fold の行で重みを決めて木に混ぜる（5 fold はやらない）
#   中断しても同じコマンドで再実行すれば続きから再開する（300 ステップごとの途中経過、終わった fold は飛ばす）
#   実行：powershell -NoProfile -ExecutionPolicy Bypass -File exp\exp052_qlora.ps1 [-Folds "0,1"]
#   Windows PowerShell 5.1 で日本語のコメントを正しく読むため、このファイルは BOM 付き UTF-8 で保存する
param([string]$Folds = "0,1", [string]$Model = "Qwen/Qwen2.5-7B", [string]$Dir = "llm_qwen25_7b_4bit")
Set-Location (Split-Path $PSScriptRoot -Parent)
$env:PYTHONIOENCODING = "utf-8"; $env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"
$log = "output/exp052_log.txt"
function Write-Log { process { "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') $_" | Out-File -FilePath $log -Append -Encoding utf8 } }
foreach ($k in ($Folds -split ",")) {
    "start: $Model fold $k" | Write-Log
    & .\.venv-gpu\Scripts\python.exe exp/exp039_llm_reg.py --model $Model --fold $k --out-dir data/processed/$Dir --bucket --load-4bit --predict-batch-size 8 2>&1 |
        ForEach-Object { "$_" } | Where-Object { $_ -match "^(device|trainable|lora|step|fold|predict|resumed)|Error|Traceback" } | Write-Log
    if ($LASTEXITCODE -ne 0) { "failed: fold $k (exit $LASTEXITCODE)" | Write-Log; exit 1 }
}
"start: eval" | Write-Log
python -B exp/exp051_blend_partial.py $Dir 2>&1 | ForEach-Object { "$_" } | Write-Log
"done" | Write-Log
