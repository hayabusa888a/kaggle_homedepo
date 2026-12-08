# exp045：系統の違う 3 本目の LLM の候補（OLMo-2-1B、LFM2-1.2B）を fold 0 で評価する
#   1. 各モデル + LoRA の回帰を fold 0 で学習する（--bucket --skip-test。設定は exp039 と同じ）
#   2. exp043 の木の 11 メンバーの平均に混ぜた効果で判定する（exp042_eval_fold0.py --base=exp043）
#   実行：powershell -NoProfile -ExecutionPolicy Bypass -File exp\exp045_fold0.ps1 [-Models "..."]
#   Windows PowerShell 5.1 で日本語のコメントを正しく読むため、このファイルは BOM 付き UTF-8 で保存する
param([string]$Models = "allenai/OLMo-2-0425-1B=llm_olmo2_1b,LiquidAI/LFM2-1.2B=llm_lfm2_1.2b")
Set-Location (Split-Path $PSScriptRoot -Parent)
$env:PYTHONIOENCODING = "utf-8"; $env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"
$log = "output/exp045_log.txt"
function Write-Log { process { "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') $_" | Out-File -FilePath $log -Append -Encoding utf8 } }
$dirs = @()
foreach ($pair in ($Models -split ",")) {
    $m, $d = $pair -split "="
    "start: $m" | Write-Log
    & .\.venv-gpu\Scripts\python.exe exp/exp039_llm_reg.py --model $m --fold 0 --out-dir data/processed/$d --bucket --skip-test 2>&1 |
        ForEach-Object { "$_" } | Where-Object { $_ -match "^(device|trainable|lora|step|fold)|Error|Traceback" } | Write-Log
    if ($LASTEXITCODE -ne 0) { "failed: $m (exit $LASTEXITCODE)" | Write-Log } else { $dirs += $d }
}
"start: eval" | Write-Log
python -B exp/exp042_eval_fold0.py --base=exp043 @dirs 2>&1 | ForEach-Object { "$_" } | Write-Log
"done" | Write-Log
