# exp053：系統の違う 7〜8B を 4bit（QLoRA）でノート PC（8GB）に載せ、fold 0 だけ学習して判定する
#   1. 各モデル + LoRA の回帰を fold 0 で学習する（--bucket --skip-test --load-4bit。設定は exp039・exp052 と同じ）
#   2. exp050 の木の 11 メンバーの平均（LLM 5 本入り、Gemma-2-9B を含む）に混ぜた効果で判定する（exp042_eval_fold0.py --base=exp050）
#   中断しても同じコマンドで再実行すれば続きから再開する（300 ステップごとの途中経過、終わったモデルは飛ばす）
#   実行：powershell -NoProfile -ExecutionPolicy Bypass -File exp\exp053_fold0.ps1 [-Models "repo=dir,..."]
#   Windows PowerShell 5.1 で日本語のコメントを正しく読むため、このファイルは BOM 付き UTF-8 で保存する
param([string]$Models = "mistralai/Mistral-7B-v0.3=llm_mistral7b_4bit")
Set-Location (Split-Path $PSScriptRoot -Parent)
$env:PYTHONIOENCODING = "utf-8"; $env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"
$env:HF_HUB_DISABLE_XET = "1"  # Xet 方式のダウンロードが 0 バイトのまま止まったため、従来の HTTP で取る
$log = "output/exp053_log.txt"
function Write-Log { process { "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') $_" | Out-File -FilePath $log -Append -Encoding utf8 } }
$dirs = @()
foreach ($pair in ($Models -split ",")) {
    $m, $d = $pair -split "="
    "start: $m" | Write-Log
    & .\.venv-gpu\Scripts\python.exe exp/exp039_llm_reg.py --model $m --fold 0 --out-dir data/processed/$d --bucket --skip-test --load-4bit --predict-batch-size 8 2>&1 |
        ForEach-Object { "$_" } | Where-Object { $_ -match "^(device|trainable|lora|step|fold|resumed)|Error|Traceback" } | Write-Log
    if ($LASTEXITCODE -ne 0) { "failed: $m (exit $LASTEXITCODE)" | Write-Log } else { $dirs += $d }
}
"start: eval" | Write-Log
python -B exp/exp042_eval_fold0.py --base=exp050 @dirs 2>&1 | ForEach-Object { "$_" } | Write-Log
"done" | Write-Log
