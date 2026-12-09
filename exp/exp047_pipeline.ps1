# exp047：Gemma-2-2B を 3 本目の LLM として 5 fold で学習し、exp043 の特徴量に加える
#   1. Gemma-2-2B + LoRA の回帰を fold 0〜4 で学習する（--bucket、test も予測。設定は exp039 と同じ）
#   2. exp043 の特徴量に Gemma のスコアと相対値を加え（exp047）、LightGBM 単体、木の 11 メンバー、スタッキングを学習する
#      スタッキングの "all" は、木の 11 メンバー + Qwen 単体 + Granite 単体 + Gemma 単体
#   中断しても同じコマンドで再実行すれば続きから再開する：
#     LLM は終わった fold を飛ばし、途中の fold は 300 ステップごとの途中経過、または学習済みの重みから続ける
#     特徴量と LightGBM 単体は出力があれば飛ばし、木のメンバーは終わったものを飛ばす（スタッキングは数分なので毎回やり直す）
#   実行：powershell -NoProfile -ExecutionPolicy Bypass -File exp\exp047_pipeline.ps1 [-Folds "0,1,2,3,4"]
#   Windows PowerShell 5.1 で日本語のコメントを正しく読むため、このファイルは BOM 付き UTF-8 で保存する
param([string]$Folds = "0,1,2,3,4")
Set-Location (Split-Path $PSScriptRoot -Parent)
$env:PYTHONIOENCODING = "utf-8"; $env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"
$log = "output/exp047_pipeline_log.txt"
function Write-Log { process { "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') $_" | Out-File -FilePath $log -Append -Encoding utf8 } }
function Invoke-Step([string]$name, [scriptblock]$cmd) {
    "start: $name" | Write-Log
    & $cmd 2>&1 | ForEach-Object { "$_" } | Where-Object { $_ -match "^(device|trainable|step|fold|predict|resumed|loaded)|rmse|corr|CV|nested|summary|saved|Error|Traceback" } | Write-Log
    if ($LASTEXITCODE -ne 0) { "failed: $name (exit $LASTEXITCODE)" | Write-Log; exit 1 }
    "done: $name" | Write-Log
}
$out = "data/processed/llm_gemma2_2b"
foreach ($k in ($Folds -split ",")) {
    Invoke-Step "gemma2 fold $k" { & .\.venv-gpu\Scripts\python.exe exp/exp039_llm_reg.py --model google/gemma-2-2b --fold $k --out-dir $out --bucket }
}
if (Test-Path output/exp047/llm_gemma2_oof.npy) { "skip: exp047 features (done)" | Write-Log } else {
Invoke-Step "exp047 features" { python -B exp/exp040_build_features.py llm_gemma2_2b --src=exp043 --dst=exp047 --col=llm_gemma2 }
}
Copy-Item output/exp043/members/llm_qwen3.npz output/exp047/members/llm_qwen3.npz
Copy-Item output/exp043/members/llm_granite.npz output/exp047/members/llm_granite.npz
if (Test-Path output/exp047/num.npz) { "skip: exp047 lgb single (done)" | Write-Log } else {
Invoke-Step "exp047 lgb single" { python -B exp/exp031_run.py exp047 }
}
Invoke-Step "exp047 tree members" { python -B exp/exp034_members.py --exp=exp047 lgb_base lgb_seed7_ff025 lgb_leaves63 lgb_huber lgb_l1 xgb_d6 xgb_d4 lgb_num_emb lgb_class cat_d6 cat_d8 }
Invoke-Step "exp047 stack" { python -B exp/exp034_stack.py --exp=exp047 }
"pipeline done" | Write-Log
