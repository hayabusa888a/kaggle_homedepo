# exp044：属性入力の Qwen3-1.7B（fold 0 は単独で学習済み）の残りの fold を学習し、exp043 の特徴量に 3 本目の LLM として加える
#   0. 走行中の fold 0（test 予測まで）が終わるのを待つ（GPU を重ねないため）
#   1. Qwen3-1.7B + LoRA、入力 = 属性（無い商品は説明文）の回帰を fold 1〜4 で学習する（--bucket --input-field attrs）
#   2. exp043 の特徴量に属性版のスコアと相対値を加え（exp044）、LightGBM 単体、木の 11 メンバー、スタッキングを学習する
#      スタッキングの "all" は、木の 11 メンバー + Qwen 単体 + Granite 単体 + 属性版 Qwen 単体
#   実行：powershell -NoProfile -ExecutionPolicy Bypass -File exp\exp044_pipeline.ps1
#   Windows PowerShell 5.1 で日本語のコメントを正しく読むため、このファイルは BOM 付き UTF-8 で保存する
param([string]$Folds = "1,2,3,4")
Set-Location (Split-Path $PSScriptRoot -Parent)
$env:PYTHONIOENCODING = "utf-8"; $env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"
$log = "output/exp044_pipeline_log.txt"
function Write-Log { process { "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') $_" | Out-File -FilePath $log -Append -Encoding utf8 } }
function Invoke-Step([string]$name, [scriptblock]$cmd) {
    "start: $name" | Write-Log
    & $cmd 2>&1 | ForEach-Object { "$_" } | Where-Object { $_ -match "^(device|trainable|step|fold|predict)|rmse|corr|CV|nested|summary|saved|Error|Traceback" } | Write-Log
    if ($LASTEXITCODE -ne 0) { "failed: $name (exit $LASTEXITCODE)" | Write-Log; exit 1 }
    "done: $name" | Write-Log
}
$out = "data/processed/llm_qwen3_1.7b_attrs"
"waiting for fold 0" | Write-Log
while (-not ((Test-Path "$out/oof_fold0.npy") -and (Test-Path "$out/test_fold0.npy"))) {
    if (Select-String -Path output/exp044_log.txt -Pattern "Error|Traceback" -Quiet) { "failed: fold 0 log has an error" | Write-Log; exit 1 }
    Start-Sleep -Seconds 60
}
Start-Sleep -Seconds 30
foreach ($k in ($Folds -split ",")) {
    Invoke-Step "qwen3 attrs fold $k" { & .\.venv-gpu\Scripts\python.exe exp/exp039_llm_reg.py --model Qwen/Qwen3-1.7B --fold $k --out-dir $out --bucket --input-field attrs }
}
Invoke-Step "exp044 features" { python -B exp/exp040_build_features.py llm_qwen3_1.7b_attrs --src=exp043 --dst=exp044 --col=llm_qwen3_attrs }
Copy-Item output/exp043/members/llm_qwen3.npz output/exp044/members/llm_qwen3.npz
Copy-Item output/exp043/members/llm_granite.npz output/exp044/members/llm_granite.npz
Invoke-Step "exp044 lgb single" { python -B exp/exp031_run.py exp044 }
Invoke-Step "exp044 tree members" { python -B exp/exp034_members.py --exp=exp044 lgb_base lgb_seed7_ff025 lgb_leaves63 lgb_huber lgb_l1 xgb_d6 xgb_d4 lgb_num_emb lgb_class cat_d6 cat_d8 }
Invoke-Step "exp044 stack" { python -B exp/exp034_stack.py --exp=exp044 }
"pipeline done" | Write-Log
