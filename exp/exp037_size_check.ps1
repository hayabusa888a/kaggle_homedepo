# exp037・exp038：DeBERTa の base と large を同じ条件で短く学習して比べる。
#   学習 8,000 ペア・1 エポック、検索語 × タイトル（最大 128 トークン）、学習率 2e-5、バッチ 16 × 2、bf16、
#   8bit 版の AdamW + 勾配チェックポイント（large を 8GB の GPU に載せるため。base も同じ設定にそろえる）
#   transformers 5.x では DeBERTa の学習が NaN になるので .venv-deberta を使う
#   実行：
#     exp037（mxbai-rerank）：powershell -NoProfile -ExecutionPolicy Bypass -File exp\exp037_size_check.ps1
#     exp038（素の DeBERTa-v3）：... -File exp\exp037_size_check.ps1 -Exp exp038 -Models microsoft/deberta-v3-base,microsoft/deberta-v3-large
param(
    [string]$Exp = "exp037",
    [string[]]$Models = @("mixedbread-ai/mxbai-rerank-base-v1", "mixedbread-ai/mxbai-rerank-large-v1")
)
Set-Location (Split-Path $PSScriptRoot -Parent)
# -File で実行すると "a,b" は 1 つの文字列で渡されるので、カンマで分ける
$Models = $Models -split ","
$env:PYTHONIOENCODING = "utf-8"; $env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"
$log = "output/${Exp}_size_check_log.txt"
$data = "data/processed/exp037_size_check"
# Windows PowerShell 5.1 の >> は UTF-16 で書くので、UTF-8 で追記する
function Write-Log { process { "$_" | Out-File -FilePath $log -Append -Encoding utf8 } }
if (-not (Test-Path "$data/input.json")) { python -B exp/exp037_make_subset.py 2>&1 | Write-Log }
foreach ($model in $Models) {
    $name = ($model -split "/")[-1]
    $start = Get-Date
    "=== $model start $start" | Write-Log
    & .\.venv-deberta\Scripts\python.exe scripts/finetune_ce.py --data "$data/input.json" `
        --fold 0 --out-dir "$data/$name" --model $model `
        --epochs 1 --lr 2e-5 --max-length 128 --batch-size 16 --grad-accum 2 --predict-batch-size 64 `
        --precision bf16 --optim adamw_bnb_8bit --grad-checkpointing 2>&1 |
        Where-Object { "$_" -match "^(fold|device|trainable|step|Traceback|\w*Error)" } | Write-Log
    "=== $model end, elapsed {0:N1} min" -f ((Get-Date) - $start).TotalMinutes | Write-Log
}
"=== all done" | Write-Log
