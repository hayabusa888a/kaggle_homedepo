"""exp037：DeBERTa の base と large の短い比較用のデータを作る。

- 元データ：exp030 と同じ入力（検索語 × タイトル、fold の分け方も同じ）
- 学習：fold 0 以外から 8,000 ペアを無作為に選ぶ（seed 42）
- 検証：fold 0 の全部（14,814 ペア）
- test：予測の時間を省くため、先頭の 100 ペアだけ（結果には使わない）
出力：data/processed/exp037_size_check/input.json
"""
import json
import random
from pathlib import Path

SRC = Path("data/processed/ft_ce_mxbai_base_title/input.json")
OUT = Path("data/processed/exp037_size_check/input.json")

data = json.loads(SRC.read_text(encoding="utf-8"))
rest = [r for r in data["train"] if r[3] != 0]
valid = [r for r in data["train"] if r[3] == 0]
random.seed(42)
train = random.sample(rest, 8000)
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps({"train": train + valid, "test": data["test"][:100]}, ensure_ascii=False), encoding="utf-8")
print(f"train={len(train)} valid={len(valid)} test=100 -> {OUT}")
