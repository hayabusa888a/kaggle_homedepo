"""exp042：2 本目の LLM を fold 0 だけで評価する。

単体の RMSE ではなく「exp040 の最良のモデル（LLM 入りの木）に、さらに混ぜて良くなるか」で判定する。
新しい LLM のスコアは fold 0 の行にしかないので、特徴量として木に入れて学習することはできない。
代わりに fold 0 の行の中で、exp040 の linear_trees 相当（木の 11 メンバーの平均）と新しい LLM の予測を線形に混ぜ、
混ぜる重みは検索語で 2 つに分けた片方で決めて、もう片方で評価する（入れ替えて 2 回）。
    python exp/exp042_eval_fold0.py llm_smollm2_1.7b llm_granite3.1_2b llm_qwen3_1.7b_bucket
    python exp/exp042_eval_fold0.py --base=exp043 llm_qwen3_1.7b_attrs   # exp043 の木（Qwen + Granite 入り）を基準にする（exp044）
"""
import json
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from src.finetune import fold_ids
from src.utils import ROOT

MEMBERS = ["lgb_base", "lgb_seed7_ff025", "lgb_leaves63", "lgb_huber", "lgb_l1", "xgb_d6", "xgb_d4",
           "lgb_num_emb", "lgb_class", "cat_d6", "cat_d8"]


def rmse(p, y):
    return float(np.sqrt(np.mean((np.clip(p, 1, 3) - y) ** 2)))


def half_split(groups: np.ndarray) -> np.ndarray:
    """検索語単位で 2 つに分ける（0 / 1）"""
    uniq = np.unique(groups)
    rng = np.random.default_rng(0)
    side = dict(zip(uniq, rng.integers(0, 2, len(uniq))))
    return np.array([side[g] for g in groups])


def fit_lstsq(X, y):
    A = np.column_stack([X, np.ones(len(X))])
    return np.linalg.lstsq(A, y, rcond=None)[0]


def nested(X: np.ndarray, y: np.ndarray, half: np.ndarray) -> float:
    """片方で線形の重みを決めて、もう片方で評価する（入れ替えて 2 回）。全体の RMSE を返す"""
    pred = np.zeros(len(y))
    for h in (0, 1):
        w = fit_lstsq(X[half != h], y[half != h])
        pred[half == h] = np.column_stack([X[half == h], np.ones((half == h).sum())]) @ w
    return rmse(pred, y)


def main():
    base_exp = next((a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--base=")), "exp040")
    names = [a for a in sys.argv[1:] if not a.startswith("--")]
    meta = json.loads((ROOT / "data" / "features" / base_exp / "meta.json").read_text(encoding="utf-8"))
    groups = np.array(meta["groups"])
    folds = fold_ids(pd.Series(meta["groups"]))
    y_all = np.load(ROOT / "data" / "features" / base_exp / "y.npy")
    m = folds == 0
    y, half = y_all[m], half_split(groups[m])
    trees = np.mean([np.load(ROOT / "output" / base_exp / "members" / f"{k}.npz")["oof"][m] for k in MEMBERS], axis=0)
    qwen = np.load(ROOT / "data" / "processed" / "llm_qwen3_1.7b" / "oof_fold0.npy")

    print(f"fold 0 ({m.sum()} rows)")
    print(f"  {base_exp} trees mean (LLM 入りの特徴量)       : {rmse(trees, y):.5f}  nested-linear {nested(trees[:, None], y, half):.5f}")
    print(f"  Qwen3-1.7B (exp039) 単独                    : {rmse(qwen, y):.5f}")
    for name in names:
        path = ROOT / "data" / "processed" / name / "oof_fold0.npy"
        if not path.exists():
            print(f"  {name}: なし")
            continue
        p = np.load(path)
        base = nested(trees[:, None], y, half)
        mix = nested(np.column_stack([trees, p]), y, half)
        w = fit_lstsq(np.column_stack([trees, p]), y)
        print(f"  {name:<28}: 単独 {rmse(p, y):.5f}  corr(Qwen) {np.corrcoef(p, qwen)[0, 1]:.4f}  "
              f"corr(trees) {np.corrcoef(p, trees)[0, 1]:.4f}  trees + これ {mix:.5f} ({mix - base:+.5f})  "
              f"重み trees {w[0]:.2f} / これ {w[1]:.2f}")


if __name__ == "__main__":
    main()
