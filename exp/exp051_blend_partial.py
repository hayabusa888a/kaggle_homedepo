"""exp051：Gemma-2-9B の 5 fold（exp050）が終わる前に、終わった fold だけで exp049 の linear_trees に混ぜる。

Gemma-2-9B のスコアは終わった fold の行にしかないので、木の特徴量には入れられない。
代わりに、exp049 の linear_trees（木の 11 メンバーの重み付き平均。重みは fold を分けて決めた nested 版）と
Gemma-2-9B の予測を線形に混ぜる。混ぜる重みは終わった fold の行で決める。
評価は exp042 と同じで、検索語で 2 つに分けた片方で重みを決めて、もう片方で測る（入れ替えて 2 回）。
test は、終わった fold のモデルの test 予測の平均を使う。
    python exp/exp051_blend_partial.py [LLM の出力フォルダ名（既定 llm_gemma2_9b）]
"""
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent))
sys.argv = [sys.argv[0], "--exp=exp049"] + sys.argv[1:]

import numpy as np
import pandas as pd

import exp034_members as m34
from exp023_blend import fit_weights
from exp034_stack import TREES
from exp042_eval_fold0 import fit_lstsq, half_split, nested, rmse

m23 = m34.m23
LLM = next((a for a in sys.argv[1:] if not a.startswith("--")), "llm_gemma2_9b")
OUT = m23.ROOT / "output" / "exp051"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    data = m23.Data()
    y, folds = data.y, data.folds
    groups = np.asarray(data.meta["groups"])
    P = np.column_stack([np.load(m34.MEMBER_DIR / f"{k}.npz")["oof"] for k in TREES])
    P_test = np.column_stack([np.load(m34.MEMBER_DIR / f"{k}.npz")["test"] for k in TREES])
    # exp034_stack.py と同じ linear_trees（OOF は fold ごとに重みを決めた nested 版）
    base = np.zeros(len(y))
    for k in range(5):
        base[folds == k] = P[folds == k] @ fit_weights(P[folds != k], y[folds != k])
    base_test = np.clip(P_test @ fit_weights(P, y), 1, 3)
    print(f"exp049 linear_trees: nested CV {rmse(base, y):.5f}")

    llm_dir = m23.ROOT / "data" / "processed" / LLM
    done = [k for k in range(5) if (llm_dir / f"oof_fold{k}.npy").exists()]
    with_test = [k for k in done if (llm_dir / f"test_fold{k}.npy").exists()]
    m = np.isin(folds, done)
    llm = np.zeros(len(y))
    for k in done:
        llm[folds == k] = np.load(llm_dir / f"oof_fold{k}.npy")
    llm_test = np.mean([np.load(llm_dir / f"test_fold{k}.npy") for k in with_test], axis=0)
    print(f"{LLM}: folds {done}（test は {with_test} の平均）, {m.sum()} rows, 単独 {rmse(llm[m], y[m]):.5f}, "
          f"corr(linear_trees) {np.corrcoef(llm[m], base[m])[0, 1]:.4f}")

    half = half_split(groups[m])
    b, b_mix = nested(base[m][:, None], y[m], half), nested(np.column_stack([base[m], llm[m]]), y[m], half)
    for k in done:
        mk = folds[m] == k
        print(f"  fold {k}: linear_trees {rmse(base[m][mk], y[m][mk]):.5f}")
    w = fit_lstsq(np.column_stack([base[m], llm[m]]), y[m])
    print(f"終わった fold の行で：linear_trees（再線形）{b:.5f} → + {LLM} {b_mix:.5f} ({b_mix - b:+.5f})")
    print(f"重み linear_trees {w[0]:.4f} / {LLM} {w[1]:.4f} / 切片 {w[2]:.4f}")

    pred = np.clip(w[0] * base_test + w[1] * llm_test + w[2], 1, 3)
    test_csv = pd.read_csv(m23.ROOT / "input" / "test.csv", encoding="ISO-8859-1")
    path = OUT / f"submission_linear_trees_{LLM}.csv"
    pd.DataFrame({"id": test_csv["id"], "relevance": pred}).to_csv(path, index=False)
    print(f"test mean: linear_trees {base_test.mean():.4f}, blend {pred.mean():.4f}, "
          f"corr {np.corrcoef(base_test, pred)[0, 1]:.4f}, rmse 差 {np.sqrt(np.mean((base_test - pred) ** 2)):.4f}")
    print(f"saved {path}")


if __name__ == "__main__":
    main()
