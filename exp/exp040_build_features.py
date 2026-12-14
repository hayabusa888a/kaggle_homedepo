"""exp040（準備）: exp036 の特徴量に、LLM（Qwen3 + LoRA の回帰、exp039）のスコアと、その同じ検索語の中での相対値を加える。

- train: OOF（その行を学習に使っていない fold のモデルの予測）
- test（X_test.npz）: 5 つの fold のモデルの予測の平均
- test（X_test_dense_fold{k}.npy）: fold k のモデルの予測（exp024 の方式）
数値の特徴量の末尾に 4 列を加える。あわせて、LLM 単体の提出ファイルと、スタッキング用のメンバー
（output/exp040/members/llm_qwen3.npz）を作る。
    python exp/exp040_build_features.py [LLM の出力フォルダ名（既定 llm_qwen3_1.7b）]
exp043 では、exp040 の特徴量に 2 本目の LLM（Granite）を加えるのに使う：
    python exp/exp040_build_features.py llm_granite3.1_2b --src=exp040 --dst=exp043 --col=llm_granite
"""
import json
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from scipy import sparse

from src.data import load_data
from src.features import group_relative_features
from src.finetune import fold_ids
from src.utils import ROOT, get_logger

OPT = dict(a[2:].split("=", 1) for a in sys.argv[1:] if a.startswith("--"))
POS = [a for a in sys.argv[1:] if not a.startswith("--")]
SRC, DST = OPT.get("src", "exp036"), OPT.get("dst", "exp040")
SRC_DIR, DST_DIR = ROOT / "data" / "features" / SRC, ROOT / "data" / "features" / DST
LLM_DIR = ROOT / "data" / "processed" / (POS[0] if POS else "llm_qwen3_1.7b")
COL = OPT.get("col", "llm_qwen3")


def main():
    DST_DIR.mkdir(parents=True, exist_ok=True)
    logger = get_logger(ROOT / "output" / f"{DST}_features_log.txt")
    meta = json.loads((SRC_DIR / "meta.json").read_text(encoding="utf-8"))
    names, n = meta["feature_names"], meta["n_dense"]
    folds = fold_ids(pd.Series(meta["groups"]))  # メインの環境（scikit-learn 1.8.0）で、ほかのモデルと同じ分け方
    y = np.load(SRC_DIR / "y.npy")
    train, test = load_data()
    assert train["id"].tolist() == meta["train_id"] and test["id"].tolist() == meta["test_id"]

    oof = np.zeros(len(y), dtype=np.float32)
    for k in range(5):
        oof[folds == k] = np.load(LLM_DIR / f"oof_fold{k}.npy")
    # test の予測がない fold（exp050 の Gemma-2-9B は fold 2〜4 で test を予測しない）は、ある fold の平均で代える
    have = {k: np.load(LLM_DIR / f"test_fold{k}.npy") for k in range(5) if (LLM_DIR / f"test_fold{k}.npy").exists()}
    test_mean = np.mean(list(have.values()), axis=0)
    test_k = [have.get(k, test_mean) for k in range(5)]
    logger.info(f"test predictions from folds {sorted(have)}")
    logger.info(f"{COL} ({LLM_DIR.name}): standalone OOF rmse {np.sqrt(np.mean((np.clip(oof, 1, 3) - y) ** 2)):.5f}, "
                + ", ".join(f"fold{k} {np.sqrt(np.mean((np.clip(oof[folds == k], 1, 3) - y[folds == k]) ** 2)):.5f}" for k in range(5)))
    cmp = [c for c in ["ft_ce_large_title_desc", "ft_ce_deberta_title_desc", "ft_ce_modernbert_title_desc", "llm_qwen3"] if c in names]
    ft = sparse.load_npz(SRC_DIR / "X_train.npz").tocsr()[:, [names.index(c) for c in cmp]].toarray()
    for j, c in enumerate(cmp):
        logger.info(f"corr({COL}, {c}) = {np.corrcoef(oof, ft[:, j])[0, 1]:.4f}")

    X, X_test = sparse.load_npz(SRC_DIR / "X_train.npz").tocsr(), sparse.load_npz(SRC_DIR / "X_test.npz").tocsr()
    dense_tr = pd.DataFrame(X[:, :n].toarray(), columns=names[:n])
    group_key = pd.Series(meta["groups"] + test["search_term"].tolist())

    def add(tr: pd.DataFrame, te: pd.DataFrame, te_scores: np.ndarray):
        """新しい列とその相対値を末尾に加える（相対値は train + test を合わせて集計する）"""
        tr, te = tr.copy(), te.copy()
        tr[COL], te[COL] = oof, te_scores
        grp = group_relative_features(pd.concat([tr, te], ignore_index=True), group_key, [COL], prefix="q")
        for c in [f"q_{COL}_diff_mean", f"q_{COL}_diff_max", f"q_{COL}_rank"]:
            tr[c], te[c] = grp[c].to_numpy()[: len(tr)], grp[c].to_numpy()[len(tr):]
        return tr, te

    tr_new, te_new = add(dense_tr, pd.DataFrame(X_test[:, :n].toarray(), columns=names[:n]), np.mean(test_k, axis=0))
    sparse.save_npz(DST_DIR / "X_train.npz", sparse.hstack([sparse.csr_matrix(tr_new.to_numpy(np.float32)), X[:, n:]], format="csr"), compressed=False)
    sparse.save_npz(DST_DIR / "X_test.npz", sparse.hstack([sparse.csr_matrix(te_new.to_numpy(np.float32)), X_test[:, n:]], format="csr"), compressed=False)
    np.save(DST_DIR / "y.npy", y)
    new_names = list(tr_new.columns)
    meta.update({"feature_names": new_names + names[n:], "n_dense": len(new_names)})
    (DST_DIR / "meta.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    for k in range(5):
        te_k = pd.DataFrame(np.load(SRC_DIR / f"X_test_dense_fold{k}.npy"), columns=names[:n])
        _, te_k = add(dense_tr, te_k, test_k[k])
        np.save(DST_DIR / f"X_test_dense_fold{k}.npy", te_k.to_numpy(dtype=np.float32))
    # 単体の LLM の提出ファイルも作る（5 つの fold の平均、1〜3 に切る）
    out = ROOT / "output" / DST
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"id": test["id"], "relevance": np.clip(np.mean(test_k, axis=0), 1, 3)}).to_csv(out / f"submission_{COL}_only.csv", index=False)
    np.save(out / f"{COL}_oof.npy", oof)
    # スタッキング（exp034_stack.py --exp=exp040）で、LLM 単体の予測もメンバーとして混ぜられるようにする
    (out / "members").mkdir(exist_ok=True)
    np.savez(out / "members" / f"{COL}.npz", oof=np.clip(oof, 1, 3), test=np.clip(np.mean(test_k, axis=0), 1, 3))
    logger.info(f"saved: {DST_DIR} (n_dense {len(new_names)})")


if __name__ == "__main__":
    main()
