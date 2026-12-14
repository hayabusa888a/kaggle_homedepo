"""exp039：LLM（Qwen3）+ LoRA の回帰モデルを 1 つの fold について学習し、その fold（学習に使っていない行）と test を予測する。

メンターの設定に合わせる：
- 入力：Search query / Product title / Brand / Description と、末尾の問いかけ文を 1 つのテキストにする（最大 256 トークン）。
  長い分は説明文の後ろから切り捨て、問いかけ文は必ず残す
- モデル：Qwen3 の本体（言語モデルの出力層なし）。最後のトークンの内部表現を線形層に通してスコアを 1 つ出す。
  線形層の初期値は重み 0・バイアスを train の平均の関連度にする（最初の予測が平均から始まる）
- 学習：本体の重みは固定し、LoRA（r=16、alpha=32、attention と MLP の全線形層）と線形層だけを学習する。
  損失は MSE、学習率は LoRA 5e-5・線形層 1e-4、1 エポック、warmup 5%、bf16、勾配チェックポイント、バッチ 8 × 2
fold は、ほかのモデルと同じ（元の検索語で分けた GroupKFold、5 fold。保存済みの入力ファイルから読む）。

GPU 用の仮想環境で実行する：
    .venv-gpu/Scripts/python.exe exp/exp039_llm_reg.py --model Qwen/Qwen3-1.7B --fold 0 --out-dir data/processed/llm_qwen3_1.7b
出力：<out-dir>/oof_fold{k}.npy（fold k の行の予測、train の行の順。関連度 1〜3 の尺度）、
      <out-dir>/test_fold{k}.npy（test の全行の予測、test.csv の行の順）、<out-dir>/lora_fold{k}/（LoRA と線形層の重み）
"""
import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
from safetensors.torch import load_file
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

INPUT_DIR = Path(__file__).resolve().parents[1] / "input"
ENCODING = "ISO-8859-1"
FOLD_SOURCE = INPUT_DIR.parent / "data" / "processed" / "ft_ce_bge_base_title_desc" / "input.json"
QUESTION = "\nHow relevant is the product to the search query?"
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def attribute_text(attr: pd.DataFrame) -> pd.Series:
    """商品ごとの属性を 1 つのテキストにする（exp044）。箇条書き（Bullet01〜）を先に、その後に「名前: 値」を並べる。
    ブランド名は別の行で入れるので除く"""
    a = attr.dropna(subset=["product_uid", "value"]).astype({"product_uid": int})
    a = a[a["name"] != "MFG Brand Name"]
    is_bullet = a["name"].str.startswith("Bullet")
    a = a.assign(line=np.where(is_bullet, "- " + a["value"].astype(str), a["name"] + ": " + a["value"].astype(str)),
                 order=np.where(is_bullet, 0, 1))
    a = a.sort_values(["product_uid", "order"], kind="stable")
    return a.groupby("product_uid")["line"].agg("\n".join)


def load_frames(input_field: str = "desc"):
    """train / test に説明文とブランド名を付けて返す。ブランド名は attributes.csv の MFG Brand Name（"Unbranded" は空にする）"""
    train = pd.read_csv(INPUT_DIR / "train.csv", encoding=ENCODING)
    test = pd.read_csv(INPUT_DIR / "test.csv", encoding=ENCODING)
    desc = pd.read_csv(INPUT_DIR / "product_descriptions.csv", encoding=ENCODING).set_index("product_uid")["product_description"]
    attr = pd.read_csv(INPUT_DIR / "attributes.csv", encoding=ENCODING)
    brand = attr.loc[attr["name"] == "MFG Brand Name", ["product_uid", "value"]].dropna()
    brand = brand[brand["value"].str.strip().str.lower() != "unbranded"]
    brand = brand.astype({"product_uid": int}).drop_duplicates("product_uid").set_index("product_uid")["value"]
    attrs = attribute_text(attr) if input_field == "attrs" else None
    for df in (train, test):
        df["desc"] = df["product_uid"].map(desc).fillna("")
        df["brand"] = df["product_uid"].map(brand).fillna("")
        if input_field == "attrs":
            # 属性のない商品（train の 24%）は説明文で代用する
            a = df["product_uid"].map(attrs)
            df["text_label"] = np.where(a.notna(), "Attributes", "Description")
            df["desc"] = a.fillna(df["desc"])
    return train, test


def fold_ids(train: pd.DataFrame) -> np.ndarray:
    """ほかのモデルと同じ fold 番号を、保存済みの入力ファイルから読む。
    元の検索語の GroupKFold（5 fold）だが、scikit-learn 1.9 では GroupKFold の分け方が変わり、
    GPU 用の環境（1.9.1）で計算し直すと、メインの環境（1.8.0）で作った fold と 2 割しか一致しないため"""
    data = json.loads(FOLD_SOURCE.read_text(encoding="utf-8"))["train"]
    assert len(data) == len(train) and all(t == r[1].split(". ", 1)[0] or r[1].startswith(t)
                                           for t, r in zip(train["product_title"], data)), "row order mismatch"
    return np.array([r[3] for r in data])


def lora_targets(base) -> list[str]:
    """Qwen 型の層の名前（LORA_TARGETS）がそろうモデルはそれを使う。
    そろわないモデル（LFM2 など、名前が違う）は、すべての線形層に LoRA をかける"""
    names = {n.split(".")[-1] for n, m in base.named_modules() if isinstance(m, torch.nn.Linear)}
    targets = LORA_TARGETS if set(LORA_TARGETS) <= names else sorted(names)
    print(f"lora targets: {targets}", flush=True)
    return targets


def encode(df: pd.DataFrame, tokenizer, max_length: int) -> list[list[int]]:
    """1 行ごとにトークン列を作る。説明文だけを、全体が max_length に収まるよう後ろから切り詰める"""
    label = df["text_label"] if "text_label" in df else "Description"
    heads = ("Search query: " + df["search_term"] + "\nProduct title: " + df["product_title"]
             + "\nBrand: " + df["brand"] + "\n" + label + ": ").tolist()
    # トークナイザーが標準で文頭トークン（BOS）を付けるモデル（Gemma、LFM2 など）だけ、先頭に付ける。
    # Qwen・Granite・OLMo-2 は標準で付けないので、今までと同じ
    adds_bos = tokenizer.bos_token_id is not None and tokenizer("x")["input_ids"][:1] == [tokenizer.bos_token_id]
    bos = [tokenizer.bos_token_id] if adds_bos else []
    head_ids = [bos + h for h in tokenizer(heads, add_special_tokens=False)["input_ids"]]
    tail_ids = tokenizer(QUESTION, add_special_tokens=False)["input_ids"]
    # 説明文は商品ごとに 1 回だけトークン化する（長い説明文は先に文字数で切っておく）
    uniq = df["desc"].drop_duplicates()
    uniq_ids = dict(zip(uniq, tokenizer([d[:3000] for d in uniq], add_special_tokens=False)["input_ids"]))
    out = []
    for h, d in zip(head_ids, df["desc"]):
        budget = max_length - len(tail_ids) - len(h)
        if budget < 0:  # 検索語とタイトルだけで長すぎる場合（まれ）は、先頭部分を切る
            out.append(h[: max_length - len(tail_ids)] + tail_ids)
        else:
            out.append(h + uniq_ids[d][:budget] + tail_ids)
    return out


def collate(seqs: list[list[int]], pad_id: int):
    """右詰めでパディングし、(input_ids, attention_mask, 最後のトークンの位置) を返す"""
    n = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), n), pad_id, dtype=torch.long)
    mask = torch.zeros((len(seqs), n), dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, : len(s)] = torch.tensor(s)
        mask[i, : len(s)] = 1
    return ids.cuda(), mask.cuda(), torch.tensor([len(s) - 1 for s in seqs]).cuda()


def score(model, head, ids, mask, last):
    hidden = model(input_ids=ids, attention_mask=mask).last_hidden_state
    return head(hidden[torch.arange(len(last), device=ids.device), last].float()).squeeze(-1)


@torch.no_grad()
def predict(model, head, seqs, pad_id, batch_size, label=""):
    """長さ順に並べてまとめて予測し、元の順に戻す"""
    order = np.argsort([-len(s) for s in seqs])
    out = np.zeros(len(seqs), dtype=np.float32)
    t0 = time.time()
    for b, start in enumerate(range(0, len(seqs), batch_size)):
        idx = order[start : start + batch_size]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out[idx] = score(model, head, *collate([seqs[i] for i in idx], pad_id)).float().cpu().numpy()
        if b % 500 == 0 and b:
            done = start + len(idx)
            print(f"predict {label} {done}/{len(seqs)} elapsed {(time.time() - t0) / 60:.1f}min "
                  f"eta {(time.time() - t0) / done * (len(seqs) - done) / 60:.1f}min", flush=True)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen3-1.7B")
    p.add_argument("--fold", type=int, required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--max-length", type=int, default=256)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--predict-batch-size", type=int, default=32)
    p.add_argument("--epochs", type=float, default=1)
    p.add_argument("--lr", type=float, default=5e-5, help="LoRA の学習率")
    p.add_argument("--head-lr", type=float, default=1e-4, help="線形層の学習率")
    p.add_argument("--warmup-ratio", type=float, default=0.05)
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--lora-dropout", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=42)
    # 動作確認用：学習のステップ数と、予測する行数を減らす
    p.add_argument("--max-steps", type=int, default=None)
    p.add_argument("--limit-predict", type=int, default=None)
    # 速度の改善：学習のバッチを長さの近い行でまとめ、パディングを減らす（exp041）
    p.add_argument("--bucket", action="store_true", help="長さの近い行でバッチを作る")
    p.add_argument("--bucket-chunk", type=int, default=64, help="何バッチ分ずつ並べ替えるか")
    p.add_argument("--skip-test", action="store_true", help="test を予測しない（比較用。oof だけ保存）")
    p.add_argument("--input-field", default="desc", choices=["desc", "attrs"],
                   help="タイトルの後に入れる商品の情報（desc：説明文、attrs：属性。属性のない商品は説明文）")
    p.add_argument("--ckpt-every", type=int, default=300, help="学習の途中経過を何ステップごとに保存するか（0 で保存しない。中断後の再開用）")
    p.add_argument("--no-grad-ckpt", action="store_true", help="勾配チェックポイントを使わない（メモリを使って速くする）")
    p.add_argument("--load-4bit", action="store_true", help="元のモデルの重みを 4bit で読み込む（QLoRA。exp052）")
    args = p.parse_args()

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    oof_path, test_path = out_dir / f"oof_fold{args.fold}.npy", out_dir / f"test_fold{args.fold}.npy"
    # 再開用：学習の途中経過（ckpt）と、学習を終えた LoRA と線形層（adapter_dir、head.pt を最後に書く）
    ckpt_path, adapter_dir = out_dir / f"ckpt_fold{args.fold}.pt", out_dir / f"lora_fold{args.fold}"
    trained = (adapter_dir / "head.pt").exists()
    if oof_path.exists() and (test_path.exists() or args.skip_test):
        print(f"fold {args.fold}: cached", flush=True)
        return

    train, test = load_frames(args.input_field)
    folds = fold_ids(train)
    tr_idx, va_idx = np.where(folds != args.fold)[0], np.where(folds == args.fold)[0]
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    t0 = time.time()
    tr_seqs, te_seqs = encode(train, tokenizer, args.max_length), encode(test, tokenizer, args.max_length)
    lens = np.array([len(s) for s in tr_seqs])
    print(f"device={torch.cuda.get_device_name(0)} fold={args.fold} train={len(tr_idx)} valid={len(va_idx)} "
          f"test={len(te_seqs)} tokens mean={lens.mean():.0f} max={lens.max()} at_limit={(lens == args.max_length).mean():.1%} "
          f"(tokenize {time.time() - t0:.0f}s)", flush=True)
    y = train["relevance"].to_numpy(dtype=np.float32)

    if args.load_4bit:  # 7〜8B を 8GB の GPU に載せるため、元の重みを 4bit に縮める（QLoRA。LoRA と線形層は bf16 のまま学習する）
        from transformers import BitsAndBytesConfig
        qcfg = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                                  bnb_4bit_compute_dtype=torch.bfloat16)
        base = AutoModel.from_pretrained(args.model, dtype=torch.bfloat16, attn_implementation="sdpa",
                                         quantization_config=qcfg, device_map={"": 0})
    else:
        base = AutoModel.from_pretrained(args.model, dtype=torch.bfloat16, attn_implementation="sdpa").cuda()
    base.config.use_cache = False
    if not args.no_grad_ckpt:
        base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        base.enable_input_require_grads()
    model = get_peft_model(base, LoraConfig(r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout,
                                            target_modules=lora_targets(base)))
    head = torch.nn.Linear(base.config.hidden_size, 1).cuda()
    torch.nn.init.zeros_(head.weight)
    torch.nn.init.constant_(head.bias, float(y[tr_idx].mean()))
    lora_params = [p for p in model.parameters() if p.requires_grad]
    print(f"trainable params: lora {sum(p.numel() for p in lora_params) / 1e6:.1f}M + head "
          f"{sum(p.numel() for p in head.parameters())} / base {sum(p.numel() for p in base.parameters()) / 1e6:.0f}M", flush=True)

    steps_per_epoch = math.ceil(len(tr_idx) / (args.batch_size * args.grad_accum))
    total = args.max_steps or int(steps_per_epoch * args.epochs)
    opt = torch.optim.AdamW([{"params": lora_params, "lr": args.lr}, {"params": head.parameters(), "lr": args.head_lr}],
                            weight_decay=0.0)
    sched = get_linear_schedule_with_warmup(opt, int(total * args.warmup_ratio), total)

    model.train()
    rng = np.random.default_rng(args.seed)
    # 最後のステップでは、バッチ × 勾配をためる回数 × ステップ数が学習の行数を少し超えるので、並べ順を 1 周分多めに用意する
    batches = []
    for _ in range(math.ceil(args.epochs) + 1):
        perm = rng.permutation(tr_idx)
        if not args.bucket:
            batches += [perm[i : i + args.batch_size] for i in range(0, len(perm), args.batch_size)]
            continue
        # 並べ順を「bucket_chunk バッチ分」ずつに区切り、その中で長さ順に並べてからバッチにする。
        # バッチの順番はシャッフルし直す（長さが学習の進み具合と相関しないように）
        size = args.batch_size * args.bucket_chunk
        ep = []
        for c in range(0, len(perm), size):
            chunk = perm[c : c + size]
            chunk = chunk[np.argsort([-len(tr_seqs[i]) for i in chunk], kind="stable")]
            ep += [chunk[i : i + args.batch_size] for i in range(0, len(chunk), args.batch_size)]
        batches += [ep[j] for j in rng.permutation(len(ep))]
    step, micro, run_loss, run_n, t0 = 0, 0, 0.0, 0, time.time()
    tok_real = tok_pad = 0
    trainable = {n: p for n, p in model.named_parameters() if p.requires_grad}
    if trained:  # 学習は終わっている（予測の途中で止まった）ので、保存した重みを読んで予測だけする
        set_peft_model_state_dict(model, load_file(adapter_dir / "adapter_model.safetensors"))
        head.load_state_dict(torch.load(adapter_dir / "head.pt", map_location="cuda"))
        step = total
        print(f"fold {args.fold}: loaded trained weights from {adapter_dir}", flush=True)
    elif ckpt_path.exists():  # 中断した学習の続きから始める（バッチの並び順は seed で決まるので、micro の位置から続ける）
        ck = torch.load(ckpt_path, map_location="cuda", weights_only=False)
        with torch.no_grad():
            for n, p in trainable.items():
                p.copy_(ck["lora"][n])
        head.load_state_dict(ck["head"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        step, micro = ck["step"], ck["micro"]
        torch.set_rng_state(ck["rng_cpu"].cpu()); torch.cuda.set_rng_state(ck["rng_cuda"].cpu())
        print(f"fold {args.fold}: resumed from step {step}/{total}", flush=True)
    step0 = step
    while step < total:
        idx = batches[micro]
        micro += 1
        bl = [len(tr_seqs[i]) for i in idx]
        tok_real += sum(bl); tok_pad += max(bl) * len(bl)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred = score(model, head, *collate([tr_seqs[i] for i in idx], pad_id))
        loss = torch.nn.functional.mse_loss(pred.float(), torch.from_numpy(y[idx]).cuda())
        (loss / args.grad_accum).backward()
        run_loss += loss.item(); run_n += 1
        if micro % args.grad_accum == 0:
            torch.nn.utils.clip_grad_norm_(lora_params + list(head.parameters()), 1.0)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
            step += 1
            if step % 100 == 0 or step == total:
                el = time.time() - t0
                print(f"step {step}/{total} loss(mse) {run_loss / run_n:.4f} rmse {math.sqrt(run_loss / run_n):.4f} "
                      f"elapsed {el / 60:.1f}min eta {el / (step - step0) * (total - step) / 60:.1f}min "
                      f"gpu_mem_peak={torch.cuda.max_memory_allocated() / 2**30:.1f}GB pad_eff={tok_real / tok_pad:.3f}", flush=True)
                run_loss, run_n = 0.0, 0
            if args.ckpt_every and step % args.ckpt_every == 0 and step < total:
                tmp = ckpt_path.with_suffix(".tmp")
                torch.save({"lora": {n: p.detach() for n, p in trainable.items()}, "head": head.state_dict(),
                            "opt": opt.state_dict(), "sched": sched.state_dict(), "step": step, "micro": micro,
                            "rng_cpu": torch.get_rng_state(), "rng_cuda": torch.cuda.get_rng_state()}, tmp)
                tmp.replace(ckpt_path)  # 書き込み途中で止まっても前のチェックポイントが壊れないように、書き終えてから置き換える
    train_min = (time.time() - t0) / 60
    print(f"fold {args.fold}: train done {train_min:.1f}min bucket={args.bucket} pad_eff={tok_real / max(tok_pad, 1):.3f}", flush=True)

    if not trained:
        model.save_pretrained(adapter_dir)
        torch.save(head.state_dict(), adapter_dir / "head.pt")
        ckpt_path.unlink(missing_ok=True)
    model.eval()
    if not args.load_4bit:  # 4bit の本体に統合すると丸め誤差で予測が崩れ、メモリも増えるため、4bit では統合しない
        model = model.merge_and_unload()  # 予測の前に LoRA を本体に統合して速くする
    if not args.no_grad_ckpt:
        model.gradient_checkpointing_disable()
    torch.cuda.empty_cache()

    lim = args.limit_predict
    va_pred = predict(model, head, [tr_seqs[i] for i in va_idx[:lim]], pad_id, args.predict_batch_size, "valid")
    va_rmse = float(np.sqrt(np.mean((np.clip(va_pred, 1, 3) - y[va_idx[:lim]]) ** 2)))
    print(f"fold {args.fold}: valid rmse={va_rmse:.5f} (clip 1-3) pred_mean={va_pred.mean():.3f} pred_std={va_pred.std():.4f} "
          f"pearson={np.corrcoef(va_pred, y[va_idx[:lim]])[0, 1]:.4f}", flush=True)
    te_pred = np.zeros(1) if args.skip_test else predict(model, head, te_seqs[:lim], pad_id, args.predict_batch_size, "test")
    if lim is None:
        np.save(oof_path, va_pred)
        if not args.skip_test:
            np.save(test_path, te_pred)
    print(f"fold {args.fold}: done, valid rmse={va_rmse:.5f} test_mean={te_pred.mean():.3f} "
          f"total {(time.time() - t0) / 60:.1f}min gpu_mem_peak={torch.cuda.max_memory_allocated() / 2**30:.1f}GB", flush=True)


if __name__ == "__main__":
    main()
