"""Train the three levels on the PhySH problem / object / method multi-label task.

  level0  TF-IDF(title + abstract)  -> shared hidden 255 -> 3 output layers   (HW2-style MLP, new task)
  level1  SPECTER2 (frozen, cached) -> shared hidden 255 -> 3 output layers
  level2  SPECTER2 (frozen, cached) -> 3 separate hidden layers of 85 (problem / object / method),
                                       each predicting only its own category

Shared recipe: ReLU, dropout 0.3, Adam, BCE-with-logits (mean over labels, summed over the 3 categories),
early stopping on validation loss (weights of the best epoch are kept).

For every run (model x seed) writes $HW4_WORKDIR/runs/<model>_s<seed>/:
  model.pt, history.json, hidden.npy (float16, all papers, post-ReLU hidden layer; for level2 the
  concatenation [problem | object | method]), logits_<cat>.npy (float16, all papers).
"""
import argparse, json, time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
import torch.nn as nn
from sklearn.feature_extraction.text import TfidfVectorizer

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CATS, DATA, RUNS  # noqa: E402



class Shared(nn.Module):
    def __init__(self, d_in, n_out, hidden=255, dropout=0.3):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(d_in, hidden), nn.ReLU())
        self.drop = nn.Dropout(dropout)
        self.heads = nn.ModuleList([nn.Linear(hidden, n) for n in n_out])

    def forward(self, x):
        h = self.enc(x)
        z = self.drop(h)
        return [head(z) for head in self.heads], h


class Split(nn.Module):
    def __init__(self, d_in, n_out, hidden=255, dropout=0.3):
        super().__init__()
        k = hidden // len(n_out)
        self.encs = nn.ModuleList([nn.Sequential(nn.Linear(d_in, k), nn.ReLU()) for _ in n_out])
        self.drop = nn.Dropout(dropout)
        self.heads = nn.ModuleList([nn.Linear(k, n) for n in n_out])

    def forward(self, x):
        hs = [enc(x) for enc in self.encs]
        return [head(self.drop(h)) for head, h in zip(self.heads, hs)], torch.cat(hs, 1)


def load_inputs(kind, df, data):
    tr = (df["split"] == "train").to_numpy()
    if kind == "tfidf":
        vec = TfidfVectorizer(max_features=20000, ngram_range=(1, 2), min_df=2, sublinear_tf=True,
                              stop_words="english", dtype=np.float32)
        vec.fit(df.loc[tr, "text"])
        X = vec.transform(df["text"]).tocsr()
        return X
    X = np.load(data / "specter2.npy").astype(np.float32)
    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
    return (X - mu) / sd


def batch(X, idx):
    b = X[idx]
    if sp.issparse(b):
        b = b.toarray()
    return torch.from_numpy(np.asarray(b, dtype=np.float32))


def run(model_name, seed, X, Ys, df, args):
    torch.manual_seed(seed)
    np.random.seed(seed)
    n_out = [Y.shape[1] for Y in Ys]
    cls = Split if model_name == "level2" else Shared
    model = cls(X.shape[1], n_out, hidden=args.hidden, dropout=args.dropout)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.wd)
    bce = nn.BCEWithLogitsLoss()
    split = df["split"].to_numpy()
    tr, va = np.where(split == "train")[0], np.where(split == "val")[0]
    Yt = [torch.from_numpy(Y.astype(np.float32)) for Y in Ys]

    def loss_on(idx, train):
        model.train(train)
        out, _ = model(batch(X, idx))
        parts = [bce(o, Y[idx]) for o, Y in zip(out, Yt)]
        return sum(parts), parts

    best, best_state, bad, hist = np.inf, None, 0, []
    rng = np.random.default_rng(seed)
    t0 = time.time()
    for ep in range(1, args.epochs + 1):
        perm = rng.permutation(tr)
        tl = 0.0
        for s in range(0, len(perm), args.bs):
            idx = perm[s: s + args.bs]
            loss, _ = loss_on(idx, True)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tl += loss.item() * len(idx)
        with torch.no_grad():
            vl = sum(loss_on(va[s: s + 2048], False)[0].item() * len(va[s: s + 2048]) for s in range(0, len(va), 2048))
        tl, vl = tl / len(tr), vl / len(va)
        hist.append(dict(epoch=ep, train_loss=tl, val_loss=vl))
        if vl < best - 1e-5:
            best, bad = vl, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
        if ep % 5 == 0 or bad == 0:
            print(f"  [{model_name} s{seed}] ep {ep:3d} train {tl:.4f} val {vl:.4f}{' *' if bad == 0 else ''}", flush=True)
        if bad >= args.patience:
            break
    model.load_state_dict(best_state)
    model.eval()

    out_dir = RUNS / f"{model_name}_s{seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    H, L = [], [[] for _ in CATS]
    with torch.no_grad():
        for s in range(0, X.shape[0], 2048):
            o, h = model(batch(X, np.arange(s, min(s + 2048, X.shape[0]))))
            H.append(h.numpy())
            for i, x in enumerate(o):
                L[i].append(x.numpy())
    np.save(out_dir / "hidden.npy", np.concatenate(H).astype(np.float16))
    for c, l in zip(CATS, L):
        np.save(out_dir / f"logits_{c}.npy", np.concatenate(l).astype(np.float16))
    torch.save(model.state_dict(), out_dir / "model.pt")
    info = dict(model=model_name, seed=seed, best_val_loss=best, best_epoch=int(np.argmin([h["val_loss"] for h in hist]) + 1),
                epochs_run=len(hist), seconds=time.time() - t0,
                n_params=sum(p.numel() for p in model.parameters()), args=vars(args), history=hist)
    json.dump(info, open(out_dir / "history.json", "w"), indent=1)
    print(f"  [{model_name} s{seed}] best epoch {info['best_epoch']} val {best:.4f} "
          f"params {info['n_params']:,} {info['seconds']:.0f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="level0,level1,level2")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--hidden", type=int, default=255)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=0.0)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--threads", type=int, default=0)
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    data = DATA
    df = pd.read_parquet(data / "papers.parquet")
    lab = np.load(data / "labels.npz")
    Ys = [lab[f"Y_{c}"] for c in CATS]
    cache = {}
    for m in args.models.split(","):
        kind = "tfidf" if m == "level0" else "specter2"
        if kind not in cache:
            print(f"loading inputs: {kind}", flush=True)
            cache[kind] = load_inputs(kind, df, data)
            print(f"  shape {cache[kind].shape}", flush=True)
        for s in map(int, args.seeds.split(",")):
            run(m, s, cache[kind], Ys, df, args)


if __name__ == "__main__":
    main()
