"""Evaluations 1-3 on the 3,000 test papers.

E1  Label prediction, per category (problem / object / method):
      mAP (macro)   mean average precision over labels with >= 1 positive in test
      sample-AP     label-ranking average precision per paper, averaged over papers
      micro-F1      threshold on sigmoid scores chosen on validation (per category, max micro-F1);
                    the top-scoring label is always predicted (every paper has >= 1 label)
E2  Retrieval by category: each test paper queries the 20,930 train papers by cosine similarity.
    Relevant = shares >= 1 concept of that category with the query. Metric: nDCG@10 (binary relevance).
    Systems: untrained TF-IDF / SPECTER2 vectors; level0/level1 shared hidden layer (one vector for all
    categories); level0/level1 predicted probabilities of that category (control: a category-specific vector
    without splitting); level2 sub-vector of that category; level2 full concatenated vector.
E3  Same method across disciplines: like E2 for the method category, but candidates are restricted to train
    papers that share no PhySH discipline with the query. Metrics: nDCG@10 and Recall@10
    (relevant in top 10 / all relevant candidates).

Trained systems: mean +- sd over seeds. Writes results/hw4/metrics.json and results/hw4/summary.md (in the repo).
"""
import argparse, json, sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, label_ranking_average_precision_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CATS, DATA, RESULTS, RUNS  # noqa: E402
import train as train_mod  # noqa: E402

K = 10


def sigmoid(x):
    return 1 / (1 + np.exp(-x.astype(np.float32)))


def l2n(X):
    X = X.astype(np.float32)
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-8)


# ---------- E1 ----------
def e1(scores_val, scores_test, Yv, Yt):
    keep = Yt.sum(0) > 0
    mAP = average_precision_score(Yt[:, keep], scores_test[:, keep], average="macro")
    sap = label_ranking_average_precision_score(Yt, scores_test)

    def pred(S, t):
        P = (S >= t).astype(np.uint8)
        P[np.arange(len(S)), S.argmax(1)] = 1
        return P

    grid = np.arange(0.05, 0.96, 0.05)
    t = grid[np.argmax([f1_score(Yv, pred(scores_val, g), average="micro", zero_division=0) for g in grid])]
    f1 = f1_score(Yt, pred(scores_test, t), average="micro", zero_division=0)
    return dict(mAP=mAP, sample_AP=sap, micro_F1=f1, threshold=float(t))


# ---------- retrieval ----------
def topk(Q, C, mask=None, k=K, chunk=1000):
    """Q, C L2-normalised dense arrays (or sparse with normalised rows). Returns indices (nq, k)."""
    out = np.zeros((Q.shape[0], k), dtype=np.int64)
    for s in range(0, Q.shape[0], chunk):
        S = Q[s: s + chunk] @ C.T
        S = np.asarray(S.todense()) if hasattr(S, "todense") else S
        if mask is not None:
            S = np.where(mask[s: s + chunk], S, -np.inf)
        part = np.argpartition(-S, k, axis=1)[:, :k]
        order = np.argsort(-np.take_along_axis(S, part, 1), axis=1)
        out[s: s + chunk] = np.take_along_axis(part, order, 1)
    return out


def ranking_metrics(top, R):
    """top: (nq, K) candidate indices; R: (nq, nc) bool relevance (already restricted to allowed candidates)."""
    n_rel = R.sum(1)
    ok = n_rel > 0
    rel = np.take_along_axis(R, top, 1).astype(np.float32)
    disc = 1 / np.log2(np.arange(2, K + 2))
    dcg = (rel * disc).sum(1)
    idcg = np.array([disc[: min(K, n)].sum() for n in n_rel])
    ndcg = dcg[ok] / idcg[ok]
    recall = rel.sum(1)[ok] / n_rel[ok]
    return dict(nDCG10=float(ndcg.mean()), Recall10=float(recall.mean()), n_queries=int(ok.sum()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="level0,level1,level2")
    ap.add_argument("--summary-only", action="store_true", help="rewrite summary.md from results/metrics.json")
    args = ap.parse_args()
    if args.summary_only:
        write_summary(json.load(open(RESULTS / "metrics.json")))
        return
    data = DATA
    df = pd.read_parquet(data / "papers.parquet")
    lab = np.load(data / "labels.npz")
    Y = {c: lab[f"Y_{c}"] for c in CATS}
    sp = df["split"].to_numpy()
    tr, va, te = (np.where(sp == s)[0] for s in ["train", "val", "test"])

    # relevance matrices test x train
    R = {c: (Y[c][te].astype(np.float32) @ Y[c][tr].T.astype(np.float32)) > 0 for c in CATS}
    discs = sorted({d for ds in df["disciplines"] for d in ds})
    D = np.zeros((len(df), len(discs)), dtype=np.float32)
    for i, ds in enumerate(df["disciplines"]):
        for d in ds:
            D[i, discs.index(d)] = 1
    cross_mask = (D[te] @ D[tr].T) == 0
    R_cross = R["method"] & cross_mask
    print("relevant candidates per query (median):", {c: float(np.median(R[c].sum(1))) for c in CATS},
          "cross-discipline method:", float(np.median(R_cross.sum(1))), flush=True)

    # vectors for retrieval: system -> {cat or 'all': array over all papers}

    def retrieval(V):
        """V: dict cat -> vectors (all papers). Returns E2 per cat + E3."""
        res = {}
        for c in CATS:
            Vn = V[c]
            res[f"E2_{c}"] = ranking_metrics(topk(Vn[te], Vn[tr]), R[c])["nDCG10"]
        res["E3_method"] = ranking_metrics(topk(V["method"][te], V["method"][tr], mask=cross_mask), R_cross)
        return res

    results = defaultdict(list)  # system -> list of per-seed dicts

    # untrained references
    X = train_mod.load_inputs("tfidf", df, data)  # rows are already L2-normalised by TfidfVectorizer
    results["TF-IDF (untrained)"].append(retrieval({c: X for c in CATS}))
    S2 = l2n(np.load(data / "specter2.npy")) if (data / "specter2.npy").exists() else None
    if S2 is not None:
        results["SPECTER2 (untrained)"].append(retrieval({c: S2 for c in CATS}))

    for m in args.models.split(","):
        for run_dir in sorted(RUNS.glob(f"{m}_s*")):
            H = l2n(np.load(run_dir / "hidden.npy"))
            logits = {c: np.load(run_dir / f"logits_{c}.npy") for c in CATS}
            pred = {}
            for c in CATS:
                p = sigmoid(logits[c])
                pred[c] = e1(p[va], p[te], Y[c][va], Y[c][te])
            name = {"level0": "L0 TF-IDF MLP", "level1": "L1 SPECTER2 MLP", "level2": "L2 split SPECTER2"}[m]
            if m == "level2":
                k = H.shape[1] // 3
                Hraw = np.load(run_dir / "hidden.npy")
                sub = {c: l2n(Hraw[:, i * k:(i + 1) * k]) for i, c in enumerate(CATS)}
                r_sub = retrieval(sub)
                r_full = retrieval({c: H for c in CATS})
                results[f"{name}: category sub-vector"].append({**r_sub, "E1": pred})
                results[f"{name}: full vector"].append(r_full)
            else:
                r_h = retrieval({c: H for c in CATS})
                r_p = retrieval({c: l2n(sigmoid(logits[c])) for c in CATS})
                results[f"{name}: hidden vector"].append({**r_h, "E1": pred})
                results[f"{name}: predicted probs (control)"].append(r_p)
            print("done", run_dir.name, flush=True)

    RESULTS.mkdir(parents=True, exist_ok=True)
    json.dump(results, open(RESULTS / "metrics.json", "w"), indent=1, default=float)
    write_summary(results)


def ms(vals):
    vals = np.asarray(vals, dtype=float)
    return f"{vals.mean():.3f}" if len(vals) == 1 else f"{vals.mean():.3f} ± {vals.std(ddof=1):.3f}"


# Table layout. Keys are the system names used in metrics.json; values are the row labels shown.
E1_ROWS = [("L0 TF-IDF MLP: hidden vector", "L0 TF-IDF MLP (HW2 baseline)"),
           ("L1 SPECTER2 MLP: hidden vector", "L1 SPECTER2 MLP"),
           ("L2 split SPECTER2: category sub-vector", "L2 split SPECTER2")]
RET_MAIN = [("SPECTER2 (untrained)", "SPECTER2, untrained (baseline)"),
            ("L0 TF-IDF MLP: hidden vector", "L0 TF-IDF MLP: shared vector"),
            ("L1 SPECTER2 MLP: hidden vector", "L1 SPECTER2 MLP: shared vector"),
            ("L2 split SPECTER2: category sub-vector", "L2 split SPECTER2: category sub-vector")]
RET_ABL = [("L1 SPECTER2 MLP: hidden vector", "L1: shared vector"),
           ("L1 SPECTER2 MLP: predicted probs (control)", "L1: predicted probabilities of the category (control)"),
           ("L2 split SPECTER2: category sub-vector", "L2: category sub-vector"),
           ("L0 TF-IDF MLP: hidden vector", "L0: shared vector"),
           ("L0 TF-IDF MLP: predicted probs (control)", "L0: predicted probabilities of the category (control)")]
RET_OTHER = [("TF-IDF (untrained)", "TF-IDF, untrained"),
             ("L2 split SPECTER2: full vector", "L2: full concatenated vector (255-d)")]


def ret_table(results, rows):
    L = ["| System | problem | object | method | cross-discipline method nDCG@10 | cross-discipline method Recall@10 |",
         "|---|---|---|---|---|---|"]
    for key, label in rows:
        runs = results[key]
        L.append(f"| {label} | " + " | ".join(ms([r[f"E2_{c}"] for r in runs]) for c in CATS) + " | "
                 f"{ms([r['E3_method']['nDCG10'] for r in runs])} | {ms([r['E3_method']['Recall10'] for r in runs])} |")
    return L


def write_summary(results):
    n = results["SPECTER2 (untrained)"][0]["E3_method"]["n_queries"]
    L = ["# Results (test set, 3,000 papers)\n",
         "Trained systems: mean ± sd over 3 seeds. Untrained systems are deterministic (single value).\n",
         "## Label prediction (baseline: L0, the HW2-style MLP)\n",
         "| Model | Category | mAP (macro) | sample-AP | micro-F1 |", "|---|---|---|---|---|"]
    for key, label in E1_ROWS:
        runs = results[key]
        for c in CATS:
            L.append(f"| {label} | {c} | " + " | ".join(
                ms([r["E1"][c][k] for r in runs]) for k in ["mAP", "sample_AP", "micro_F1"]) + " |")
    L += ["\n## Retrieval (baseline: untrained SPECTER2 vectors)\n",
          "Each test paper queries the 20,930 training papers by cosine similarity. problem / object / method: nDCG@10, "
          "relevant = shares at least one concept of that category. Cross-discipline method: candidates restricted to "
          f"papers sharing no discipline with the query ({n} queries with at least one relevant candidate).\n"]
    L += ret_table(results, RET_MAIN)
    L += ["\n## Appendix A. Ablation: a per-category vector without splitting the hidden layer\n",
          "The control ranks by the model's predicted probabilities for that category's labels, so it gives each category "
          "its own vector without splitting the hidden layer. Note that this vector is the label prediction itself, "
          "and relevance is defined by shared labels, which favours it by construction.\n"]
    L += ret_table(results, RET_ABL)
    L += ["\n## Appendix B. Other references\n"]
    L += ret_table(results, RET_OTHER)
    (RESULTS / "summary.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
