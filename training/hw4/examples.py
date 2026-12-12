"""Qualitative examples and failure analysis for the cross-discipline method retrieval (evaluation 3).

For each test paper, retrieve the 10 nearest training papers from other disciplines (sharing no PhySH discipline)
with (a) the L1 shared hidden vector and (b) the L2 method sub-vector (seed 0), and compute nDCG@10 per query
(relevant = shares a method concept). Writes results/hw4/examples.md and results/hw4/examples.json with:
  - successes: queries where L2 is good and better than L1, with their top neighbours;
  - failures: queries where L2 finds no relevant paper although relevant candidates exist;
  - what the top-10 neighbours share with the query (method / object / problem concepts), for L1 vs L2;
  - nDCG@10 by the query's primary discipline and by how common its method concepts are.
"""
import argparse, json, sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CATS, DATA, RESULTS, RUNS  # noqa: E402
from evaluate import l2n, topk  # noqa: E402

K = 10
DISC = 1 / np.log2(np.arange(2, K + 2))


def per_query_ndcg(top, R):
    rel = np.take_along_axis(R, top, 1).astype(np.float32)
    n_rel = R.sum(1)
    idcg = np.array([DISC[: min(K, n)].sum() if n else np.nan for n in n_rel])
    return (rel * DISC).sum(1) / idcg, rel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n", type=int, default=3, help="examples per group")
    args = ap.parse_args()
    df = pd.read_parquet(DATA / "papers.parquet")
    lab = dict(np.load(DATA / "labels.npz"))
    Y = {c: lab[f"Y_{c}"] for c in CATS}
    names = {c: [x["label"] for x in v] for c, v in json.load(open(DATA / "concepts.json")).items()}
    sp = df["split"].to_numpy()
    tr, te = np.where(sp == "train")[0], np.where(sp == "test")[0]

    discs = sorted({d for ds in df["disciplines"] for d in ds})
    D = np.zeros((len(df), len(discs)), dtype=np.float32)
    for i, ds in enumerate(df["disciplines"]):
        D[i, [discs.index(d) for d in ds]] = 1
    mask = (D[te] @ D[tr].T) == 0
    share = {c: (Y[c][te].astype(np.float32) @ Y[c][tr].T.astype(np.float32)) > 0 for c in CATS}
    R = share["method"] & mask

    H1 = l2n(np.load(RUNS / f"level1_s{args.seed}" / "hidden.npy"))
    H2 = np.load(RUNS / f"level2_s{args.seed}" / "hidden.npy")
    k = H2.shape[1] // 3
    M2 = l2n(H2[:, 2 * k:3 * k])  # method sub-vector
    tops = {"L1 shared vector": topk(H1[te], H1[tr], mask=mask), "L2 method sub-vector": topk(M2[te], M2[tr], mask=mask)}
    nd = {s: per_query_ndcg(t, R)[0] for s, t in tops.items()}
    ok = R.sum(1) > 0

    # what do the retrieved papers share with the query?
    shares = {}
    for s, t in tops.items():
        shares[s] = {c: float(np.take_along_axis(share[c], t, 1)[ok].mean()) for c in CATS}

    # by primary discipline and by method-label frequency
    first = df["disciplines"].map(lambda d: d[0] if len(d) else "none").to_numpy()[te]
    by_disc = []
    for d in pd.Series(first[ok]).value_counts().index:
        sel = ok & (first == d)
        if sel.sum() >= 30:
            by_disc.append(dict(discipline=d, n=int(sel.sum()), **{s: float(np.nanmean(v[sel])) for s, v in nd.items()}))
    freq = Y["method"][tr].sum(0)
    q_freq = np.array([freq[Y["method"][i].astype(bool)].max() for i in te])  # most common method label of the query
    bins = [(0, 100), (100, 300), (300, 1000), (1000, 10 ** 9)]
    by_freq = []
    for lo, hi in bins:
        sel = ok & (q_freq >= lo) & (q_freq < hi)
        by_freq.append(dict(most_common_method_label_train_count=f"{lo}-{hi if hi < 1e9 else 'max'}", n=int(sel.sum()),
                            **{s: float(np.nanmean(v[sel])) for s, v in nd.items()}))

    def describe(qi, system, n_show=3):
        i = te[qi]
        q = dict(doi=df.doi[i], title=df.title[i], discipline=first[qi],
                 method=[names["method"][j] for j in np.flatnonzero(Y["method"][i])],
                 object=[names["object"][j] for j in np.flatnonzero(Y["object"][i])],
                 n_relevant_candidates=int(R[qi].sum()),
                 ndcg={s: float(v[qi]) for s, v in nd.items()}, neighbours=[])
        for j in tops[system][qi][:n_show]:
            c = tr[j]
            q["neighbours"].append(dict(title=df.title[c], discipline=list(df.disciplines[c])[:1],
                                        method=[names["method"][t] for t in np.flatnonzero(Y["method"][c])],
                                        object=[names["object"][t] for t in np.flatnonzero(Y["object"][c])],
                                        shares_method=bool(share["method"][qi, j]), shares_object=bool(share["object"][qi, j])))
        return q

    l1, l2 = nd["L1 shared vector"], nd["L2 method sub-vector"]
    gain = np.where(ok, l2 - l1, -np.inf)
    # successes: L2 clearly better, and not a lucky hit (at least 10 relevant candidates)
    succ = [qi for qi in np.argsort(-gain) if ok[qi] and l2[qi] >= 0.8 and R[qi].sum() >= 10][: args.n]
    fail_pool = np.where(ok & (l2 == 0))[0]
    fail = list(fail_pool[np.argsort(-R[fail_pool].sum(1))][: args.n])  # zero hits despite many relevant candidates
    out = dict(seed=args.seed, n_queries=int(ok.sum()),
               mean_ndcg={s: float(np.nanmean(v[ok])) for s, v in nd.items()},
               zero_hit_queries={s: int(((v == 0) & ok).sum()) for s, v in nd.items()},
               l2_better=int(((l2 > l1) & ok).sum()), l1_better=int(((l1 > l2) & ok).sum()),
               top10_share_rate=shares, by_discipline=by_disc, by_method_frequency=by_freq,
               successes=[describe(q, "L2 method sub-vector") for q in succ],
               failures=[describe(q, "L2 method sub-vector") for q in fail])
    RESULTS.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(RESULTS / "examples.json", "w"), indent=1)
    write_md(out)


def write_md(o):
    S = ["L1 shared vector", "L2 method sub-vector"]
    L = ["# Examples and failure analysis: same method, other disciplines\n",
         f"Seed {o['seed']}; {o['n_queries']} test queries with at least one relevant candidate. "
         f"Mean nDCG@10: L1 {o['mean_ndcg'][S[0]]:.3f}, L2 {o['mean_ndcg'][S[1]]:.3f}. "
         f"L2 better on {o['l2_better']} queries, L1 better on {o['l1_better']}. "
         f"Queries with no relevant paper in the top 10: L1 {o['zero_hit_queries'][S[0]]}, L2 {o['zero_hit_queries'][S[1]]}.\n",
         "## What the top-10 neighbours share with the query\n",
         "Share of retrieved papers that have at least one concept of each aspect in common with the query.\n",
         "| System | method | object | problem |", "|---|---|---|---|"]
    for s in S:
        r = o["top10_share_rate"][s]
        L.append(f"| {s} | {r['method']:.3f} | {r['object']:.3f} | {r['problem']:.3f} |")
    L += ["\n## nDCG@10 by the query's primary discipline (>= 30 queries)\n", "| Discipline | n | L1 | L2 |", "|---|---|---|---|"]
    for r in o["by_discipline"]:
        L.append(f"| {r['discipline']} | {r['n']} | {r[S[0]]:.3f} | {r[S[1]]:.3f} |")
    L += ["\n## nDCG@10 by how common the query's most common method label is (training papers)\n",
          "| Training papers with that label | n | L1 | L2 |", "|---|---|---|---|"]
    for r in o["by_method_frequency"]:
        L.append(f"| {r['most_common_method_label_train_count']} | {r['n']} | {r[S[0]]:.3f} | {r[S[1]]:.3f} |")
    for title, key in [("Successes (L2 good and better than L1)", "successes"), ("Failures (L2 finds no relevant paper)", "failures")]:
        L.append(f"\n## {title}\n")
        for q in o[key]:
            L.append(f"**{q['title']}** ({q['discipline']}; doi {q['doi']}). Method: {', '.join(q['method'])}. "
                     f"Object: {', '.join(q['object'])}. Relevant candidates: {q['n_relevant_candidates']}. "
                     f"nDCG@10 L1 {q['ndcg'][S[0]]:.2f}, L2 {q['ndcg'][S[1]]:.2f}. Top L2 neighbours:\n")
            for n in q["neighbours"]:
                flag = ("shares method" if n["shares_method"] else "no shared method") + ("; shares object" if n["shares_object"] else "")
                L.append(f"- {n['title']} ({', '.join(n['discipline'])}) – method: {', '.join(n['method'])}; "
                         f"object: {', '.join(n['object'])} [{flag}]")
            L.append("")
    (RESULTS / "examples.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
