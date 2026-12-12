"""Export the files the app needs into backend/model/hw4/ (small enough for git, ~35 MB).

The app shows, for each of the 2,000 viewer papers, the predicted problem / object / method labels and the nearest
papers per aspect. The backend runs the trained MLPs itself on the cached SPECTER2 vectors of the viewer papers, and
searches neighbours among the 27,313 dataset papers plus the 1,617 viewer papers that are not in the dataset.

  level1.pt, level2.pt   state_dict + architecture config of the chosen seed (torch.load(weights_only=True) works)
  input_norm.npz         mean / std of the SPECTER2 vectors over training papers (inputs are standardised)
  viewer_specter2.npy    float16 (2000, 768), SPECTER2 vectors in graph.json node order
  corpus_vectors.npz     float16 hidden vectors for the neighbour pool: level1 (shared, 255) and level2
                         ([problem 85 | object 85 | method 85]), rows aligned with corpus.json.gz
  corpus.json.gz         per paper: doi, title, year, journal, first discipline, label indices per aspect, split,
                         viewer node id (or null), whether it has an abstract
  concepts.json          label vocabulary per aspect (id, label, count in the dataset)
  model_card.json        parameter counts, training curves of the exported runs, test metrics from results/hw4
"""
import argparse, ast, gzip, json, sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import APP_MODEL, CATS, DATA, REPO, RESULTS, RUNS  # noqa: E402
from build_dataset import clean, facet_cat  # noqa: E402
from train import Shared, Split  # noqa: E402


def hidden_of(model, X):
    with torch.no_grad():
        return torch.cat([model(torch.from_numpy(X[s: s + 4096]))[1] for s in range(0, len(X), 4096)]).numpy()


def summarise_metrics():
    """Mean over seeds of every number in results/hw4/metrics.json, for the app's model panel."""
    raw = json.load(open(RESULTS / "metrics.json"))
    out = {}
    for name, runs in raw.items():
        d = {}
        for k in [f"E2_{c}" for c in CATS]:
            d[k] = float(np.mean([r[k] for r in runs]))
        d["E3_method_nDCG10"] = float(np.mean([r["E3_method"]["nDCG10"] for r in runs]))
        d["E3_method_Recall10"] = float(np.mean([r["E3_method"]["Recall10"] for r in runs]))
        if "E1" in runs[0]:
            d["E1"] = {c: {m: float(np.mean([r["E1"][c][m] for r in runs])) for m in ["mAP", "sample_AP", "micro_F1"]}
                       for c in CATS}
        d["n_seeds"] = len(runs)
        out[name] = d
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0, help="which trained seed to ship")
    ap.add_argument("--papers-pkl", default=str(REPO / "pipeline" / "cache" / "papers.pkl"))
    ap.add_argument("--graph", default=str(REPO / "frontend" / "public" / "data" / "graph.json"))
    args = ap.parse_args()
    APP_MODEL.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(DATA / "papers.parquet")
    lab = dict(np.load(DATA / "labels.npz"))  # load once: indexing an NpzFile decompresses every time
    concepts = json.load(open(DATA / "concepts.json"))
    S = np.load(DATA / "specter2.npy").astype(np.float32)
    extra = pd.read_parquet(DATA / "hw2_extra.parquet")
    S_extra = np.load(DATA / "specter2_hw2_extra.npy").astype(np.float32)
    tr = (df["split"] == "train").to_numpy()
    mu, sd = S[tr].mean(0), S[tr].std(0) + 1e-6   # identical to train.load_inputs
    np.savez(APP_MODEL / "input_norm.npz", mean=mu.astype(np.float32), std=sd.astype(np.float32))
    json.dump(concepts, open(APP_MODEL / "concepts.json", "w"))

    # --- neighbour pool: dataset papers, then the viewer papers outside the dataset
    graph = json.load(open(args.graph))
    viewer_dois = [n["doi"].lower() for n in graph["nodes"]]
    viewer_id = {d: int(n["id"]) for d, n in zip(viewer_dois, graph["nodes"])}
    raw = {r["doi"].lower(): r for r in pd.read_pickle(args.papers_pkl)}
    vocab = {c: {(x["id"], c): i for i, x in enumerate(concepts[c])} for c in CATS}

    def raw_labels(doi):
        cs = raw[doi]["concepts"]
        cs = ast.literal_eval(cs) if isinstance(cs, str) else (cs or [])
        keys = {(x["id"], facet_cat(x.get("facet"))) for x in cs}
        return {c: sorted(vocab[c][k] for k in keys if k in vocab[c]) for c in CATS}

    corpus = []
    for i, r in df.iterrows():
        corpus.append(dict(doi=r["doi"], title=r["title"], year=int(r["year"]), journal=r["journal"],
                           discipline=(list(r["disciplines"]) or [None])[0], split=r["split"],
                           labels={c: np.flatnonzero(lab[f"Y_{c}"][i]).tolist() for c in CATS},
                           viewer_id=viewer_id.get(r["doi"]), has_abstract=True))
    for _, r in extra.iterrows():
        rr = raw[r["doi"]]
        disc = rr["disciplines"]
        disc = ast.literal_eval(disc) if isinstance(disc, str) else (disc or [])
        corpus.append(dict(doi=r["doi"], title=r["title"], year=int(rr["date"][:4]), journal=rr["journal"],
                           discipline=(list(disc) or [None])[0], split="viewer_only", labels=raw_labels(r["doi"]),
                           viewer_id=viewer_id[r["doi"]], has_abstract=len(r["abstract"]) >= 50))
    X_pool = (np.concatenate([S, S_extra]) - mu) / sd
    row_of = {p["doi"]: k for k, p in enumerate(corpus)}
    missing = [d for d in viewer_dois if d not in row_of]
    assert not missing, f"{len(missing)} viewer papers have no SPECTER2 vector"
    np.save(APP_MODEL / "viewer_specter2.npy",
            np.concatenate([S, S_extra])[[row_of[d] for d in viewer_dois]].astype(np.float16))
    with gzip.open(APP_MODEL / "corpus.json.gz", "wt") as f:
        json.dump(dict(papers=corpus), f)

    # --- models
    n_out = [len(concepts[c]) for c in CATS]
    card = dict(seed=args.seed, n_out=dict(zip(CATS, n_out)), corpus_size=len(corpus), models={})
    vecs = {}
    for level, cls, kind in [("level1", Shared, "shared"), ("level2", Split, "split")]:
        run = RUNS / f"{level}_s{args.seed}"
        info = json.load(open(run / "history.json"))
        a = info["args"]
        model = cls(768, n_out, hidden=a["hidden"], dropout=a["dropout"])
        model.load_state_dict(torch.load(run / "model.pt", weights_only=True))
        model.eval()
        torch.save(dict(state_dict=model.state_dict(),
                        config=dict(kind=kind, d_in=768, n_out=n_out, hidden=a["hidden"], dropout=a["dropout"])),
                   APP_MODEL / f"{level}.pt")
        H = hidden_of(model, X_pool.astype(np.float32))
        ref = np.load(run / "hidden.npy").astype(np.float32)
        assert np.abs(H[: len(df)] - ref).max() < 0.05, "exported model does not reproduce the training run"
        vecs[level] = H.astype(np.float16)
        card["models"][level] = dict(kind=kind, n_params=info["n_params"], best_epoch=info["best_epoch"],
                                     history=info["history"])
    l0 = json.load(open(RUNS / f"level0_s{args.seed}" / "history.json"))
    card["models"]["level0"] = dict(kind="shared (TF-IDF input; not shipped)", n_params=l0["n_params"],
                                    best_epoch=l0["best_epoch"], history=l0["history"])
    np.savez(APP_MODEL / "corpus_vectors.npz", **vecs)
    card["test_metrics"] = summarise_metrics()
    json.dump(card, open(APP_MODEL / "model_card.json", "w"), indent=1)

    for p in sorted(APP_MODEL.iterdir()):
        print(f"{p.name:24s} {p.stat().st_size / 1e6:6.1f} MB")


if __name__ == "__main__":
    main()
