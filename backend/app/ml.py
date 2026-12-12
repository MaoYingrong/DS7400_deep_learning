"""Neural-network service for HW4: problem / object / method predictions and faceted nearest neighbours.

Loads the files exported by training/hw4/export_app.py (backend/model/hw4/):
  - two trained networks on frozen SPECTER2 inputs: level2 (hidden layer split into problem / object / method
    sub-vectors of 85 units) and level1 (one shared 255-unit hidden layer), the comparison model;
  - the SPECTER2 vectors of the 2,000 viewer papers, on which both networks are run at startup;
  - the neighbour pool: hidden vectors and metadata of 28,930 papers (the 27,313 dataset papers + the 1,617 viewer
    papers outside the dataset).
None of the 2,000 viewer papers was used for training (they were held out or are outside the dataset).
"""
import gzip
import json
from pathlib import Path

import numpy as np
import torch

from .hw4_model import build_model

ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = ROOT / "backend" / "model" / "hw4"
ASPECTS = ["problem", "object", "method"]
FACET_TO_ASPECT = {"Research Areas": "problem", "Physical Systems": "object"}  # + every "... Techniques" -> method
MODELS = {"level2": "L2 · decomposed (one sub-vector per aspect)", "level1": "L1 · shared hidden layer"}


def aspect_of_facet(facet):
    if facet in FACET_TO_ASPECT:
        return FACET_TO_ASPECT[facet]
    return "method" if facet and "Technique" in facet else None


def l2_normalise(X):
    X = X.astype(np.float32)
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-8)


class MLService:
    def __init__(self, graph_nodes):
        self.nodes = graph_nodes
        self.concepts = json.loads((MODEL_DIR / "concepts.json").read_text())
        self.card = json.loads((MODEL_DIR / "model_card.json").read_text())
        with gzip.open(MODEL_DIR / "corpus.json.gz", "rt") as f:
            self.corpus = json.load(f)["papers"]
        self.row_of = {p["doi"]: i for i, p in enumerate(self.corpus)}
        self.viewer_row = {n["doi"].lower(): i for i, n in enumerate(graph_nodes)}
        self.label_index = {a: {c["label"]: j for j, c in enumerate(self.concepts[a])} for a in ASPECTS}
        self.disciplines = np.array([p["discipline"] or "" for p in self.corpus])

        # run both networks on the viewer papers (standardised SPECTER2 inputs, as in training)
        norm = np.load(MODEL_DIR / "input_norm.npz")
        X = (np.load(MODEL_DIR / "viewer_specter2.npy").astype(np.float32) - norm["mean"]) / norm["std"]
        vectors = np.load(MODEL_DIR / "corpus_vectors.npz")
        self.probs, self.pool = {}, {}
        for name in MODELS:
            model = build_model(torch.load(MODEL_DIR / f"{name}.pt", weights_only=True))
            with torch.no_grad():
                outs, _ = model(torch.from_numpy(X))
            self.probs[name] = [torch.sigmoid(o).numpy() for o in outs]
            H = vectors[name]
            if name == "level2":  # one normalised sub-vector per aspect
                k = H.shape[1] // 3
                self.pool[name] = {a: l2_normalise(H[:, i * k:(i + 1) * k]) for i, a in enumerate(ASPECTS)}
            else:                 # one shared vector, used for every aspect
                shared = l2_normalise(H)
                self.pool[name] = {a: shared for a in ASPECTS}

    # ---- helpers -----------------------------------------------------------------------------------------------
    def _recorded(self, node):
        """The paper's recorded PhySH concepts, grouped by aspect; in_vocab = the model can predict this label."""
        out = {a: [] for a in ASPECTS}
        for c in node.get("concepts", []):
            a = aspect_of_facet(c.get("facet"))
            if a:
                out[a].append({"label": c["label"], "in_vocab": c["label"] in self.label_index[a]})
        return out

    def _split_note(self, doi):
        p = self.corpus[self.row_of[doi]]
        if p["split"] == "app":
            return "held out from training (in the HW4 dataset)"
        return "not in the HW4 dataset (does not meet the label criteria); never seen in training"

    # ---- queries -----------------------------------------------------------------------------------------------
    def info(self):
        c = self.card
        return {"models": MODELS, "aspects": ASPECTS, "n_labels": c["n_out"], "corpus_size": c["corpus_size"],
                "levels": {k: {kk: v[kk] for kk in ("kind", "n_params", "best_epoch", "history")}
                           for k, v in c["models"].items()},
                "test_metrics": c["test_metrics"]}

    def predict(self, doi, model="level2", k=5):
        i = self.viewer_row.get(doi.lower())
        if i is None:
            return None
        node = self.nodes[i]
        key = node["doi"].lower()
        recorded = self._recorded(node)
        out = {"doi": node["doi"], "model": model, "model_name": MODELS[model], "split": self._split_note(key),
               "has_abstract": self.corpus[self.row_of[key]]["has_abstract"], "aspects": {}}
        for j, a in enumerate(ASPECTS):
            p = self.probs[model][j][i]
            top = np.argsort(-p)[:k]
            rec = {r["label"] for r in recorded[a]}
            out["aspects"][a] = {
                "top": [{"label": self.concepts[a][t]["label"], "prob": float(p[t]),
                         "recorded": self.concepts[a][t]["label"] in rec} for t in top],
                "recorded": recorded[a],
            }
        return out

    def neighbours(self, doi, aspect="method", model="level2", k=10, other_disciplines=False):
        q = self.row_of.get(doi.lower())
        if q is None:
            return None
        V = self.pool[model][aspect]
        s = V @ V[q]
        s[q] = -np.inf
        if other_disciplines:
            s[self.disciplines == self.disciplines[q]] = -np.inf
        top = np.argpartition(-s, k)[:k]
        top = top[np.argsort(-s[top])]
        names = [c["label"] for c in self.concepts[aspect]]
        q_labels = set(self.corpus[q]["labels"][aspect])
        res = []
        for t in top:
            if not np.isfinite(s[t]):
                continue
            p = self.corpus[t]
            labels = p["labels"][aspect]
            res.append({"doi": p["doi"], "title": p["title"], "year": p["year"], "journal": p["journal"],
                        "discipline": p["discipline"], "score": float(s[t]), "viewer_id": p["viewer_id"],
                        "shared": [names[j] for j in labels if j in q_labels],
                        "labels": [names[j] for j in labels]})
        return {"doi": doi, "aspect": aspect, "model": model, "other_disciplines": other_disciplines,
                "query_discipline": self.corpus[q]["discipline"], "query_labels": [names[j] for j in sorted(q_labels)],
                "results": res}
