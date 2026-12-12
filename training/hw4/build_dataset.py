"""Build the labelled APS dataset for the HW4 experiments.

Selection (2016-2022 APS papers, from pipeline/cache/papers.pkl, which keeps the PhySH facet of each concept):
  1. has a non-empty abstract (from APS/papers.parquet),
  2. has at least one concept in each of: Research Areas (problem), Physical Systems (object),
     any "* Techniques" facet (method; the technique facets are merged),
  3. is not an erratum / comment / reply / retraction,
  4. iteratively: keep concepts that occur in >= MIN_COUNT remaining papers, and papers that still have all three
     categories, until nothing changes.

Split: papers in the HW2 2,000-paper sample are held out as "app"; the rest is shuffled (seed 0) into
3,000 val, 3,000 test and the remainder as train. The 2,000-paper HW2 sample papers that are not in the
dataset are written separately (to be encoded for the app later).

Outputs (in --out):
  papers.parquet  doi, title, abstract, text, journal, year, disciplines, split, row
  labels.npz      Y_problem, Y_object, Y_method  (dense uint8, rows aligned with papers.parquet)
  concepts.json   per category: list of {id, label, count}
  hw2_extra.parquet  HW2 sample papers outside the dataset (doi, title, abstract, text)
  summary.json    counts at each step
"""
import argparse, ast, collections, html, json, re
from pathlib import Path

import numpy as np
import pandas as pd

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATA, REPO  # noqa: E402

CATS = ["problem", "object", "method"]
BAD_TYPES = {"erratum", "comment", "reply", "retraction"}
TAG = re.compile(r"<[^>]+>")
WS = re.compile(r"\s+")


def facet_cat(f):
    if f == "Research Areas":
        return "problem"
    if f == "Physical Systems":
        return "object"
    if f and "Technique" in f:
        return "method"
    return None


def clean(s):
    if not isinstance(s, str):
        return ""
    return WS.sub(" ", html.unescape(TAG.sub(" ", s))).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--papers-pkl", default=str(REPO / "pipeline" / "cache" / "papers.pkl"),
                    help="parsed 2016-2022 APS metadata written by pipeline/build_data.py")
    ap.add_argument("--aps-parquet", required=True, help="APS papers.parquet with the abstract column")
    ap.add_argument("--hw2-graph", default=str(REPO / "frontend" / "public" / "data" / "graph.json"))
    ap.add_argument("--out", default=str(DATA))
    ap.add_argument("--min-count", type=int, default=50)
    ap.add_argument("--n-val", type=int, default=3000)
    ap.add_argument("--n-test", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    summary = {}

    raw = pd.read_pickle(args.papers_pkl)
    summary["all_2016_2022"] = len(raw)
    abstracts = pd.read_parquet(args.aps_parquet, columns=["doi", "abstract"]).set_index("doi")["abstract"]

    recs = {}
    for r in raw:
        cs = r["concepts"]
        cs = ast.literal_eval(cs) if isinstance(cs, str) else (cs or [])
        labs = {(c["id"], facet_cat(c.get("facet"))) for c in cs if facet_cat(c.get("facet"))}
        names = {(c["id"], facet_cat(c.get("facet"))): c["label"] for c in cs if facet_cat(c.get("facet"))}
        disc = r["disciplines"]
        disc = ast.literal_eval(disc) if isinstance(disc, str) else (disc or [])
        doi = r["doi"].lower()
        recs[doi] = dict(doi=doi, title=clean(r["title"]), journal=r["journal"], year=int(r["date"][:4]),
                         type=r["type"], disciplines=list(disc), labs=labs, names=names)

    def has_all(labs):
        return {k[1] for k in labs} >= set(CATS)

    cur = [d for d in recs.values() if has_all(d["labs"])]
    summary["three_categories"] = len(cur)
    cur = [d for d in cur if d["type"] not in BAD_TYPES]
    summary["drop_errata_comments"] = len(cur)
    for d in cur:
        d["abstract"] = clean(abstracts.get(d["doi"]))
    cur = [d for d in cur if len(d["abstract"]) >= 50]
    summary["has_abstract"] = len(cur)

    labs = {d["doi"]: d["labs"] for d in cur}
    it = 0
    while True:
        it += 1
        cnt = collections.Counter(k for l in labs.values() for k in l)
        keep = {k for k, v in cnt.items() if v >= args.min_count}
        new = {doi: l & keep for doi, l in labs.items() if has_all(l & keep)}
        if len(new) == len(labs) and all(new[k] == labs[k] for k in new):
            break
        labs = new
    summary["after_concept_filter"] = len(labs)
    summary["filter_iterations"] = it

    names = {}
    for d in cur:
        names.update(d["names"])
    cnt = collections.Counter(k for l in labs.values() for k in l)
    concepts = {c: sorted([k for k in cnt if k[1] == c], key=lambda k: (-cnt[k], names[k])) for c in CATS}
    summary["n_concepts"] = {c: len(v) for c, v in concepts.items()}

    # split
    hw2 = json.load(open(args.hw2_graph))
    hw2_dois = {n["doi"].lower() for n in hw2["nodes"]}
    dois = sorted(labs)
    app = [d for d in dois if d in hw2_dois]
    rest = [d for d in dois if d not in hw2_dois]
    rng = np.random.default_rng(args.seed)
    rest = list(np.array(rest)[rng.permutation(len(rest))])
    split = {d: "app" for d in app}
    split.update({d: "val" for d in rest[: args.n_val]})
    split.update({d: "test" for d in rest[args.n_val: args.n_val + args.n_test]})
    split.update({d: "train" for d in rest[args.n_val + args.n_test:]})

    rows = []
    for d in dois:
        r = recs[d]
        rows.append(dict(doi=d, title=r["title"], abstract=r["abstract"],
                         journal=r["journal"], year=r["year"], disciplines=r["disciplines"], split=split[d]))
    df = pd.DataFrame(rows)
    df["text"] = df["title"] + ". " + df["abstract"]
    df["row"] = np.arange(len(df))
    df.to_parquet(out / "papers.parquet", index=False)

    Y = {}
    for c in CATS:
        idx = {k: i for i, k in enumerate(concepts[c])}
        m = np.zeros((len(df), len(idx)), dtype=np.uint8)
        for i, d in enumerate(dois):
            for k in labs[d]:
                if k[1] == c:
                    m[i, idx[k]] = 1
        Y[f"Y_{c}"] = m
    np.savez_compressed(out / "labels.npz", **Y)
    json.dump({c: [dict(id=k[0], label=names[k], count=cnt[k]) for k in concepts[c]] for c in CATS},
              open(out / "concepts.json", "w"), indent=1)

    extra = []
    for d in sorted(hw2_dois - set(dois)):
        r = recs.get(d)
        if r is None:
            continue
        ab = clean(abstracts.get(d))
        extra.append(dict(doi=d, title=r["title"], abstract=ab, text=r["title"] + ". " + ab))
    pd.DataFrame(extra).to_parquet(out / "hw2_extra.parquet", index=False)

    summary["split"] = df["split"].value_counts().to_dict()
    summary["hw2_extra"] = len(extra)
    summary["hw2_extra_without_abstract"] = int(sum(len(e["abstract"]) < 50 for e in extra))
    summary["labels_per_paper_mean"] = {c: float(Y[f"Y_{c}"].sum(1).mean()) for c in CATS}
    json.dump(summary, open(out / "summary.json", "w"), indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
