# Results (test set, 3,000 papers)

Trained systems: mean ± sd over 3 seeds. Untrained systems are deterministic (single value).

## Label prediction (baseline: L0, the HW2-style MLP)

| Model | Category | mAP (macro) | sample-AP | micro-F1 |
|---|---|---|---|---|
| L0 TF-IDF MLP (HW2 baseline) | problem | 0.288 ± 0.003 | 0.489 ± 0.001 | 0.368 ± 0.000 |
| L0 TF-IDF MLP (HW2 baseline) | object | 0.338 ± 0.003 | 0.571 ± 0.002 | 0.425 ± 0.005 |
| L0 TF-IDF MLP (HW2 baseline) | method | 0.269 ± 0.002 | 0.522 ± 0.003 | 0.399 ± 0.004 |
| L1 SPECTER2 MLP | problem | 0.279 ± 0.000 | 0.455 ± 0.002 | 0.349 ± 0.001 |
| L1 SPECTER2 MLP | object | 0.341 ± 0.003 | 0.549 ± 0.001 | 0.409 ± 0.003 |
| L1 SPECTER2 MLP | method | 0.243 ± 0.004 | 0.473 ± 0.002 | 0.352 ± 0.002 |
| L2 split SPECTER2 | problem | 0.259 ± 0.001 | 0.446 ± 0.001 | 0.340 ± 0.002 |
| L2 split SPECTER2 | object | 0.316 ± 0.006 | 0.533 ± 0.001 | 0.392 ± 0.003 |
| L2 split SPECTER2 | method | 0.228 ± 0.002 | 0.471 ± 0.003 | 0.350 ± 0.004 |

## Retrieval (baseline: untrained SPECTER2 vectors)

Each test paper queries the 20,930 training papers by cosine similarity. problem / object / method: nDCG@10, relevant = shares at least one concept of that category. Cross-discipline method: candidates restricted to papers sharing no discipline with the query (2778 queries with at least one relevant candidate).

| System | problem | object | method | cross-discipline method nDCG@10 | cross-discipline method Recall@10 |
|---|---|---|---|---|---|
| SPECTER2, untrained (baseline) | 0.399 | 0.377 | 0.299 | 0.115 | 0.056 |
| L0 TF-IDF MLP: shared vector | 0.486 ± 0.002 | 0.463 ± 0.001 | 0.428 ± 0.001 | 0.237 ± 0.002 | 0.124 ± 0.002 |
| L1 SPECTER2 MLP: shared vector | 0.434 ± 0.001 | 0.410 ± 0.003 | 0.341 ± 0.002 | 0.150 ± 0.003 | 0.078 ± 0.002 |
| L2 split SPECTER2: category sub-vector | 0.438 ± 0.003 | 0.425 ± 0.003 | 0.361 ± 0.001 | 0.172 ± 0.004 | 0.088 ± 0.003 |

## Appendix A. Ablation: a per-category vector without splitting the hidden layer

The control ranks by the model's predicted probabilities for that category's labels, so it gives each category its own vector without splitting the hidden layer. Note that this vector is the label prediction itself, and relevance is defined by shared labels, which favours it by construction.

| System | problem | object | method | cross-discipline method nDCG@10 | cross-discipline method Recall@10 |
|---|---|---|---|---|---|
| L1: shared vector | 0.434 ± 0.001 | 0.410 ± 0.003 | 0.341 ± 0.002 | 0.150 ± 0.003 | 0.078 ± 0.002 |
| L1: predicted probabilities of the category (control) | 0.483 ± 0.002 | 0.474 ± 0.001 | 0.410 ± 0.002 | 0.253 ± 0.002 | 0.137 ± 0.002 |
| L2: category sub-vector | 0.438 ± 0.003 | 0.425 ± 0.003 | 0.361 ± 0.001 | 0.172 ± 0.004 | 0.088 ± 0.003 |
| L0: shared vector | 0.486 ± 0.002 | 0.463 ± 0.001 | 0.428 ± 0.001 | 0.237 ± 0.002 | 0.124 ± 0.002 |
| L0: predicted probabilities of the category (control) | 0.533 ± 0.002 | 0.550 ± 0.002 | 0.496 ± 0.003 | 0.384 ± 0.005 | 0.208 ± 0.001 |

## Appendix B. Other references

| System | problem | object | method | cross-discipline method nDCG@10 | cross-discipline method Recall@10 |
|---|---|---|---|---|---|
| TF-IDF, untrained | 0.435 | 0.354 | 0.337 | 0.133 | 0.063 |
| L2: full concatenated vector (255-d) | 0.433 ± 0.002 | 0.399 ± 0.001 | 0.344 ± 0.001 | 0.156 ± 0.003 | 0.081 ± 0.002 |
