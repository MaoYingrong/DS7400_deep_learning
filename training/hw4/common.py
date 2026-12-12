"""Shared paths and constants for the HW4 scripts.

Large intermediate files (dataset with abstracts, SPECTER2 vectors, per-run outputs) live in a work directory
outside git: $HW4_WORKDIR if set, otherwise <repo>/hw4_work (git-ignored). On the UVA cluster the author's copy is
/standard/ylab/yingrong/final_proj. Small results are written into the repo (results/hw4, backend/model/hw4).
"""
import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
WORKDIR = Path(os.environ.get("HW4_WORKDIR", REPO / "hw4_work"))
DATA = WORKDIR / "data"          # papers.parquet, labels.npz, concepts.json, specter2*.npy
RUNS = WORKDIR / "runs"          # one folder per trained model x seed
RESULTS = REPO / "results" / "hw4"
APP_MODEL = REPO / "backend" / "model" / "hw4"

CATS = ["problem", "object", "method"]
