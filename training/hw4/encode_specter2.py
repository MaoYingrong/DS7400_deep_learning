"""Encode title + abstract with SPECTER2 (allenai/specter2_base + the 'proximity' adapter allenai/specter2).

Follows the model card: text = title + tokenizer.sep_token + abstract, max 512 tokens, CLS vector (768-d).
Encodes data/papers.parquet and data/hw2_extra.parquet; writes data/specter2.npy and data/specter2_hw2_extra.npy
(float32, rows aligned with the parquet files).
"""
import argparse, time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from adapters import AutoAdapterModel
from transformers import AutoTokenizer

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATA  # noqa: E402


def encode(df, tok, model, device, bs):
    texts = (df["title"] + tok.sep_token + df["abstract"].fillna("")).tolist()
    order = np.argsort([-len(t) for t in texts])  # length-sorted batches: less padding
    out = np.zeros((len(texts), 768), dtype=np.float32)
    t0 = time.time()
    for s in range(0, len(texts), bs):
        idx = order[s: s + bs]
        enc = tok([texts[i] for i in idx], padding=True, truncation=True, max_length=512,
                  return_tensors="pt", return_token_type_ids=False).to(device)
        with torch.inference_mode(), torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            h = model(**enc).last_hidden_state[:, 0]
        out[idx] = h.float().cpu().numpy()
        if (s // bs) % 20 == 0:
            print(f"  {s + len(idx)}/{len(texts)}  {time.time() - t0:.0f}s", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(DATA))
    ap.add_argument("--bs", type=int, default=64)
    args = ap.parse_args()
    data = Path(args.data)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device", device, "threads", torch.get_num_threads(), flush=True)

    tok = AutoTokenizer.from_pretrained("allenai/specter2_base")
    model = AutoAdapterModel.from_pretrained("allenai/specter2_base")
    model.load_adapter("allenai/specter2", source="hf", load_as="specter2", set_active=True)
    model.to(device).eval()

    for src, dst in [("papers.parquet", "specter2.npy"), ("hw2_extra.parquet", "specter2_hw2_extra.npy")]:
        df = pd.read_parquet(data / src)
        print(f"encoding {src}: {len(df)} papers", flush=True)
        np.save(data / dst, encode(df, tok, model, device, args.bs))
    print("done", flush=True)


if __name__ == "__main__":
    main()
