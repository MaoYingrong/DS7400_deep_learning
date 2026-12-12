"""The two HW4 network shapes used by the app (same definitions as training/hw4/train.py).

Shared (Level 1): x -> Linear(768, 255) -> ReLU -> dropout -> three output layers (problem / object / method labels).
Split  (Level 2): three independent x -> Linear(768, 85) -> ReLU branches; branch k only predicts aspect k's labels.
forward() returns (list of logits per aspect, hidden vector).
"""
import torch
import torch.nn as nn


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


def build_model(checkpoint):
    """checkpoint = {"state_dict", "config": {kind, d_in, n_out, hidden, dropout}} as written by export_app.py."""
    cfg = checkpoint["config"]
    cls = Split if cfg["kind"] == "split" else Shared
    model = cls(cfg["d_in"], cfg["n_out"], cfg["hidden"], cfg["dropout"])
    model.load_state_dict(checkpoint["state_dict"])
    return model.eval()
