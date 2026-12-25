"""The readers (PLAN.md): the same scorer, told different facts, its answer copied or carried into the present view.

    python fit.py ARM SEED               # -> OUT/errors-ARM-SEED.npz, one row per test cell
"""
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from extract import MOST, OUT, RETURN

FIT, TEST, EPOCHS, BATCH, CAP = range(10, 20), range(20, 30), 14, 256, 120000
# facts: 0 log age, 1 log distance now, 2 log (distance then / now), 3 column and 4 row offset in the cell, 5 cosine of the angle, 6 its signed side
ARMS = {"arm": (0, None), "direction": (2, None), "direction shuffled": (2, "shuffle"), "carried": (2, "after"), "carried wrongly": (2, "wrong"), "carried each": (2, "each")}


def load(which):
    parts = [np.load(OUT / f"cells-{g:05d}.npz") for g in which]
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0].files}


def warp(v, geo):
    """3 x 3 colours [n, 27] drawn closer or farther by geo's log (distance then / now), and shifted by its offset in the cell."""
    e = torch.tensor([-2 / 7, 0, 2 / 7])
    y, x = torch.meshgrid(e, e, indexing="ij")
    grid = (torch.stack([x, y], -1)[None] - geo[:, None, None, 1:]) * (7 / 2) * geo[:, :1, None, None].neg().exp()
    return F.grid_sample(v.view(-1, 3, 3, 3).permute(0, 3, 1, 2), grid, padding_mode="border", align_corners=True).permute(0, 2, 3, 1).reshape(-1, 27)


class Reader(nn.Module):
    def __init__(self, facts):
        super().__init__()
        self.cell, self.empty = nn.Embedding(81, 16), nn.Embedding(81, 1)
        self.net = nn.Sequential(nn.Linear(facts + 16, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 1))
        nn.init.zeros_(self.empty.weight)

    def forward(self, x, v, geo, ok, cell, base, how):
        s = self.net(torch.cat([x, self.cell(cell)[:, None].expand(-1, x.shape[1], -1)], 2))[..., 0].masked_fill(~ok, -torch.inf)
        p = torch.cat([self.empty(cell), s], 1).softmax(1)
        if how == "each":
            v = torch.where(ok[..., None], warp(v.flatten(0, 1), geo.flatten(0, 1)).view_as(v), 0)
        out, weight = torch.bmm(p[:, None, 1:], v)[:, 0], p[:, 1:].sum(1, keepdim=True).clamp(min=1e-6)
        if how in ("after", "wrong"):
            mean = torch.bmm(p[:, None, 1:], geo)[:, 0] / weight
            out = warp(out / weight, mean.roll(1, 0) if how == "wrong" else mean) * weight          # wrong: another cell's shift and scale
        return p[:, :1] * base + out


def main():
    arm, seed = sys.argv[1], int(sys.argv[2])
    extra, how = ARMS[arm]
    torch.set_num_threads(2), torch.manual_seed(seed)
    a, b, rng = load(FIT), load(TEST), np.random.default_rng(0)
    keep = np.sort(np.concatenate([i := np.flatnonzero(a["label"] >= 3), rng.permutation(np.flatnonzero(a["label"] < 3))[:CAP - len(i)]]))   # the same cells for every arm and seed
    a = {k: v[keep] for k, v in a.items()}

    def ready(d):
        x, n = torch.from_numpy(d["facts"]), torch.from_numpy(d["count"]).long()
        ok = torch.arange(MOST)[None] < n[:, None]
        if how == "shuffle":                                             # the same angles, given to the wrong sightings of the cell
            order = torch.rand(ok.shape, generator=torch.Generator().manual_seed(7)).masked_fill(~ok, 2).argsort(1)
            x[:, :, 5:] = x[:, :, 5:].gather(1, order[..., None].expand(-1, -1, 2)) * ok[..., None]
        geo = x[..., 2:5].clone()
        terms = torch.cat([x[..., :3], x[..., 1:3] ** 2, x[..., 1:2] * x[..., 2:3], (x[..., 3:5] ** 2).sum(-1, keepdim=True), x[..., 5:5 + extra]], -1)
        return terms, torch.from_numpy(d["values"]), geo, ok, n, torch.from_numpy(d["cell"]).long(), torch.from_numpy(d["target"]) / 255
    A, B = ready(a), ready(b)
    mean, std = A[0][A[3]].mean(0), A[0][A[3]].std(0)
    each = torch.stack([A[6][A[5] == c].mean(0) for c in range(81)])     # the empty answer: the cell's mean picture

    def ask(net, d, i, kind=how):
        n = int(d[4][i].max())
        return net((d[0][i, :n] - mean) / std, d[1][i, :n].float() / 255, d[2][i, :n], d[3][i, :n], d[5][i], each[d[5][i]], None if kind == "shuffle" else kind)
    net = Reader(len(mean))
    opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-2)
    for epoch in range(EPOCHS):
        for i in torch.randperm(len(A[0])).split(BATCH):
            loss = (ask(net, A, i) - A[6][i]).square().mean()
            opt.zero_grad(set_to_none=True), loss.backward(), opt.step()
    with torch.no_grad():
        out = torch.cat([ask(net, B, i) for i in torch.arange(len(B[0])).split(512)])
    err, base = (out - B[6]).square().mean(1), (each[B[5]] - B[6]).square().mean(1)
    m = torch.from_numpy(b["label"] == RETURN)
    print(f"{arm:20s} seed {seed}: fitted on {len(A[0])} cells; long returns, error {float(err[m].mean() / base[m].mean()):.4f} of the mean picture's; all cells {float(err.mean() / base.mean()):.4f}", flush=True)
    np.savez_compressed(OUT / f"errors-{arm.replace(' ', '_')}-{seed}.npz", error=err.numpy(), base=base.numpy())


if __name__ == "__main__":
    main()
