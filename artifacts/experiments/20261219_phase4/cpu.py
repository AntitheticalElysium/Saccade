"""Check sampler wiring on CPU with recorded AP1 priors, never used to grade."""

import replay as r
import torch, numpy as np


@torch.no_grad()
def run():
    dev = torch.device("cpu")
    r.E.TR.DEV = r.E.DEV = r.DEV = r.R.DEV = r.S.DEV = r.encode.DEV = dev
    m, h, *_ = r.E.models(r.E.OUT / "final_1800.pt")
    read = r.S.load_reader(r.S.READER, r.S.CK, dev)
    print("loaded")
    w = 312
    x = r.data(w, m)
    sites = np.load(r.ROOT / "sites.npz")["sites"]
    sites = sites[(sites["w"] == w) & np.isin(sites["tag"], ["4", "return"])]

    def orig(m, x, u, t, g, fix, archive, *a, **kw):
        return x.bp[None].expand(len(t), -1, -1).clone()

    r.fork = orig
    u = r.inputs(x, m)
    print("records")
    p = r.prepare(m, x, sites, u, False)
    for j, row in enumerate(sites):
        a = r.grade(m, x, u, h, read, row, p, j)
        print(row["tag"], a.mean(0)[:2])


if __name__ == "__main__":
    run()
