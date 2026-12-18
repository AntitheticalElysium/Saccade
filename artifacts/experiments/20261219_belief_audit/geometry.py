"""Representation geometry of all-head supply. No assumption of exact rank loss."""

import torch
from archive import SRC, save


def spectrum(mat):
    s = torch.linalg.svdvals(mat)
    p = s.square() / s.square().sum()
    cs = p.cumsum(0)
    return dict(
        shape=list(mat.shape),
        top_energy=float(p[0]),
        effective=float(torch.exp(-(p * p.log()).sum())),
        directions90=int((cs < 0.9).sum()) + 1,
        directions99=int((cs < 0.99).sum()) + 1,
        condition=float(s[0] / s[-1]),
    )


def run():
    data = {}
    for step in [600, 1200, 1800]:
        c = torch.load(SRC / "run" / f"final_{step}.pt", map_location="cpu", mmap=True, weights_only=False)
        assert c["k"] + 1 == step
        v = c["belief"]["read.v.weight"].double()
        out = c["belief"]["read.out.weight"].double()
        pair = out @ v
        assert pair.shape == (256, 2 * 1929 + 19)
        per = {}
        for k, mat in [("value", v), ("joint", pair)]:
            w = mat.square().sum(0)
            entries = w[:3858].reshape(2, 1929)[:, :1296].reshape(2, 81, 16).sum(2)
            per[k] = dict(
                before_after=entries / entries.sum(1, keepdim=True),
                pair_energy=w[:3858].reshape(2, -1).sum(1) / w.sum(),
            )
        data[step] = dict(value=spectrum(v), out=spectrum(out), both=spectrum(pair), per=per)
        print(step, data[step]["both"], per["joint"]["before_after"][:, 64:66])
    save("geometry", data)


if __name__ == "__main__":
    run()
