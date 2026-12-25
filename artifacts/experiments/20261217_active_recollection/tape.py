"""Did the original S1 eye look at this specific earlier evidence? No trajectory altered."""

from .core import torch, np, Q, D, S, C, W, load, save, write, log, se
from .acquire import capture


def run():
    cfg = torch.load(W / "ckpt_10.pt", map_location="cpu", mmap=True, weights_only=False)["cfg"]
    split = D.load_split(cfg)
    eps, off, gaze, st, _ = capture.source("dev", split)
    z = load("returned")
    e, t, later, cell, dst, kind, change, hit, miss, probe, dark = z["rows"].T
    assert len(np.unique(e)) == len(e)
    w = C.WIN.numpy()
    fix = gaze[off[e] + t].astype(int)
    ix = (fix[:, 0] - 1) * 7 + fix[:, 1] - 1
    np.testing.assert_array_equal(fix, C.CENTRES.numpy()[ix])
    covered = (w[None] == cell[:, None, None]).any(-1)
    seen = covered[np.arange(len(e)), ix]
    chance = covered.mean(1)
    rates = (covered @ np.bincount(ix, minlength=len(w)) - seen) / (len(e) - 1)
    L = dict(np.load(S.LABELS / "s0_dev_labels.npz"))
    frames = Q.G.episode_grids(L)
    visits = []
    ever = []
    rand = []
    for ep, j, c, v, k in zip(e, t, cell, later, kind):
        h = frames[ep]
        slot = h["pos"][j] + Q.OFF[c] - h["pos"][: j + 1]
        slotid = slot @ [9, 1] + 31
        belongs = (np.abs(slot) <= [3, 4]).all(1) & (slotid != 31)
        assert belongs[-1]
        r = np.where(belongs)[0]
        ok = (h["view"].reshape(-1, 63)[r, slotid[r]] == k) & (h["grid"].reshape(-1, 63)[r, slotid[r]] == 0)
        assert ok[-1]
        # Last uninterrupted run of visible observations of that content.
        a = np.zeros(j + 1, dtype=bool)
        a[r] = ok
        use = np.arange(np.max(np.where(~a)[0], initial=-1) + 1, j + 1)
        f = gaze[off[ep] + use].astype(int)
        choice = (f[:, 0] - 1) * 7 + f[:, 1] - 1
        yes = (w[None] == slotid[use, None, None]).any(2)
        visits.append(len(use))
        ever.append(yes[np.arange(len(use)), choice].any())
        rand.append(1 - np.prod(1 - yes.mean(1)))
    baseline = z["miss_hit"]
    improved = z["hit_hit"] > baseline
    out = {}
    for k, m in [("all", e >= 0), ("changed", change == 1), ("stable", change == 0), ("benefited", improved)]:
        row = dict(
            actual=se(e, seen, m, chance),
            marginal=se(e, seen, m, rates),
            period=se(e, ever, m, rand),
            length=se(e, visits, m),
            forced=se(e, z["hit_hit"], m, baseline),
            blur=se(e, z["blur_hit"], m, baseline),
        )
        out[k] = row
        log(k, row["actual"], row["period"])
    save(
        "timing",
        e=e,
        hit=seen,
        chance=chance,
        rates=rates,
        period=ever,
        rand=rand,
        change=change,
        improved=improved,
    )
    write("timing", out)


if __name__ == "__main__":
    run()
