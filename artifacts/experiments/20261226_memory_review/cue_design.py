"""World and decision selection fixed from observed images and labels before reviewing attention."""

from pathlib import Path
import numpy as np

D = Path(__file__).resolve().parent
Z = dict(np.load(D / "maze_metadata.npz"))
CACHE = Path.home() / ".cache/saccade_runs"
PICK = np.linspace(0, 119, 48).astype(int)[np.linspace(0, 47, 12).round().astype(int)]


def data(i):
    g, j = int(Z["g"][i]), int(Z["j"][i])
    with np.load(CACHE / f"20261223_maze_judge/raw/raw-{g:05d}.npz") as r:
        pix = r[f"{j}_shown_pixels"][:1000].astype(int)
        touch = np.r_[0, r[f"{j}_touched"][:-1]]
        seen = r[f"{j}_shown"][:1000]
        flat = seen.reshape(-1, 9, 7, 9, 7).transpose(0, 1, 3, 2, 4).reshape(-1, 81, 49)
        colours = r[f"{j}_colours"]
        loc = r[f"{j}_objects"][:, :2]
    with np.load(CACHE / f"20261224_maze_teacher/labels/label-20261223_maze_judge-{g:05d}.npz") as f:
        teach = f[f"{j}_teach"].astype(int)
        valid = f[f"{j}_taught"] > 0
        known = f[f"{j}_noticed"] > 0
    t = np.arange(1000)
    last = t[:, None] - np.maximum.accumulate(np.where(pix, t[:, None], -10000), axis=0)
    own = Z["goal"][i]
    other = np.zeros_like(own)
    different = np.zeros(1000, bool)
    for k, o in enumerate(own):
        alts = (o + np.arange(1, 6)) % 6
        alts = alts[(touch[k] >> alts) & 1 == 0]
        if not len(alts):
            raise RuntimeError(i, k)
        good = known[k, alts] & valid[k, alts] & (teach[k, alts] != teach[k, o])
        score = good.astype(int) * 4 + known[k, alts] * 2 + (last[k, alts] >= 65)
        other[k] = alts[score.argmax()]
        different[k] = np.any(good)
    strict = known[t, own] & valid[t, own] & (last[t, own] >= 65)
    choice = strict & different & (last[t, other] >= 65)
    stamp = np.arange(3, 1001 // 64)
    orig = np.sort(np.random.default_rng([3, int(i)]).choice(stamp, 8, replace=False)) * 64
    a, b = int(orig[-1]), int(max(orig[:-1], key=lambda x: choice[x + 8 : x + 64].sum()))
    windows = np.array([b, a])
    on = np.stack([(flat == j + 1).sum(-1) for j in range(6)], -1)
    labels = np.where(on.max(-1) >= 4, on.argmax(-1) + 1, 0).astype(np.int8)
    assert np.array_equal(teach[t, own][valid[t, own]], Z["teacher"][i][valid[t, own]])
    return (
        dict(
            i=np.full(1000, i),
            t=t,
            goal=own,
            other=other,
            known=known[t, own],
            altknown=known[t, other],
            goalcmd=np.where(valid[t, own], teach[t, own], 6),
            altcmd=np.where(valid[t, other], teach[t, other], 6),
            strict=strict,
            age=last[t, own],
            altage=last[t, other],
            choice=choice,
            eligible=known[t, own] & valid[t, own] & different,
            switch=Z["switch"][i],
            paid=Z["y_ever"][i],
            prev=Z["prev"][i],
        ),
        windows,
        labels,
        loc,
        colours,
    )


if __name__ == "__main__":
    allx = []
    for i in PICK:
        m, w, *_ = data(i)
        sel = (w[:, None] + np.arange(8, 64)[None]).ravel()
        n = [int(m[k][sel].sum()) for k in ("strict", "choice", "eligible", "switch")]
        allx.append(n)
        print(i, w, n)
    print(np.sum(allx, axis=0))
