"""Exact inclusion probabilities of motor evidence, independently of how the learned weights treat it.
Uses the same four-pixel threshold as the earlier hidden-cue study, only as a label.
"""

from records import D, B, np, save, load, metadata, estimate
from pathlib import Path
import sys
from functools import lru_cache

CACHE = Path.home() / ".cache/saccade_runs/20261223_maze_judge/raw"
tests = dict(
    usual=(5120, 0),
    exam=(8192, 0),
    small=(1280, 0),
    linear=(1280, 1),
    q640=(640, 2),
    q1280=(1280, 2),
    q2560=(2560, 2),
    q5120=(5120, 2),
)


@lru_cache(48)
def edges(count, size, p):
    j = np.arange(size + 1)
    f = j.astype("f") / size
    if p == 2:
        f = f * f
    return j + ((count - size) * f).astype(int)


def inclusion(n, ids, e, p):
    if not len(ids):
        return 0.0
    if not p:
        return 1.0 - (1.0 - len(ids) / n) ** e
    if n <= e:
        return 1.0
    bounds = edges(n, e, p)
    j = np.searchsorted(bounds, n - 1 - ids, "right") - 1
    a, count = np.unique(j, return_counts=True)
    return 1.0 - np.prod(1.0 - count / (bounds[a + 1] - bounds[a]))


def compute():
    import torch

    raw = load("maze", 2, "how-motor")["rows"]
    panels = metadata("maze", raw)
    z = dict(np.load(B / "maze_metadata.npz"))
    out = []
    size = 81
    for i in np.unique(raw[:, 0].astype(int)):
        g, j = int(z["g"][i]), int(z["j"][i])
        manifest = __import__("json").loads((D.parents[1] / "maze_v2/manifest.json").read_text())
        item = torch.load(
            D.parents[1] / "maze_v2" / manifest["shards"][g]["file"], mmap=True, map_location="cpu", weights_only=False
        )["episodes"][j]
        assert item["split"] == "probe"
        real = item["geometry"][:1000, 12 : 12 + 4 * size].view(-1, size, 4)[:, :, 3].numpy() < 95.0
        with np.load(CACHE / f"raw-{g:05d}.npz") as record:
            frame = record[f"{j}_shown"][:1000]
        tiled = frame.reshape(-1, 9, 7, 9, 7).transpose(0, 1, 3, 2, 4).reshape(-1, 81, 49)
        labels = np.stack([(tiled == k + 1).sum(-1) for k in range(6)], -1)
        visible = np.where(labels.max(-1) >= 4, labels.argmax(-1) + 1, 0) * real
        ids = [np.flatnonzero(visible.ravel() == o + 1) for o in range(6)]
        pay = z["reward"][i]
        goal = z["goal"][i]
        y = np.where((raw[:, 0] == i) & ((panels["strict_paid"]) | (panels["strict_unpaid"])))[0]
        for ri in y:
            t = int(raw[ri, 1])
            obj = int(goal[t])
            n = t * size
            hits = ids[obj][: np.searchsorted(ids[obj], n)]
            paid = np.flatnonzero((pay[:t] > 0) & (goal[:t] == obj))
            assert (len(paid) > 0) == panels["strict_paid"][ri]
            hist = np.array([], int)
            if len(paid):
                o = int(paid[-1])
                hist = np.flatnonzero(real[o : min(o + 2, t)].ravel()) + o * size
            out.append(
                [
                    i,
                    t,
                    ri,
                    len(hits),
                    len(hist),
                    *[inclusion(n, group, m, p) for group in [hits, hist] for m, p in tests.values()],
                ]
            )
    np.savez_compressed(D / "run" / "supports.npz", rows=out, tests=list(tests))


def report():
    x = np.load(D / "run" / "supports.npz")["rows"]
    n = len(tests)
    out = {}
    for k, sel in dict(
        all=(x[:, 3] > 0),
        never_paid=(x[:, 3] > 0) & (x[:, 4] == 0),
        paid=(x[:, 4] > 0) & (x[:, 3] > 0),
        slot=(x[:, 4] > 0),
        sparse=(x[:, 3] > 0) & (x[:, 3] <= 10),
        missing=x[:, 3] == 0,
    ).items():
        if not sel.any():
            continue
        col = 5 + (n if k == "slot" else 0)
        p = x[sel, col : col + n]
        values = dict(zip(tests, estimate(p.T, x[sel, 0])))
        out[k] = dict(n=sel.sum(), worlds=len(np.unique(x[sel, 0])), coverage=values)
        print(k, sel.sum(), {a: round(q[0], 4) for a, q in values.items()})
    save("coverage", out)


if __name__ == "__main__":
    if len(sys.argv) == 1:
        compute()
    report()
