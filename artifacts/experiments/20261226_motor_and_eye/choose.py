"""Preselect large-maze observations using the census only. None of the policies being judged selects them."""

import numpy as np
from pathlib import Path

D = Path(__file__).resolve().parent
z = dict(np.load(D / "run" / "pairs.npz"))


def choose(i):
    cand = z["different"][i].copy()
    cand[:8] = False
    now = z["goal"][i]

    def pick(t, on):
        order = (now[t] + np.arange(1, 6)) % 6
        return int(order[on[t, order]][0])

    out = []
    for t in np.flatnonzero(cand.any(1) & z["new"][i]):
        out.append((0, int(t), int(now[t]), pick(t, cand)))
        cand[t] = False
    rng = np.random.default_rng([71226, i])
    for label, try_ in [(1, ["both_shown", "one_shown"]), (2, ["both_far"])]:
        for name in try_:
            alternative = cand & z[name][i]
            j = np.flatnonzero(alternative.any(1))
            if len(j):
                t = int(rng.choice(j))
                out.append((label, t, int(now[t]), pick(t, alternative)))
                cand[t] = False
                break
    return out


if __name__ == "__main__":
    cases = np.array([[i, *row] for i in range(120) for row in choose(i)])
    for k in [0, 1, 2]:
        a = cases[cases[:, 1] == k]
        print(k, len(a), len(np.unique(a[:, 0])), a[:1])
    np.save(D / "run" / "sites.npy", cases)
