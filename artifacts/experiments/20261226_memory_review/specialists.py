"""Can one stable motor question pick an earlier rewarded encounter in different mazes?
Descriptive only, following the activation results. Selection ignores the held-out maze.
"""

from paired import np, D, R, dump, estimate
from collections import Counter


def label(k):
    r, j = divmod(int(k), 64)
    a, j = divmod(j, 32)
    token, h = divmod(j, 4)
    return (r + 1, "post" if a else "pre", token + 1, h + 1)


def run():
    elements = []
    for p in sorted(R.glob("paid_maze_*.npz")):
        z = np.load(p)
        mask = z["valid"]
        names = z["masknames"].tolist()
        elements.append([np.full(mask.sum(), int(z["idx"])), z["mass"][mask], z["offered"][mask]])
    ids, m, counts = map(np.concatenate, zip(*elements))
    m = m.reshape(len(m), -1, len(names)).astype(float)
    doses = m[:, :, 0] - 0.5 * (m[:, :, 1] + m[:, :, 2])
    probs = m[:, :, :6]
    best = np.empty(len(ids), int)
    who = {}
    for i in np.unique(ids):
        fit = ids != i
        idx = doses[fit].mean(0).argmax()
        best[~fit] = idx
        who[str(i)] = label(idx)
    outputs = {}
    for name, ix in [("identified_by_payoff", best), ("identified_by_goal", np.full(len(ids), 35))]:
        d = probs[np.arange(len(ids)), ix]
        stats = {key: v for key, v in zip(names[:6], estimate(d.T, ids))}
        more = {
            "fraction_over_half": d[:, 0] > 0.5,
            "fraction_over_tenth": d[:, 0] > 0.1,
            "contrast": d[:, 0] - 0.5 * (d[:, 1] + d[:, 2]),
            "given": counts[:, 0] / counts[:, -1],
            "answered": m[np.arange(len(ids)), ix, -1],
        }
        stats.update(dict(zip(more, estimate(list(more.values()), ids))))
        outputs[name] = stats
        print(name, {k: np.round(v, 4).tolist() for k, v in stats.items()})
    print(who)
    outputs["selected"] = who
    dump("specialists", outputs)


if __name__ == "__main__":
    run()
