"""Regrade naturally occurring returns by whether the matching instruction had earned a reward."""

from paired import D, R, load, estimate, np, dump, ci_diff
from cue_design import Z
from collections import defaultdict


def design():
    a = load("maze", 2, "motor")
    r = a["rows"]
    i, t, _, truth = r[:, :4].astype(int).T
    past = Z["age"][i, t] >= 65
    known = Z["known"][i, t] & past & (truth < 6)
    np.testing.assert_array_equal(truth[known], Z["teacher"][i, t][known])
    paid = Z["y_ever"][i, t] > 0
    allprior = (np.column_stack([np.zeros(len(Z["g"])), Z["reward"].cumsum(1)])[i, t]) > 0
    assert np.all(paid <= allprior)
    missed = known & ~paid
    old = known & paid
    cid = np.searchsorted(np.unique(i), i) // 2
    label = Z["goal"][i, t]
    paired = np.intersect1d(i[old], i[missed])
    q = {
        "old": old,
        "never": missed,
        "different_prev_reward": missed & allprior,
        "no_prev_reward": missed & ~allprior,
        "old_overlap": old & np.isin(i, paired),
        "never_overlap": missed & np.isin(i, paired),
    }
    for tag in ("old", "never"):
        q[tag + "_late"] = q[tag] & (t >= 640)
    out = {}
    for epoch in (1, 2):
        b = load("maze", epoch, "motor")
        if b is None:
            continue
        # Only time and world are fixed across the teacher change. Require identical answer labels on every studied decision.
        np.testing.assert_array_equal(b["rows"][:, :2], r[:, :2])
        np.testing.assert_array_equal(b["rows"][known, 3], truth[known])
        names = b["names"].tolist()
        logits = b["rows"][:, 4 : 4 + len(names)].astype(float)
        actions = b["rows"][:, 4 + len(names) :]
        correct = (actions == truth[:, None]).astype(float)
        s = out[f"age{epoch}"] = {}
        for key, on in q.items():
            if not on.any():
                continue
            p = s[key] = dict(
                n=int(on.sum()),
                mazes=len(np.unique(i[on])),
                pairs=len(np.unique(cid[on])),
                requests=len(np.unique(np.stack([i[on], label[on]]), axis=1)[0]),
            )
            p["per_game"] = {}
            for v in np.unique(i[on]):
                u = on & (i == v)
                p["per_game"][str(v)] = dict(
                    n=int(u.sum()),
                    foreign=float((correct[u, 0] - correct[u, 1]).mean()),
                    last64=float((correct[u, 0] - correct[u, 3]).mean()),
                )
            for j, n in enumerate(names):
                xa = correct[:, 0] - correct[:, j]
                values = xa[on]
                losses = logits[on, 0] - logits[on, j]
                p[n] = dict(zip(["acc", "cost", "logcost"], estimate([correct[on, j], values, losses], cid[on])))
                means = np.array([xa[on & (i == v)].mean() for v in np.unique(i[on])])
                p[n]["equal_game"] = float(means.mean())
                if p["pairs"] >= 2:
                    loo = np.array([xa[on & (cid != v)].mean() for v in np.unique(cid[on])])
                    p[n]["range"] = [float(loo.min()), float(loo.max())]
            print(
                epoch,
                key,
                p["n"],
                p["mazes"],
                p["pairs"],
                p["requests"],
                np.round(np.asarray(p[names[1]]["cost"]) * 100, 2),
                p[names[1]]["equal_game"],
                p[names[1]].get("range"),
            )
    earliest = {}
    for h in np.unique(i[old]):
        sel = np.flatnonzero((i == h) & old)
        hits = (Z["reward"][h] > 0).astype(int)
        earlier = np.maximum.accumulate(
            np.where(hits[:, None] & np.eye(6, dtype=int)[Z["goal"][h]], np.arange(1000)[:, None], -9999), 0
        )
        prev = earlier[t[sel] - 1, label[sel]]
        block = 64 * (t[sel] // 64)
        assert np.all(prev >= 0)
        eligible = (prev >= 25) & (prev + 25 <= block)
        candidates = sorted(set(block[eligible]))
        if not candidates:
            continue
        win = max(candidates, key=lambda u: int((eligible & (block == u)).sum()))
        pick = eligible & (block == win)
        offsets = t[sel[pick]] - win
        table = np.full(64, -1)
        table[offsets] = prev[pick]
        assert len(np.unique(table[offsets])) == 1 or len(np.unique(label[sel[pick]])) > 1
        earliest[str(h)] = {"a": int(win), "event": table.tolist(), "n": int(pick.sum())}
    out["choices"] = earliest
    print("pair scope", len(earliest), sum(d["n"] for d in earliest.values()), [v["n"] for v in earliest.values()])
    dump("grounded_goal", out)


if __name__ == "__main__":
    design()
