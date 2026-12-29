"""Opportunity census for a physical intervention. Reads no model response."""

import json
import numpy as np
from base29 import RUN, HERE, save, sha
import boundary_data as D
import physical29 as J
import core29 as C

PANELS = {
    "dev_good": (range(2, 6), "good"),
    "dev_poor": (range(2, 6), "poor"),
    "probe_poor": (range(136, 140), "poor"),
}
PATH = RUN / "linked_inputs"


def masks(g, j, mode):
    v = C.load(g, mode, 28439)["selected"][j].numpy().astype(int)
    truth, depth = J.raw(g)
    a = D.census(truth[j], depth[j], v)
    if g < 6:
        with np.load(RUN / "boundary" / f"{g}-{j}-{mode}.npz") as f:
            assert all(np.allclose(a[k], f[k]) for k in a)
    q, name, s, cell, cut, d, hit, pix, _ = J.items(g, j)
    end = {}
    for k, (hide, who) in enumerate(zip(cut, name)):
        end[(int(hide), *who)] = k
    rows = []
    n = 1001
    t = a["t"]
    log = np.log((np.arange(n)[:, None] - v).clip(1))
    for i in end.values():
        x, y = np.sort(s[i])
        if y - x < 32:
            continue
        assert not pix[cut[i] : q[i] + 1, name[i]].any()
        touched = pix[v][:, :, name[i]].any((1, 2))
        ok = (t >= cut[i]) & (t < q[i]) & (a["s"] <= (x + y) / 2) & ~touched[t]
        if not ok.any():
            continue
        rel = np.zeros((n, 2), bool)
        rel[t[ok], a["slot"][ok]] = True
        comp = np.zeros_like(rel)
        choices = (~touched[:, None]) & (~rel) & (v < np.arange(n)[:, None])
        choices[: cut[i]] = False
        choices[q[i] :] = False
        eligible = int(rel.sum()) <= int(choices.sum())
        if eligible:
            indices = np.argwhere(choices)
            left = np.ones(len(indices), bool)
            time, slot = indices.T
            age = log[time, slot]
            for ta, k in np.argwhere(rel):
                distance = np.abs(log[ta, k] - age)
                # Match lag first, and on ties choose a nearby time in the same gap.
                nearest = np.where(left, distance + np.abs(ta - time) * 1.0e-12, np.inf).argmin()
                assert left[nearest]
                left[nearest] = False
                comp[time[nearest], slot[nearest]] = True
            assert comp.sum() == rel.sum() and not (rel & comp).any()
        rows.append((i, not touched[cut[i] : q[i]].any(), bool(hit[i].all()), eligible, rel, comp))

    def extract(k, shape, dtype):
        return np.asarray([x[k] for x in rows], dtype=dtype).reshape((len(rows), *shape))

    return dict(
        case=extract(0, (), int),
        strict=extract(1, (), bool),
        seen=extract(2, (), bool),
        has_control=extract(3, (), bool),
        target=extract(4, (n, 2), bool),
        other=extract(5, (n, 2), bool),
    )


def census():
    PATH.mkdir(exist_ok=True)
    out = dict(
        script=sha(__file__),
        physical=sha(HERE / "physical29.py"),
        comparison=sha(HERE / "boundary_data.py"),
        samples={},
    )
    for panel, (groups, mode) in PANELS.items():
        counts = []
        source = {}
        for g in groups:
            for j in range(24):
                rows = masks(g, j, mode)
                p = PATH / f"{g}-{j}-{mode}.npz"
                np.savez_compressed(p, **rows)
                source[p.name] = sha(p)
                counts.append(
                    [
                        len(rows["case"]),
                        int(rows["strict"].sum()),
                        int(rows["seen"].sum()),
                        int(rows["has_control"].sum()),
                        int(rows["target"].sum()),
                    ]
                )
        a = np.array(counts)
        info = dict(counts=a.sum(0), walks=(a > 0).sum(0), files=source)
        print(panel, info["counts"], info["walks"], flush=True)
        out["samples"][panel] = info
    save("separation_selection", out)


if __name__ == "__main__":
    census()
