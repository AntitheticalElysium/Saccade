"""Reinterpret real old reports, blocking only geometric comparisons to an old view that showed a target."""

import numpy as np, json, sys
from score30_base import HERE, OLD, sha, write
from score29 import result
import physical29 as J
import reconsider29 as Y


def pairing(a, b, lag):
    if len(a) > len(b):
        r, s = pairing(b, a, lag)
        return s, r
    free = np.ones(len(b), bool)
    index = []
    other = lag[tuple(b.T)]
    for t, k in a:
        cost = np.abs(other - lag[t, k]) + np.abs(b[:, 0] - t) * 1e-12
        i = np.where(free, cost, np.inf).argmin()
        assert free[i]
        free[i] = False
        index.append(i)
    return a, b[np.array(index, dtype=int)]


def masks(t, cut, ids, pixels, sel):
    tick = np.arange(len(sel))[:, None]
    older = sel < tick
    age = np.log(np.maximum(tick - sel, 1))
    appeared = pixels[sel].astype(bool)
    remove = np.zeros((4, len(t), len(sel), 2), bool)
    for q, (a, b, which) in enumerate(zip(cut, t, ids)):
        assert not pixels[a : b + 1, which].any()
        any_visible = appeared[..., which].any(-1)
        valid = (tick >= a) & (tick < b) & older
        look = valid & any_visible
        others = valid & ~any_visible
        remove[1, q] = look
        one, two = pairing(np.argwhere(look), np.argwhere(others), age)
        if len(one):
            remove[2, q, one[:, 0], one[:, 1]] = True
            remove[3, q, two[:, 0], two[:, 1]] = True
            assert (
                not (remove[2, q] & ~look).any() and not (remove[3, q] & ~others).any()
            )
            assert (
                remove[2, q].sum()
                == remove[3, q].sum()
                == min(look.sum(), others.sum())
            )
    return remove


def one(g, j, data):
    t, pair, s, c, cut, target, _, pixels, _ = J.items(g, j)
    end = {}
    for i, ids in enumerate(pair):
        end[(int(cut[i]), *ids)] = i
    idx = np.array(list(end.values()), int)
    if not len(idx):
        return None
    t, pair, s, c, cut, target = (u[idx] for u in (t, pair, s, c, cut, target))
    p, h, z, strength, clock, w = (
        data[k].astype(float)
        for k in ("pose", "field", "proposal", "strength", "clock", "weight")
    )
    sel = data["selected"].astype(int)
    keys = clock[sel] - clock[:, None]
    truth, depth = J.raw(g)
    surface = J.RAYS[c] * depth[j, s, c, None]

    def vec(positions):
        pts = positions[s, :2] + J.turn(positions[s, 2], surface[..., :2])
        return pts[:, 0] - pts[:, 1]

    original = vec(p)
    refer = J.norm(vec(truth[j]))
    dirs = J.dates[s[:, 0]] - J.dates[s[:, 1]]
    show = masks(t, cut, pair, pixels, sel)
    baseline = Y.dot(h[t], dirs)
    x, y = Y.branches(
        h,
        keys,
        w,
        z,
        strength,
        np.tile(cut, 4),
        np.tile(t, 4),
        np.tile(dirs, (4, 1)),
        show.reshape(-1, len(p), 2),
    )
    assert np.max(abs(x - y)) < 1.0e-8
    same, without, a, b = np.split(x, 4)
    gap = np.max(abs(same - baseline))
    assert gap < 0.0001
    shifts = dict(
        original=np.zeros_like(baseline),
        before=Y.dot(h[cut], dirs),
        full=baseline,
        without=baseline + without - same,
        matched=baseline + a - same,
        other=baseline + b - same,
    )
    out = dict(
        count=len(idx),
        gap=gap,
        removed=show[1].sum((1, 2)),
        matched=show[2].sum((1, 2)),
    )
    for kind, truth in (("centers", target), ("rays", refer)):
        out[kind] = {k: abs(J.norm(original + u) - truth) for k, u in shifts.items()}
    return out


def run(label, panel):
    root = HERE / "run" / "revisions" / label / panel
    all_rows = []
    for l in range(0, 96, 2):
        with np.load(root / f"{l}.npz") as v:
            sig = json.loads(str(v["sig"]))
            assert sig["panel"] == panel and sig["source"] == sha(
                OLD / "revision_tape.py"
            )
            assert sig["wrapper"] == sha(HERE / "later_world30.py")
            records = {k: v[k] for k in v.files}
        for n, (g, j) in enumerate(records["rows"]):
            data = {
                k: records[k][n]
                for k in ("pose", "field", "proposal", "strength", "selected")
            }
            data.update(clock=records["clock"], weight=records["weight"])
            check = one(g, j, data)
            if check is not None:
                all_rows.append(check)
    doc = dict(
        source=sha(__file__),
        model=sig["model"],
        peak=max(q["gap"] for q in all_rows),
        queries=sum(q["count"] for q in all_rows),
        comparisons=sum(x["removed"].sum() for x in all_rows),
        matched_counts=sum(x["matched"].sum() for x in all_rows),
    )
    for kind in ("centers", "rays"):
        res = doc[kind] = {}
        for group in ("all", "removed", "matched"):
            masks = [
                np.ones(r["count"], bool) if group == "all" else r[group] > 0
                for r in all_rows
            ]
            w = res[group] = {}

            def take(key):
                return np.array(
                    [[s.sum(), r[kind][key][s].sum()] for s, r in zip(masks, all_rows)]
                )

            for a, b in [
                ("full", "before"),
                ("full", "original"),
                ("full", "without"),
                ("without", "before"),
                ("full", "matched"),
                ("other", "matched"),
            ]:
                w[a + "-" + b] = result(take(a), take(b))
    print(
        label,
        panel,
        doc["queries"],
        doc["centers"]["all"]["full-without"]["difference"],
        flush=True,
    )
    write("revisit_" + label + "_" + panel, doc)


if __name__ == "__main__":
    for test in ("dev_poor", "probe_poor", "dev_good"):
        run(sys.argv[1], test)
