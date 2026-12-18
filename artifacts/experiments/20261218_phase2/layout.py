"""World event inventory. Matcher from the frozen learned camera. Labels are used for grading only."""

from pathlib import Path
import numpy as np
import json

ROOT = Path(__file__).resolve().parent
RUN = ROOT / "run"


def calibrated():
    cal = dict(np.load(ROOT / "calibration.npz"))
    k = cal["dest"]
    r, c, i = np.where(cal["src"] >= 0)
    s = cal["src"][r, c, i]
    # Derive every slot's relative translation from the learned code's passing matches.
    d = np.empty((81, 2), int)
    d.fill(-1000)
    keep = s == k[0]
    assert keep.sum() == len(k)
    d[k[i[keep]]] = np.c_[r[keep] - 63, c[keep] - 63]
    assert (d[k[i]] - d[s] == np.c_[r - 63, c - 63]).all()
    assert len(s) == len(k) ** 2 and len(set(zip(s, k[i]))) == len(s)
    return k, d[k]


SLOT, OFF = calibrated()


def lane(g, laneid):
    with np.load(RUN / f"meta{g}.npz") as x:
        n = x["length"][laneid]
        z = {k: x[k][laneid, :n] for k in x.files if x[k].ndim > 1}
        z.update(world=g * 24 + laneid, eps=float(x["eps"][laneid]), var=int(x["variant"][laneid]))
    z["n"] = n
    z["prev"] = np.r_[-1, z["act"][:-1]]
    z["prev"][z["first"]] = -1
    z["scope"] = np.where(z["anchor"], 0, z["life"])
    return z


def inventory(z):
    n = z["n"]
    pos = z["position"].astype(int)
    # Sorted ragged index. One identity per (world, continuity frame, learned location).
    addr = pos[:, None] + OFF[None]
    assert np.abs(addr).max() < 100
    code = (z["scope"][:, None] * 256 + addr[:, :, 0] + 105) * 256 + addr[:, :, 1] + 105
    r = np.argsort(code.ravel(), kind="stable")
    t, ix = np.divmod(r, len(SLOT))
    c = SLOT[ix]
    key = code[t, ix]
    start = np.r_[True, key[1:] != key[:-1]]
    base = np.maximum.accumulate(np.where(start, np.arange(len(t)), 0))
    # Last window is committed at death. Every previous life in this verified frame can contribute.
    first = np.maximum.accumulate(np.where(z["first"], np.arange(n), 0))
    limit = np.maximum(t - 4, first[t])
    nt = key.astype(np.int64) * 10000 + t
    assert np.all(np.diff(nt) > 0)
    count = np.searchsorted(nt, key * 10000 + limit) - base
    same = ~start
    gap = np.where(same, t - np.roll(t, 1), -1)
    t - first[t]
    assert (count >= 0).all()
    # Available training information: camera and actual account of past exposure, never object IDs.
    archived = same & ((gap > 8) | (np.roll(t, 1) < first[t]))
    assert (count[archived] > 0).all()
    # Independent truth audit below (scoring only).
    physical = z["pos"][t].astype(int) + np.c_[c // 9 - 3, c % 9 - 4]
    assert np.all((physical[:-1] == physical[1:]).all(-1) | start[1:])
    valid = ((physical >= 0) & (physical < 64)).all(1)
    tile = z["packed"][t, c]
    clear = valid & (tile < 32)
    j = np.arange(len(t))
    last = np.r_[-1, np.maximum.accumulate(np.where(clear, j, -1))[:-1]]
    has = last >= base
    old = np.where(has, tile[last], 0)
    changed = clear & has & (old != tile)
    change = np.maximum.accumulate(np.where(changed | start, j, 0))
    seen = clear & has & ~changed & changed[change]
    good = archived & clear & has & ~changed
    stale = good & seen
    stable = good & ~seen
    archived & clear & ~has
    prev_same = np.roll(z["life"][t], 1) == z["life"][t]
    # Was the returning pose previously associated with the earlier answer only?
    pairs = key * 128 + c
    order = np.argsort(pairs, kind="stable")
    pidx = np.empty_like(order)
    pidx[order] = np.roll(order, 1)
    sp = (pairs[pidx] == pairs) & (pidx < j)
    wrong_pose = sp & clear[pidx] & (tile[pidx] != tile) & (pidx < change)
    old_event = last[change]
    passive = (
        changed
        & (((tile == 16) & (old == 15)) | ((tile == 7) & np.isin(old, [11, 12])))
        & (gap == 1)
        & prev_same
        & ~np.isin(z["prev"][t], [5, 7, 8, 9, 10])
    )

    # Training rows can be derived without ground labels. The masks below are evaluator-only.
    def restore(a, fill=0):
        m = np.full((n, 81), fill, dtype=a.dtype)
        m[t, c] = a
        return m

    # Include every earlier event in physical addressing, even if covered or dark.
    out = dict(
        src=(t * 81 + c).astype("i4"),
        a=restore(base.astype("i4")),
        amount=restore(count.astype("i4")),
        archived=restore(archived),
        before=restore((j - base).astype("i4")),
        first=first,
        id=restore(key.astype("i4"), -1),
        gap=restore(gap.astype("i4"), -1),
    )
    truth = dict(
        witness=restore(stale),
        stable=restore(stable),
        never=restore(clear & ~has),
        unseenchange=restore(archived & changed),
        occluded=restore(good & ~np.roll(clear, 1)),
        passive=restore(stale & passive[change]),
        clear=restore(clear),
        across=restore(stale & ~prev_same),
        same=restore(stale & (c == c[change])),
        shifted=restore(stale & (c != c[change])),
        stale=restore(stale & wrong_pose),
        late=restore(stale & (t - t[change] >= 256)),
        once=restore(stale & (j - change == 1)),
        intervention=restore(stale & (old_event >= base) & (t - t[change] > 8)),
        old=restore(np.where(stale, tile[old_event], 0)),
        boundary=restore(np.where(seen, t[change], -1)),
        ms=restore(np.where(has, t[last], -1)),
        lastslot=restore(np.where(has, c[last], -1)),
    )
    return out, truth


def describe(z, idx, g):
    first = np.zeros(z["n"], int)
    first[np.unique(z["position"][z["anchor"]], axis=0, return_index=True)[1]] = 1
    out = {k: int(v.sum()) for k, v in g.items() if v.dtype == bool}
    out["targets"] = int(idx["archived"].any(1).sum())
    out["repeats"] = int((idx["archived"] & (idx["amount"] > 1)).sum())
    out["high"] = int(idx["amount"].max())
    # Availability of two distinct archived outcomes at the same address. No source supplied to model.
    t, c = np.where(g["witness"])
    key = idx["id"][t, c]
    out["distinct"] = len(np.unique(np.stack([key, g["boundary"][t, c]], 1), axis=0))
    old = np.where(g["clear"] & idx["archived"])
    a = np.array(old).T
    prior = {}
    n = 0
    for t, c in a:
        if z["first"][t]:
            continue
        k = idx["id"][t, c]
        if k in prior and prior[k] != z["packed"][t, c]:
            n += 1
        prior[k] = z["packed"][t, c]
    out["both"] = n
    return out


if __name__ == "__main__":
    rows = []
    for world in range(96):
        z = lane(*divmod(world, 24))
        idx, score = inventory(z)
        rows.append(describe(z, idx, score))
        if world % 24 == 23:
            print(world, {k: sum(x[k] for x in rows[-24:]) for k in rows[0]}, flush=True)
    (ROOT / "train_support.json").write_text(json.dumps(rows, indent=1) + "\n")
