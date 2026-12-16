"""Pair a self-supervised temporal address score with AP1's frozen regression."""

from .core import np, S, D, restore, OLD, write, read, log, save, measure, cat, RUN, sys
from .capture import timeline


def addresses(pos, t, z, sim, weights):
    c = z["cells"]
    # In this intervention only sites absent for >8 frames are replaced. The memory has passed its write lag.
    new, old, first, count, idx, lo, hi = timeline(
        pos[: t + 1], np.array([t]), {**z, "delta": z["offset"]}, 9
    )
    mask = (new[0] >= 0) & (t - new[0] // len(c) > 8)
    choice = old[0].copy()
    runner = np.zeros(len(c), float)
    for i in np.flatnonzero(mask):
        ordered = idx[lo[0, i] : hi[0, i]]
        at, slot = np.divmod(ordered, len(c))
        assert len(ordered) == count[0, i] and np.min(t - at) > 8
        scores = weights[0] * (sim[i, slot] - 1) + weights[1] * np.log(t - at)
        choice[i] = ordered[np.argmax(scores)]
        if len(scores) > 1:
            runner[i] = scores[-1] - max(scores[:-1])
    return mask, old[0], choice, first[0], runner


def verify():
    z = restore("camera")
    sim = restore("affinity")["score"]
    weights = np.array(read("kernel")["models"]["joint"]["coef"])
    reference = restore("drawing")
    L = dict(np.load(S.LABELS / "s0_dev_labels.npz"))
    eps = S.episodes(L)
    _, cfg, _ = OLD.make("cpu")
    e, time = reference["rows"][:, :2].T
    eq, selected, shapes, movement = [], [], [], []
    for j, (episode, t) in enumerate(zip(e, time)):
        pos = D.position(cfg["memory"]["sensor"], eps[episode], np.arange(t + 1)).astype(int)
        mask, old, choice, first, runner = addresses(pos, t, z, sim, weights)
        np.testing.assert_array_equal(mask, reference["eligible"][j, z["cells"]])
        a, b = np.divmod(old, len(z["cells"]))
        p, q = np.divmod(choice, len(z["cells"]))
        agree = (pos[a] == pos[p]).all(1) & (b == q)
        eq.append(agree | ~mask)
        selected.append(choice)
        shapes.append([mask, old == choice, first != old, runner])
        movement.append((b != q) & mask)
    same = np.stack(eq)
    good, latest, multi, runner = np.stack(shapes, axis=1)
    many = good.astype(bool) & multi.astype(bool)
    changed = reference["changed"][:, z["cells"]]
    edit = good.astype(bool)
    save("address", same=same, selected=np.stack(selected), rows=reference["rows"])
    out = dict(
        scores=weights,
        edited=int(edit.sum()),
        sites=int((edit & ~same).sum()),
        views=int((~same.all(1)).sum()),
        cases=len(e),
        changed_sites=int((edit & changed & ~same).sum()),
        exactly_latest=measure(e, latest, many),
        different_slot=int(np.sum(movement)),
        min_margin=float(runner[many].min()),
        max_gap=float(runner[many].max()),
    )
    if np.all(same):
        assert (np.array(movement) == 0).all()
    write("address", out)
    log(out)


def score():
    a = restore("address")
    d = restore("drawing")
    np.testing.assert_array_equal(a["rows"], d["rows"])
    n = len(a["rows"])
    other = ~a["same"].all(1)
    actual = d["latest_draw"].copy()
    if other.any():
        results = cat([dict(np.load(p)) for p in sorted(RUN.glob("tw_????.npz"))])
        idx = results["idx"]
        assert len(np.unique(idx)) == len(idx) and set(np.where(other)[0]) <= set(idx)
        np.testing.assert_array_equal(d["native_draw"][idx], results["native_draw"])
        actual[idx] = results["learned_draw"]
    base = d["y"][:, None]
    isnew = d["rows"][:, 2].astype(bool)
    episodes = d["rows"][:, 0]
    pred = (actual == base).mean(1)
    stats = {}
    for label, mask in [
        ("changed", d["changed"]),
        ("original", d["changed"] & ~isnew[:, None]),
        ("new", d["changed"] & isnew[:, None]),
        ("stable", d["stable"]),
        ("unseen", d["unseen"]),
        ("recent", d["recent"]),
        ("clear", d["clear"]),
    ]:
        stats[label] = {
            k: measure(episodes, pred, mask, (d[k + "_draw"] == base).mean(1))
            for k in ("native", "latest", "snapshot")
        }
    write("reranked", dict(identical=int((~other).sum()), total=n, scores=stats))
    log(stats["changed"])


if __name__ == "__main__":
    if "--score" not in sys.argv:
        verify()
    if read("address")["views"] == 0 or "--score" in sys.argv:
        score()
