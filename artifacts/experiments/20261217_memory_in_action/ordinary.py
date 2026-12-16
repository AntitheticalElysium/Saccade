"""A check on S1 scenes without selecting for terrain type or movement, disjoint from the changed-state study."""

from .core import np, S, OLD, D, Q, W, save, restore, log, read, cat, RUN, measure, write, sys
from .feedback import assemble


def prepare():
    ge = restore("camera")
    sim = restore("affinity")["score"]
    weights = np.array(read("kernel")["models"]["joint"]["coef"])
    base = restore("drawing")["rows"]
    f = np.load(W / "s1/results.samples.npz")
    e, t = f["episode"], f["time"]
    separate = np.setdiff1d(np.unique(e), base[:, 0])
    assert len(separate) == 672
    choose = np.random.default_rng(170438).permutation(separate)[:128]
    j = np.flatnonzero(np.isin(e, choose))
    assert len(j) == 2790
    e, t = e[j], t[j]
    labels = dict(np.load(S.LABELS / "s0_dev_labels.npz"))
    episodes = S.episodes(labels)
    _, cfg, _ = OLD.make("cpu")
    y, panels = Q.panels(labels, e, t)
    kind = np.zeros(y.shape, int)
    selected = np.full((len(t), len(ge["cells"])), -1, int)
    for ep, x in enumerate(Q.G.episode_grids(labels)):
        m = np.flatnonzero(e == ep)
        if len(m):
            p = D.position(cfg["memory"]["sensor"], episodes[ep], np.arange(max(t[m]) + 1)).astype(int)
            kind[m] = x["grid"].reshape(-1, 63)[t[m]]
            donors = assemble(p, ge, weights, sim)
            for idx in m:
                tick, k, u, b = donors[donors[:, 0] == t[idx]].T
                selected[idx, k] = u * len(ge["cells"]) + b
    save("general", rows=np.column_stack([e, t, j]), y=y, kind=kind, selected=selected, **panels)
    log(len(j), len(np.unique(e)), (selected >= 0).any(1).sum(), (selected >= 0).sum())


def score():
    ref = restore("general")
    pred = cat([dict(np.load(p)) for p in sorted(RUN.glob("broad_????.npz"))])
    order = pred["idx"].argsort()
    e, t, _ = ref["rows"].T
    np.testing.assert_array_equal(pred["idx"][order], np.arange(len(t)))
    x = {k: v[order] for k, v in pred.items()}
    np.testing.assert_array_equal(x["edit"], ref["selected"] >= 0)
    present = ref["kind"] > 0
    relevant = np.arange(63) != 31

    def rates(k):
        kind = x[k + "_kind"]
        exact = (kind == ref["kind"][:, None]).mean(1)
        unmatched = (kind > 0).mean(1)
        ok = (x[k + "_draw"] == ref["y"][:, None]).mean(1)
        return dict(
            exact=(exact, present & relevant),
            ghost=(unmatched, ~present & relevant),
            latent=(x[k + "_cost"].mean(1), np.ones(len(e), bool)),
            **{
                v: (ok, ref[v])
                for v in [
                    "clear",
                    "archive",
                    "archive_after_seen_change",
                    "stable_archive",
                    "unseen",
                    "recent",
                    "archive_changed",
                ]
            },
        )

    a, b = rates("native"), rates("learned")
    unmodified = ~x["edit"].any(1)
    for key in ["kind", "draw", "cost"]:
        np.testing.assert_array_equal(x["native_" + key][unmodified], x["learned_" + key][unmodified])
    stats = {name: measure(e, s, m, a[name][0]) for name, (s, m) in b.items()}
    edits = x["edit"].any(1)
    stats["other_stable"] = measure(
        e,
        b["stable_archive"][0],
        ref["stable_archive"] & ~ref["archive_after_seen_change"],
        a["stable_archive"][0],
    )
    stats["queried"] = measure(e, edits)
    stats["changed_views"] = measure(e, (x["native_draw"] != x["learned_draw"]).any((1, 2)))
    write("ordinary", stats)
    save("broad", rows=ref["rows"], **x)
    log(stats)


if __name__ == "__main__":
    if "--report" in sys.argv:
        score()
    else:
        prepare()
