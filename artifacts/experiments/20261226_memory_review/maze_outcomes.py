"""The same original recordings for both agents, under different training label distributions. Do not use to call a winner."""

from paired import D, G, np, estimate, dump, load


def main(age):
    a, b = [load("maze", age, "rewards", p) for p in (False, True)]
    if not a or not b:
        return
    order = lambda x: x["rows"][np.lexsort((x["rows"][:, 1], x["rows"][:, 0]))].astype(float)
    x, y = order(a), order(b)
    np.testing.assert_array_equal(x[:, :4], y[:, :4])
    ids, t, r, e = x[:, :4].astype(int).T
    ix = np.load(G.parent / "20261223_maze_judge/panel/dev.npz")["mazes"]
    assert len(x) == len(ix) * 1000
    sizes = np.zeros(len(x), int)
    wrong = np.zeros(len(x), bool)
    facing = np.zeros(len(x), bool)
    exceptions = np.zeros(len(x), bool)
    for i, (g, j) in enumerate(ix):
        with np.load(G.parent / f"20261223_maze_judge/raw/raw-{g:05d}.npz") as z:
            q = lambda k: z[f"{j}_{k}"]
            m = ids == i
            np.testing.assert_array_equal(q("reward"), r[m])
            sizes[m] = q("size")
            goal = q("goal")[:1000].astype(int)
            actual = q("touched").astype(int)
            np.testing.assert_array_equal(t[m], np.arange(1, 1001))
            exceptions[m] = r[m] != ((actual >> goal) & 1)
            assert not exceptions[m][1:].any()
            wrong[m] = (actual > 0) & (r[m] == 0)
            facing[m] = q("shown_pixels")[np.arange(1000), goal] > 0
    assert np.sum(exceptions) == 2 and (t[exceptions] == 1).all()
    group = ids % (len(ix) // 2)
    out = {}
    for n, sel in dict(
        all=ids >= 0,
        late=t > 500,
        rewarded=r > 0,
        rewarded_contact=(r > 0) & ~exceptions,
        no_initial=t > 1,
        ordinary=r == 0,
        requested_visible=facing,
        other_contact=wrong,
        small=sizes == 9,
        large=sizes == 15,
        large_contact=(r > 0) & (sizes == 15),
        large_other=wrong & (sizes == 15),
    ).items():
        if not sel.any():
            continue
        cols = dict(
            new=-x[:, 4], old=-y[:, 4], edge=x[:, 4] - y[:, 4], swap=x[:, 4] - x[:, 6], off=x[:, 4] - x[:, 8]
        )
        vals = estimate([v[sel] for v in cols.values()], group[sel])
        out[n] = dict(n=int(sel.sum()), pairs=len(np.unique(group[sel])), **dict(zip(cols, vals)))
        print(
            age, n, sel.sum(), *[k + " %.3f [%.3f,%.3f]" % tuple(1000 * np.array(v)) for k, v in zip(cols, vals)]
        )
    dump(f"maze_reward_{age}", out)


if __name__ == "__main__":
    for k in (1, 2):
        main(k)
