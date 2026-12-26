"""Build the matched intervention cases using observed times and episode boundaries only."""

from paired import D, np, dump


def make():
    c = dict(np.load(D / "craftax_metadata.npz"))
    w = dict(np.load(D / "waking.npz"))
    t = c["clock"].astype(int)
    y = c["reward"]
    # Columns are times in the same world. All named rows are before the next direct read at start.
    indices = np.full((*y.shape, 6), -1, dtype=int)
    lives = []
    for i in range(len(t)):
        for j in np.where(w["first"][i] & (y[i] == 1.0))[0]:
            when = t[i, j]
            same = c["life"][i] == c["life"][i, j]
            sibling = (y[i] == 1.0) & ~c["sleep"][i] & same & ~c["death"][i]
            before = t[i][sibling & (t[i] < when - 1)]
            after = t[i][sibling & (t[i] > when + 1)]
            zero = (y[i] == 0) & same & (t[i] < when) & ~w["woke"][i]
            sleep = t[i][zero & c["sleep"][i]]
            day = t[i][zero & ~c["sleep"][i]]
            if not len(before) or not len(after) or not len(sleep) or not len(day):
                continue
            b, a, n, d = before[-1], after[0], sleep[-1], day[-1]
            first = max((a // 64 + 1) * 64, a + 1 + 5)
            available = same & (t[i] >= first)
            if not available.any():
                continue
            col = [when, b, a, n, d, first]
            assert len(set(col)) == 6 and max(col[:5]) < first
            assert np.all(indices[i, available] == -1)
            indices[i, available] = col
            lives.append([i, *col, int(c["life"][i, j]), int((available & w["woke"][i]).sum())])
    valid = indices[:, :, 0] >= 0
    assert (~valid | w["had"]).all()
    assert (w["prior"][valid] == indices[:, :, 0][valid] + 1).all()
    assert (w["blockbase"][valid] > indices[:, :, :5][valid].max(axis=1)).all()
    assert (t[valid] >= indices[:, :, 5][valid]).all()
    np.savez_compressed(D / "matched_times.npz", rows=indices, lives=np.array(lives))
    for name, m in [
        ("all", valid),
        ("sleep", valid & c["sleep"]),
        ("repeat", valid & w["woke"]),
        ("zero", valid & w["woke"] & (y == 0)),
    ]:
        print(name, m.sum(), m.any(1).sum())
    print(len(lives), "lives")
    return indices


if __name__ == "__main__":
    make()
