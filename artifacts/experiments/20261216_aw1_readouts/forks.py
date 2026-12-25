"""Offline support census: previously seen places beyond today's visible frame. Future labels never select opportunities."""

from .common import C, np, save, guard, log, dump


def split(dev):
    path = C.S.LABELS / ("s0_dev_labels.npz" if dev else "s0_train_labels.npz")
    names = [
        "s_pos",
        "s_view",
        "s_light",
        "s_sleep",
        "t_exogenous",
        "t_action",
        "ep_T",
        "ep_slot",
        "ep_shard",
    ]
    with np.load(path) as f:
        L = {k: f[k] for k in names + [f"s_{m}_{v}" for m in C.G.KINDS for v in ("p", "m")]}
    eps = C.D.load_split(C.ckpt(10)["cfg"])["dev" if dev else "train"]
    lookup = {(int(s), int(slot)): i for i, (s, slot) in enumerate(zip(L["ep_shard"], L["ep_slot"]))}
    s0 = np.array([lookup[(x.shard, x.slot)] for x in eps])
    return L, s0


def census(dev):
    guard()
    L, s0 = split(dev)
    lens = L["ep_T"].astype(int)
    start = np.r_[0, (lens + 1).cumsum()[:-1]]
    xy = C.Q.OFF
    d = np.array(list(C.G.MOVE.values()))
    distances = np.array([5, 5, 4, 4])
    corridors = [[30, 29, 28, 27], [32, 33, 34, 35], [22, 13, 4], [40, 49, 58]]

    def loc(v):
        return 200 * v[..., 0] + v[..., 1]

    pieces = []
    total = eligible = 0
    for episode, e in enumerate(s0):
        n = lens[e]
        s = slice(start[e], start[e] + n)
        a = slice(start[e] - e, start[e] - e + n)
        pos = L["s_pos"][s].astype(int)
        t = np.arange(n)
        awake = ~L["s_sleep"][s].astype(bool) & ~L["t_exogenous"][a].astype(bool)
        total += int(awake.sum())
        if not awake.any():
            continue
        key = L["t_action"][a].astype(int)
        seen = pos[:, None] + xy
        visible = (seen >= 0).all(-1) & (seen < 64).all(-1)
        unknown = np.zeros((n, 63), bool)
        unknown[:, 31] = True
        for m in C.G.KINDS:
            delta = L["s_" + m + "_p"][s].astype(int) - pos[:, None]
            rr, j = np.where(L["s_" + m + "_m"][s] & (abs(delta) <= [3, 4]).all(-1))
            unknown[rr, 31 + delta[rr, j] @ [9, 1]] = True
        points = pos[:, None] + (d * distances[:, None])
        cell = loc(points)
        field = L["s_view"][s].reshape(n, 63)
        clear = visible & ~unknown
        free = np.isin(field, [2, 7, 13]) & clear
        plain = np.stack([free[:, k].all(1) for k in corridors], axis=1)

        def past(mask):
            i, c = np.where(mask)
            code = loc(seen[i, c]) * (n + 1) + i
            order = np.argsort(code)
            q = cell * (n + 1) + t[:, None]
            j = order[np.searchsorted(code[order], q) - 1]
            valid = (loc(seen[i[j], c[j]]) == cell) & (i[j] < t[:, None])
            return valid, t[:, None] - i[j], field[i[j], c[j]], c[j]

        present, age, kind, src = past(clear)
        recent, gap, *_ = past(visible)
        ok = present & (gap > 8) & recent & plain
        opens = ok & np.isin(kind, [2, 7, 13])
        blocks = ok & np.isin(kind, [3, 4, 5, 8, 9, 10, 11, 12, 15, 16])
        test = (opens.sum(1) == 1) & (blocks.sum(1) == 1) & awake
        eligible += int((opens.any(1) & blocks.any(1) & awake).sum())
        for j in np.flatnonzero(test):
            q = np.flatnonzero(opens[j] | blocks[j])
            assert np.all(age[j, q] > 8)
            donor = j - age[j, q]
            assert (pos[donor] + xy[src[j, q]] == points[j, q]).all()
            pieces.append(
                [
                    episode,
                    j,
                    key[j],
                    *q,
                    *opens[j, q].astype(int),
                    *donor,
                    *src[j, q],
                    *kind[j, q],
                    int(L["s_light"][start[e] + j] < 0.5),
                ]
            )
    rows = np.array(pieces)
    name = "forks_dev" if dev else "forks_train"
    save(name, rows=rows)
    assert not dev or len(rows) == 3542
    info = dict(
        awake=total,
        any_mixed=eligible,
        n=len(rows),
        games=len(set(rows[:, 0])),
        before128=int((rows[:, 1] < 128).sum()),
        chosen_pair=int((rows[:, 2, None] == 1 + rows[:, 3:5]).any(1).sum()),
    )
    dump(name, info)
    log(name, info)


if __name__ == "__main__":
    census(True)
    census(False)
