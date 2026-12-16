"""Recompute exactly the same spatial addresses and score normalized sensory witnesses.
Use only offers from completed history, either at read time alone or throughout the entire prefix.
"""

from .core import np, torch, restore, cat, read, RUN, save, write, log, measure, D, S, OLD, M, sys, guard
from .temporal import groups


def assemble(pos, ge, weights, sim):
    offset = ge["offset"]
    C = len(ge["cells"])
    cur, idx, p, count = groups(pos, offset)
    if not len(cur):
        return np.empty((0, 4), int)
    ti, dst = np.divmod(cur, C)
    ages = ti[idx] - p // C
    assert ages.min() > 8
    o = count.cumsum() - count
    logits = (sim[dst[idx], p % C] - 1) * weights[0] + np.log(ages) * weights[1]
    best = np.maximum.reduceat(logits, o)
    at = np.minimum.reduceat(np.where(logits == best[idx], np.arange(len(p)), len(p)), o)
    a, k = np.divmod(p[at], C)
    np.testing.assert_array_equal(pos[ti] + offset[dst], pos[a] + offset[k])
    assert (a + 8 < ti).all()
    return np.stack([ti, dst, a, k], 1)


def prepare():
    guard()
    ge = restore("camera")
    sim = restore("affinity")["score"]
    weights = np.array(read("kernel")["models"]["joint"]["coef"])
    z = restore("drawing")
    e, t = z["rows"][:, :2].T
    address = restore("address")
    lab = dict(np.load(S.LABELS / "s0_dev_labels.npz"))
    eps = S.episodes(lab)
    _, cfg, _ = OLD.make("cpu")
    rows = []
    total = 0
    for epi in np.unique(e):
        hit = np.where(e == epi)[0]
        end = t[hit].max() + 1
        total += end
        ticks = np.arange(end)
        pos = D.position(cfg["memory"]["sensor"], eps[epi], ticks).astype(int)
        a = assemble(pos, ge, weights, sim)
        for j in hit:
            x, k, u, b = a[a[:, 0] == t[j]].T
            np.testing.assert_array_equal(np.sort(k), np.flatnonzero(z["eligible"][j, ge["cells"]]))
            np.testing.assert_array_equal(u * len(ge["cells"]) + b, address["selected"][j, k])
        # Compare the entire first half with the same sequence truncated to that half.
        if len(a):
            boundary = end // 2
            part = assemble(pos[:boundary], ge, weights, sim)
            np.testing.assert_array_equal(a[a[:, 0] < boundary], part)
            rows.append(np.column_stack([np.repeat(epi, len(a)), a, pos[a[:, 2]]]))
    data = np.concatenate(rows)
    save("schedule", data=data)
    out = dict(writes=int(total), views=len(np.unique(data[:, :2], axis=0)), substitutions=len(data))
    write("feedback_schedule", out)
    log(out)


class Override:
    def __init__(self, ge):
        self.code = ge
        self.cells = ge["cells"]
        self.table = restore("schedule")["data"]

    def activate(self, games, mem, dev):
        rows = []
        for lane, g in enumerate(games):
            hit = self.table[self.table[:, 0] == g].copy()
            hit[:, 0] = lane
            if len(hit):
                rows.append(hit)
        self.by_time = {}
        if not rows:
            return
        h = np.concatenate(rows)
        lane, clock, dst, src_t, src, x, y = h.T
        dsts = torch.tensor(self.cells[dst], device=dev)
        sl = torch.tensor(self.cells[src], device=dev)
        phase = mem.location.phase(torch.tensor(h[:, 5:], device=dev))
        feature = torch.stack([mem.feature(s, phase) for s in range(4)], 1)
        for t in np.unique(clock):
            i = np.where(clock == t)[0]
            # Group the weight application by physical trajectory to keep peak VRAM bounded.
            per = []
            for g in np.unique(lane[i]):
                j = i[lane[i] == g]
                per.append((int(g), dsts[j], sl[j], feature[j]))
            self.by_time[int(t)] = per

    def update(self, bank, t):
        for g, dst, src, phi in self.by_time.get(int(t), []):
            vals = (phi.transpose(0, 1) @ bank.W[g].transpose(1, 2)).unflatten(-1, (M.SLOTS, bank.mem.c))
            col = vals[:, torch.arange(len(src)), src]
            for s, row in enumerate(bank.values):
                row[g, 0].unflatten(0, (M.SLOTS, bank.mem.c))[dst] = col[s]


def score(tag):
    ref = restore("drawing")
    out = cat([dict(np.load(p)) for p in sorted(RUN.glob(tag + "_????.npz"))])
    order = out["idx"].argsort()
    np.testing.assert_array_equal(out["idx"][order], np.arange(len(ref["rows"])))
    test = out["read_draw"][order]
    e, _, added, _ = ref["rows"].T
    a = (test == ref["y"][:, None]).mean(1)
    result = {}
    for k, m in [
        ("old", ref["changed"] & ~added[:, None].astype(bool)),
        ("new", ref["changed"] & added[:, None].astype(bool)),
        ("changed", ref["changed"]),
        ("stable", ref["stable"]),
        ("recent", ref["recent"]),
        ("unseen", ref["unseen"]),
        ("clear", ref["clear"]),
    ]:
        result[k] = {
            q: measure(e, a, m, (ref[q + "_draw"] == ref["y"][:, None]).mean(1))
            for q in ["native", "latest", "snapshot"]
        }
    save(tag, actual=test, rows=ref["rows"])
    write(tag, result)
    log(tag, result["changed"], result["stable"]["native"])


if __name__ == "__main__":
    if "--score" in sys.argv:
        score(sys.argv[-1])
    else:
        prepare()
