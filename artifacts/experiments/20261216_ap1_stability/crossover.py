"""Crossed distant action and outcome intervention. Discovery games excluded from the new primary subset."""

import sys
from .base import C, OUT, output, np, torch, measure, save, write


def panel(d, negative=False):
    L = d.l
    skip = set(np.load(OUT / "factual.npz")["ep"])
    view = L["s_view"].reshape(-1, 63)
    total = L["s_ach"].sum(1).astype(int)
    units = []
    pool = set(np.load(OUT / "cross.npz")["query"][:, 0]) if negative else set()
    for i, steps in enumerate(d.lengths):
        if i in skip or (negative and i not in pool):
            continue
        start = d.starts[i]
        cmd = L["t_action"][d.offset[i] : d.offset[i] + steps]
        awarded = np.diff(total[start : start + steps + 1]) > 0
        earn = [np.flatnonzero((cmd == a) & awarded) for a in [7, 9]]
        if not all(len(k) == 1 for k in earn):
            continue
        older = [int(k[0]) for k in earn]
        later = []
        for a, kind in [(7, 4), (9, 12)]:
            t = np.flatnonzero((cmd == a) & (~awarded) & (np.arange(steps) > max(older) + 96))
            new = (view[start + t + 1] == kind) & (view[start + t] != kind)
            good = new.any(1)
            # The command does not translate the camera. Require the new tile to be adjacent.
            assert (new[good][:, [30, 32, 22, 40]].any(1)).all()
            if negative:
                good = ~good
            if good.any():
                later.append(t[good][0])
        if len(later) == 2:
            units.append([i, *older, *later])
    rows = np.array(units)
    assert len(rows) == (132 if negative else 172)
    return rows[np.argsort(rows[:, 3:].max(1))]


@torch.no_grad()
def main():
    d = C.Data()
    negative = "--negative" in sys.argv
    groups = panel(d, negative)
    m, cfg, _ = C.make()
    b = m.belief
    results = []
    for start in range(0, len(groups), 8):
        sample = groups[start : start + 8]
        name = ("failed%03d" if negative else "paired%03d") % start
        if (OUT / (name + ".npz")).exists():
            results.append(dict(np.load(OUT / (name + ".npz"))))
            continue
        n = len(sample)
        y = np.full((n, 2, 5, 2), np.nan)
        state = m.record.zero(n, C.CPU)
        carry = b.initial(n * 5, C.CPU)
        last = sample[:, 3:].max(1) + 1
        for lo in range(0, max(last), 32):
            hi = min(max(last), lo + 32)
            steps = np.arange(lo, hi)
            records = [
                [(int(e), k + 1, int(t), *d.tape[d.starts[e] + t]) if t < last[k] else None for t in steps]
                for k, e in enumerate(sample[:, 0])
            ]
            c = C.T.tensors(C.D.gather(d.ep, records), C.CPU)
            obs = m.perception(c["frames"], c["fixation"])
            _, rs = m.record.scan(obs.p, c["first"], state)
            state = rs[:, -1].clone()

            def spread(z):
                return z[:, None].expand(-1, 5, *z.shape[1:]).clone()

            rew = spread(c["reward"])
            act = spread(c["action"])
            for role in [1, 2]:
                past = sample[:, role]
                mask = torch.from_numpy(steps[None] == past[:, None])
                assert (act[:, role][mask] == [7, 9][role - 1]).all()
                rew[:, role] -= torch.from_numpy((steps[None] == past[:, None] + 1).astype("f"))
                act[:, role + 2][mask] = 0
            emb = spread(b.percept_embed(obs, rs))
            xx = b.tokens(*(z.flatten(0, 1) for z in (emb, rew, spread(c["terminated"]), act)))
            pred, carry = b(xx, carry)
            for role in [0, 1]:
                pick, t = np.where(steps[None] == sample[:, role + 3, None])
                if not len(pick):
                    continue
                assert (act[pick, :, t] == [7, 9][role]).all()
                v = pred[:, 1::2].unflatten(0, (n, 5))[pick, :, t, :]
                logits = m.outcome.bin_logp(m.outcome.features(v, None)).exp()
                y[pick, role, :, 0] = logits[..., m.outcome.bin_value >= 0.5].sum(-1).numpy()
                y[pick, role, :, 1] = (logits * m.outcome.bin_value).sum(-1).numpy()
        assert np.isfinite(y).all()
        save(name, query=sample, pred=y)
        results.append(dict(query=sample, pred=y))
        if start % 32 == 0:
            output(start + n)
    raw = C.combine(results)
    np.testing.assert_array_equal(raw["query"], groups)
    save("failed" if negative else "cross", **raw)
    score(raw, negative)


def score(raw, negative=False):
    group = raw["query"]
    ep = group[:, 0]
    assert len(ep) == len(set(ep)) == (132 if negative else 172)
    lag = group[:, 3:] - group[:, 1:3] - 1
    assert lag.min() >= 96
    report = dict(lags=np.quantile(lag, [0, 0.25, 0.5, 0.75, 1]), eligible=len(ep))
    for i, metric in enumerate(["bonus", "expected"]):
        pred = raw["pred"][..., i]
        for j, what in [(1, "outcome"), (3, "command")]:
            same = pred[:, [0, 1], [j, j + 1]]
            wrong = pred[:, [0, 1], [j + 1, j]]
            base = pred[:, :, 0]
            info = dict(
                paired=measure(ep, same, y=wrong),
                original=measure(ep, same, y=base),
                control=measure(ep, wrong, y=base),
                stone=measure(ep, same[:, 0], y=wrong[:, 0]),
                furnace=measure(ep, same[:, 1], y=wrong[:, 1]),
                long=measure(ep, same, lag >= 200, wrong),
                larger=measure(ep, same - wrong > 0.1),
                median=np.median(same - wrong),
                sign_wins=int(((same - wrong).mean(1) > 0).sum()),
                both=int(((same - wrong) > 0.1).all(1).sum()),
            )
            report[metric + "_" + what] = info
            print(metric, what, info["paired"], info["larger"])
    if negative:
        pos = np.load(OUT / "cross.npz")
        subset = np.array([np.flatnonzero(pos["query"][:, 0] == i)[0] for i in ep])
        for j, key in [(1, "outcome"), (3, "command")]:

            def delta(v):
                return v[:, [0, 1], [j, j + 1], 0] - v[:, [0, 1], [j + 1, j], 0]

            report["contrast_" + key] = measure(ep, delta(pos["pred"][subset]), y=delta(raw["pred"]))
    write("negative" if negative else "crossover", report)


if __name__ == "__main__":
    main()
