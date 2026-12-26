"""Event identity versus mere reward, all direct comparisons starting together."""

import numpy as np
import sys, copy, gc
import torch
from cpu_mamba import note, load, R, D, NEW, E

if NEW:
    from event_probe import smooth
from cross import prep

assert E == 2
model_label = "new" if NEW else "old"
names = ["intact", "event", "earlier", "later", "sleep_exchange", "day_exchange"]


if not NEW:
    names = names[:4]


def encode(m, cfg, i, times):
    # Preserve the originally observed memory. Only the two explicit next-step fields change in each swap.
    a = m.belief.recollection
    last = []
    before = a.past

    def capture(st, *args, **kw):
        last[:] = [st]
        return before(st, *args, **kw)

    a.past = capture
    try:
        ev = prep(m, cfg, i)
    finally:
        del a.past
    st = last[0]
    f = a.fields[0]
    w = np.unique(times[times[:, 0] >= 0], axis=0)
    col = np.cumsum([0, *f.moments.values()])
    fields = {n: list(f.moments).index(n) for n in ("came", "surprised")}
    variants = {}
    for ix in (3, 4):
        o = copy.copy(st)
        o.codes = st.codes.clone()
        l = torch.as_tensor(np.r_[w[:, 0], w[:, ix]] + 8)
        r = torch.as_tensor(np.r_[w[:, ix], w[:, 0]] + 8)
        assert l.unique().numel() == len(l)
        for n, j in fields.items():
            assert torch.all(st.there[:, l, j])
            sl = slice(col[j], col[j + 1])
            o.codes[:, l, sl] = st.codes[:, r, sl]
            torch.testing.assert_close(o.codes[:, r, sl], st.codes[:, l, sl], rtol=0, atol=0)
        z = a.past(o)
        variants[ix] = z.key, z.what
    return ev, variants


def final(model, x, start=None):
    b = model.belief
    cache = []
    for j in range(3, 6):
        mx = b.mixers[j]
        s = mx.initial(1, "cpu") if start is None else start[j - 3]
        ys = []
        for t in range(0, x.size(1), 512):
            y, s = mx(b.norms[j](x[:, t : t + 512]), s)
            ys.append(y)
        x = x + torch.cat(ys, 1)
        cache.append(s)
    return b.final_norm(x), cache


def measure_new(m, cfg, i, times, clock):
    on = times[:, 0] >= 0
    ev, variants = encode(m, cfg, i, times)
    mid = ev["mid"]
    l = mid.size(1) // 2
    a = m.belief.recollection
    kin, val = ev["theta"]["key"], ev["theta"]["values"]
    ask = mid[:, ::2]
    one = torch.zeros(l, 5, 4)
    lanes = [[] for _ in names]
    boundaries = np.r_[np.flatnonzero(ev["c"]["first"][0].numpy()), l]
    assert np.array_equal(clock, np.where(~ev["c"]["first"][0].numpy())[0] - 1)
    raw = np.full((l, 6), -1)
    raw[clock] = times
    for begin, end in zip(boundaries, boundaries[1:]):
        raw[end - 1] = raw[end - 2] if end - begin > 1 else -1
    for t in range(0, l, 64):
        u = min(l, t + 64)
        stop = t + 8
        index = torch.arange(stop)[None].masked_fill(torch.arange(stop)[None] < 8, -1)
        cuts = np.r_[t, t + 1 + np.flatnonzero(raw[t : u - 1, 0] != raw[t + 1 : u, 0]), u]
        for s, e in zip(cuts, cuts[1:]):
            s, e = int(s), int(e)
            row = raw[s, :5] + 8
            inputs = ask[:, s:e]
            pair = (kin[:, :stop], val[:, :stop])
            a.tally = []
            y = smooth(a, inputs, pair, index, s, t == 0)
            weights = a.tally[0][-1][0]
            a.tally = None
            lanes[0].append(y)
            if min(row) < 8:
                for branch in lanes[1:]:
                    branch.append(y)
                continue
            assert max(row) < stop
            one[s:e] = weights[..., row].transpose(-2, -1)
            for j, f in enumerate(row[:3]):
                altered = index.clone()
                altered[0, f] = -1
                lanes[j + 1].append(smooth(a, inputs, pair, altered, s, False))
            for j in (3, 4):
                who = [int(row[0]), int(row[j])]
                codes = []
                for z, z1 in zip(pair, variants[j]):
                    changed = z.clone()
                    changed[:, who] = z1[:, who]
                    codes.append(changed)
                lanes[j + 1].append(smooth(a, inputs, codes, index, s, False))
    paths = [torch.stack([ask + torch.cat(parts, 1), mid[:, 1::2]], 2).flatten(1, 2) for parts in lanes]
    return finish(m, ev, paths, one, raw, boundaries, clock, on)


def finish(m, ev, paths, one, raw, boundaries, clock, on):
    outputs = [[] for _ in names]
    for begin, end in zip(boundaries, boundaries[1:]):
        valid = np.where(raw[begin:end, 0] >= 0)[0]
        start = begin + valid[0] if len(valid) else end
        prefix = paths[0][:, 2 * begin : 2 * start]
        assert prefix.shape[1] > 0
        history, states = final(m, prefix)
        for y, out in zip(paths, outputs):
            assert torch.equal(y[:, 2 * begin : 2 * start], prefix)
            out.append(history)
            if start < end:
                out.append(final(m, y[:, 2 * start : 2 * end], states)[0])
    # The action token at clock forecasts the outcome arriving at clock+1.
    got = []
    for out in outputs:
        h = m.outcome.features(torch.cat(out, 1)[0, 2 * clock + 1], None)
        y = ev["c"]["reward"][0, clock + 1]
        got.append(torch.stack([m.outcome.reward_logp(h, y), m.outcome.reward_logp(h, y + 1)], -1).numpy())
    got = np.stack(got)
    assert np.array_equal(got[:, ~on], np.repeat(got[:1, ~on], len(names), axis=0))
    err = np.mean(abs(got[0, :, 0] - ev["base"][:, 0]))
    assert err < 0.0002, err
    return dict(lp=got, weight=one[clock].numpy(), error=err)


def measure_old(m, cfg, i, times, clock):
    ev = prep(m, cfg, i, check=True)
    mid = ev["mid"]
    L = mid.shape[1] // 2
    boundaries = np.r_[np.flatnonzero(ev["c"]["first"][0].numpy()), L]
    raw = np.full((L, 6), -1)
    raw[clock] = times
    for begin, end in zip(boundaries, boundaries[1:]):
        raw[end - 1] = raw[end - 2] if end - begin > 1 else -1
    a = m.belief.association
    assert a.lag == 5
    k, v, first = [ev["theta"][q] for q in ("key", "values", "first")]
    init = a.initial(1, "cpu")
    full = a.scan(init, k, v, first, torch.arange(L)[None] == 0)[0]
    # Row t is executed at t, its event is written on arrival t+1.
    terms = (k[0, :-1, :, None] * v[0, 1:, None]).masked_fill(first[0, 1:, None, None], 0.0)
    ids = np.flatnonzero(raw[:, 0] >= 0)
    assert (raw[ids, :5] + 1 + a.lag <= ids[:, None]).all()
    assert (terms[raw[ids, :5]].sum((-1, -2)) > 0.99).all()
    membership = torch.zeros(L, 5, 4)
    q = a.query(a.norm(mid[0, ::2])).softmax(-1)
    strength = (full[0].sum(-1) * q).sum(-1)
    sizes = (terms[raw[ids, :5]].sum(-1) * q[ids, None]).sum(-1)
    membership[ids, :, 0] = sizes / strength[ids, None].clamp(min=1e-12)
    paths = []
    for j in range(-1, 3):
        tab = full.clone()
        if j >= 0:
            tab[0, ids] = (tab[0, ids] - terms[raw[ids, j]]).clamp(min=0.0)
        a.scan = lambda *args: (tab, init)
        try:
            paths.append(a(mid, init, first)[0])
        finally:
            del a.scan
    return finish(m, ev, paths, membership, raw, boundaries, clock, times[:, 0] >= 0)


@torch.no_grad()
def main():
    m, cfg = load()
    c = np.load(D / "craftax_metadata.npz")
    clock = c["clock"].astype(int)
    ix = np.load(D / "matched_times.npz")["rows"]
    study = []
    for i in np.where((ix[..., 0] >= 0).any(1))[0]:
        p = R / f"matched_{model_label}_{i}.npz"
        if not p.exists():
            item = (measure_new if NEW else measure_old)(m, cfg, int(i), ix[i], clock[i])
            with p.with_suffix(".part").open("wb") as f:
                np.savez_compressed(f, **item)
            p.with_suffix(".part").replace(p)
            note("world", i, "error", item["error"])
            gc.collect()
        study.append((i, dict(np.load(p))))
        if "smoke" in sys.argv:
            break
    if "smoke" not in sys.argv:
        x = np.zeros((len(ix), len(names), 2520, 2), np.float32)
        a = np.zeros((len(ix), 2520, 5, 4), np.float32)
        e = np.zeros(len(ix))
        for j, run in study:
            x[j], a[j], e[j] = run["lp"], run["weight"], run["error"]
        np.savez_compressed(D / f"matched_{model_label}.npz", lp=x, weights=a, deviation=e, names=names)
    assert not torch.cuda.is_initialized()


if __name__ == "__main__":
    main()
