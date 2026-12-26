"""Re-read a paid waking, edited in memory only. CPU for the 5000-update forecaster.
Each ablation edits just that life’s event, when already available, and leaves past stored beliefs as recorded.
"""

import sys
import os
import gc
import copy
import numpy as np
import torch
from cpu_mamba import R, D, load, NEW, E, note, TRAIN
from cross import prep, stacked, replay
from design import meta

assert NEW and E == 2


def assignments():
    s = meta()
    e, y = s["eps"], s["fatigue_period"]
    rng = np.random.default_rng(483)
    ties = []
    for p in np.unique(e):
        bins = {k: list(rng.permutation(np.flatnonzero((e == p) & (y == k)))) for k in np.unique(y)}
        while True:
            ks = sorted([k for k in rng.permutation(list(bins)) if len(bins[k]) > 1], key=lambda k: -len(bins[k]))
            if len(ks) < 2:
                break
            v = np.array([bins[k].pop() for k in ks[:2] for _ in range(2)])
            assert len(set(v)) == 4 and y[v[0]] == y[v[1]] and y[v[2]] == y[v[3]] and y[v[1]] != y[v[2]]
            ties.append(v)
    extra = np.setdiff1d(np.arange(144), np.concatenate(ties))
    return np.stack(ties), extra


def facts(m, cfg, i):
    # Keep the intact raw moment columns only while their counterfactual projections are formed.
    mod = m.belief.recollection
    original = mod.past
    last = []

    def record(st, *a, **kw):
        last[:] = [st]
        return original(st, *a, **kw)

    mod.past = record
    try:
        ev = prep(m, cfg, i)
    finally:
        del mod.past
    st = last[0]
    f = mod.fields[0]
    variants = {}
    for nm, fields in (("payment", ["came"]), ("surprise", ["surprised"]), ("both", ["came", "surprised"])):
        blind = copy.copy(st)
        blind.there = st.there.clone()
        blind.there[..., [list(f.moments).index(k) for k in fields]] = False
        p = mod.past(blind)
        variants[nm] = (p.key, p.what)
    ev["variants"] = variants
    return ev


def masks(ev, r):
    l = ev["mid"].size(1) // 2
    a = np.full(l, -7777)
    # r rows store a payment that arrives on the next observation.
    # The current corrected state at t predicts the reward of the transition t -> t+1.
    for x in r:
        assert x >= 0 and x < l and not ev["c"]["first"][0, x]
        a[x] = x - 1
    mark = np.nonzero(ev["c"]["first"][0].numpy())[0]
    for start, end in zip(mark, np.r_[mark[1:], l]):
        seen = r[(r >= start) & (r < end)]
        assert len(seen) <= 1
        if len(seen):
            a[seen[0] : end] = seen[0] - 1
    return a.astype(int)


def smooth(a, x, data, row, which, cut):
    return a.ask(
        x, data[0], data[1], row, torch.tensor([which + 8]), torch.full((1, x.shape[1]), cut, dtype=torch.bool)
    )


def actions(m, ev, r):
    a = m.belief.recollection
    mid = ev["mid"]
    x = mid[:, ::2]
    L = x.shape[1]
    when = masks(ev, r)
    key, what = ev["theta"]["key"], ev["theta"]["values"]
    pred = ["own", "remove", "before", "after", "payment", "surprise", "both"]
    alts = {k: [] for k in pred}
    trace = np.zeros((L, 5, 4), float)
    trace[:, 0] = np.nan
    for t in range(0, L, 64):
        end = min(t + 64, L)
        stop = t + 8
        born = torch.arange(stop)[None].masked_fill(torch.arange(stop)[None] < 8, -1)
        usual = key[:, :stop], what[:, :stop]
        starts = np.r_[t, t + 1 + np.flatnonzero(when[t:end][:-1] != when[t:end][1:]), end]
        for s, e in zip(starts, starts[1:]):
            s, e = int(s), int(e)
            target = when[s]
            a.tally = []
            y = smooth(a, x[:, s:e], usual, born, s, t == 0)
            w = a.tally[0][-1][0]
            a.tally = None
            # null, attention at previous event, its neighbors and normalized entropy
            trace[s:e, 0] = (1 - w.sum(-1)).numpy()
            trace[s:e, 4] = (-(w * w.clamp_min(1.0e-12).log()).sum(-1)).numpy()
            alts["own"].append(y)
            for name, delta in [("remove", 0), ("before", -1), ("after", 1)]:
                j = int(target + delta + 8)
                if 8 <= j < stop and 0 <= target < t:
                    b = born.clone()
                    b[0, j] = -1
                    trace[s:e, 1 + {"remove": 0, "before": 1, "after": 2}[name]] = w[..., j].numpy()
                    alts[name].append(smooth(a, x[:, s:e], usual, b, s, False))
                else:
                    alts[name].append(y)
            for name, change in ev["variants"].items():
                if 0 <= target < t:
                    j = int(target + 8)
                    kv = [v.clone() for v in usual]
                    for v, h in zip(kv, change):
                        v[:, j] = h[:, j]
                    alts[name].append(smooth(a, x[:, s:e], kv, born, s, False))
                else:
                    alts[name].append(y)
    score = {}
    endpoints = np.r_[np.flatnonzero(ev["c"]["first"][0].numpy()), L]

    prefix = {}

    def segment(z, states=None):
        run = []
        for i in range(3, 6):
            mx = m.belief.mixers[i]
            start = mx.initial(1, "cpu") if states is None else states[i - 3]
            ys = []
            for j in range(0, z.shape[1], 512):
                v, start = mx(m.belief.norms[i](z[:, j : j + 512]), start)
                ys.append(v)
            z = z + torch.cat(ys, 1)
            run.append(start)
        return m.belief.final_norm(z), run

    def evaluate(z, isolated):
        if not isolated:
            return m.belief.final_norm(stacked(m.belief, ev, z, 3, 6))
        predictions = []
        for begin, end in zip(endpoints, endpoints[1:]):
            # Branch at the first attention block where the event is actually available.
            first_applied = np.flatnonzero(
                (when[begin:end] >= 0) & (when[begin:end] < np.arange(begin, end) // 64 * 64)
            )
            cut = begin + first_applied[0] if len(first_applied) else end
            u = z[:, begin * 2 : cut * 2]
            if begin not in prefix:
                before, states = segment(u)
                prefix[begin] = u.clone(), before, states
            old, before, states = prefix[begin]
            assert torch.equal(u, old)
            predictions.append(before)
            if cut < end:
                predictions.append(segment(z[:, cut * 2 : end * 2], states)[0])
        return torch.cat(predictions, 1)

    original = {}
    factual = torch.cat(alts["own"], 1)
    for name, p in alts.items():
        z = torch.stack([x + torch.cat(p, 1), mid[:, 1::2]], 2).flatten(1, 2)
        untreated = torch.tensor(when < 0)
        torch.testing.assert_close(z[:, ::2][:, untreated], (x + factual)[:, untreated], atol=0, rtol=0)
        if "smoke" in sys.argv and name in ("own", "remove"):
            original[name] = evaluate(z, False)
        y = evaluate(z, True)
        if name == "own":
            ref = y[:, ::2]
        else:
            torch.testing.assert_close(y[:, ::2][:, untreated], ref[:, untreated], atol=0, rtol=0)
        pred = y[0, 1::2]
        # A reset frame has no previous action. The first clause below keeps the reward-aligned incoming percept.
        ok = ~ev["c"]["first"][0]
        u = ev["c"]["reward"][0][ok]
        h = m.outcome.features(torch.cat([torch.zeros_like(pred[:1]), pred[:-1]], 0)[ok], None)
        lp = torch.stack([m.outcome.reward_logp(h, u), m.outcome.reward_logp(h, u + 1.0)], -1)
        score[name] = lp.numpy()
    if original:
        d0 = (original["own"] - original["remove"]).abs()
        for j, (start, end) in enumerate(zip(endpoints, endpoints[1:])):
            qv = d0[:, 2 * start : 2 * end : 2][:, untreated[start:end]]
            note("before treatment, packed residual", j, len(qv[0]), qv.max().item() if qv.numel() else None)
    cmp = trace[:-1][(~ev["c"]["first"][0, 1:]).numpy()]
    assert cmp.shape == (2520, 5, 4)
    assert np.abs(score["own"][:, 0] - ev["base"][:, 0]).mean() < 0.0002
    return score, cmp


@torch.no_grad()
def main():
    q = np.load(D / "waking.npz")
    z = np.load(D / "craftax_metadata.npz")
    first = q["first"]
    times = z["clock"].astype(int)
    active = q["available"]
    had = q["had"]
    origin = q["life0"]
    assert (times[first] > origin[first]).all()
    groups, others = assignments()
    np.savez_compressed(D / "fatigue_groups.npz", groups=groups, extras=others)
    opts = [*groups, *np.split(others, len(others))] if len(others) else list(groups)
    m, cfg = load()
    note("groups", len(groups), "unmatched", len(others), groups[0])
    trial = "smoke" in sys.argv
    # First replay a single, event-rich world and test the exact same store passed in.
    if trial:
        opts = [np.array([int((active & q["woke"]).sum(1).argmax())])]
    if "check" in sys.argv:
        opts = [np.array([groups[8, -1]])]
        trial = True
    for group in opts:
        files = [R / f"fork_{i}.npz" for i in group]
        if not trial and all(f.exists() for f in files):
            continue
        evs = [facts(m, cfg, int(i)) for i in group]
        for lane, (i, v, f) in enumerate(zip(group, evs, files)):
            if f.exists() and not trial:
                continue
            a, t = actions(m, v, times[i, first[i]] + 1)
            assert np.abs(a["own"][~had[i]] - a["remove"][~had[i]]).max() < 0.0001
            cut = np.flatnonzero(q["woke"][i] & had[i] & active[i])
            if len(group) == 4:
                x, y = [replay(m, v, evs[lane ^ d]["theta"], "foreign")[:, 0] for d in (1, 2)]
            else:
                x = y = np.full(2520, np.nan, dtype=np.float32)
            if not trial:
                with f.with_suffix(".part").open("wb") as fp:
                    np.savez_compressed(fp, **a, trace=t, matched=x, different=y)
                f.with_suffix(".part").replace(f)
            note("events", i, len(cut), "max", np.max(np.abs(a["own"][:, 0] - a["remove"][:, 0])))
        del evs
        gc.collect()
    if not trial:
        allx = [dict(np.load(R / f"fork_{j}.npz")) for j in range(144)]
        np.savez_compressed(D / "events.npz", **{k: np.stack([w[k] for w in allx]) for k in allx[0]})
    assert not torch.cuda.is_initialized()


if __name__ == "__main__":
    main()
