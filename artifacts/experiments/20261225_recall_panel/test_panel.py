"""The instrument on trial, before it reads anything: made-up worlds whose answers are known.

    PYTHONPATH=../../.. python -P -m pytest -q -c /dev/null --rootdir . -p no:cacheprovider test_panel.py
"""
import numpy as np
import pytest
import torch

import gather as G
import panel as P

DEV = "cuda"


def world(seed, T=1500, belief="noise", sight=.1):
    """A walker on a 40 x 40 map of five kinds of ground, seen from above. belief: noise; clock (drifts with time and knows nothing else); event (every truth)."""
    r = np.random.default_rng(seed)
    ground, pos, goal = r.integers(1, 6, (60, 60)), [np.array([20., 20.])], None
    for _ in range(T - 1):                                               # from place to place, some of them again and again
        if goal is None or (pos[-1] == goal).all():
            goal = np.array([(5, 5), (35, 8), (20, 30), (8, 34), (33, 33)][r.integers(5)], float)
        d = goal - pos[-1]
        a = int(abs(d[1]) > abs(d[0])) if r.random() < .9 else int(d[1] != 0)
        step = np.zeros(2)
        step[a if d[a] else 1 - a] = np.sign(d[a if d[a] else 1 - a])
        pos.append(pos[-1] + step)
    pos = np.array(pos)
    cells = np.stack(np.divmod(np.arange(63), 9), 1) - (3, 4)
    kind = ground[tuple((pos[:, None] + cells + 10).astype(int).transpose(2, 0, 1))]
    drift = lambda n, slow: np.cumsum(r.normal(size=(T, n)), 0) / slow
    state = np.sin(drift(8, 20.))
    hidden = (np.arange(T)[:, None] > np.sort(r.integers(0, T, 12))).astype(float)
    code = np.random.default_rng(0).normal(size=(6, 16))
    after = np.full((T, 5), np.nan)
    reached = np.array([(pos[i:i + 9] == 20).all(1).any() for i in range(T - 8)], float)              # something good: the middle of the map
    after[:-8] = np.concatenate([reached[:, None], pos[8:] - pos[:-8], np.zeros((T - 8, 2))], 1)
    b = {"noise": r.normal(size=(T, 64)), "clock": drift(64, 5.),
         "event": np.concatenate([np.concatenate([f(2 * np.pi * pos / w) for w in (7., 11., 19., 31., 53.) for f in (np.sin, np.cos)], 1), 2 * state, 2 * hidden], 1)}[belief]
    f, soft = torch.tensor, lambda z: torch.tensor(z).float().softmax(-1)
    g = torch.from_numpy(G.SP.grid(pos))
    return dict(sight=f(code[kind] + sight * r.normal(size=(T, 63, 16))).half(), felt=f(state + .1 * r.normal(size=state.shape)).half(), belief=f(b).half(), inner=f(b).half(), asks=soft(state), held=soft(state),
                command=f(np.r_[r.integers(0, 5, T - 1), -1]), xy=f(pos).float(), kind=f(kind.astype(np.int8)), view=G.SP.view(g).clone(), point=G.SP.point(g)[:, :63].clone(),
                state=f(state).float(), hidden=f(hidden).float(), after=f(after).float(), light=torch.ones(T), heading=torch.zeros(T), name=str(seed))


def panel(belief, n=6, mixes=False, **k):
    pasts = [world(s, belief=belief, **k) for s in range(n)]
    stats = P.Stats(pasts)
    views = P.Views(pasts, stats, "craftax") if mixes else None
    mixes = P.Mixes(pasts[:n // 2], stats, views, "craftax", "aligned", every=1) if mixes else None
    rows = [P.ask(x, stats, "craftax", "aligned", i, pasts[(i + 1) % n], views, mixes) for i, x in enumerate(pasts) if mixes is None or i >= n // 2]
    return {k: torch.cat([r[k] for r in rows]).float() for k in rows[0]} | ({"weights": mixes.w} if mixes else {})


PART = {k: i for i, k in enumerate(P.COLUMNS)}
had = lambda out: (out["cover"] >= P.SAME, out["nearest"] <= P.NEAR)
mean = lambda x: x.nanmean(0).tolist()


def test_truth_as_the_cue_reaches_the_ceiling():
    out = panel("noise", 3)
    for k in P.PARTS[:5]:
        i = PART[k]
        assert torch.allclose(out[f"true {k}"][:, i], out["ceiling"][:, i], atol=.2), k


def test_planted_returns_are_found():
    out = panel("noise")
    seen, been = had(out)
    assert seen.float().mean() > .5
    assert out["place"][been][:, PART["place"]].mean() > 99 and out["place"][been, PART["same place"]].mean() > 99
    here = out["true place"][:, PART["place"]] >= out["ceiling"][:, PART["place"]] - 1e-3
    same = here & (out["true place"][:, PART["same place"]] > 0) & (out["true things|cover"] > .99)
    assert same.sum() > 50 and out["sight"][same, PART["same things"]].mean() > 97    # the very same view again: recognised. (From a few steps aside, cell by cell can't:)
    assert out["sight"][seen & ~same, PART["same things"]].mean() < 40
    assert out["felt"][:, PART["state"]].mean() > 95


def test_a_code_that_knows_nothing_scores_fifty():
    out = panel("noise")
    assert all(abs(v - 50) < 2.5 for v in mean(out["belief"])[:6]), mean(out["belief"])
    assert all(abs(v - 50) < 1e-3 for v in mean(out["random"])[:6])
    assert abs(out["belief"][:, PART["same things"]].mean() - out["random"][:, PART["same things"]].mean()) < 1.5          # and hits as often as chance does


def test_a_clock_is_unmasked_by_moments_of_the_same_age():
    out = panel("clock", 10)
    b, ages = out["belief"][:, PART["state"]].mean(), out["belief|ages"][:, PART["state"]].mean()
    assert b > 60 and out["belief"][:, PART["hidden"]].mean() > 80       # it seems to recall the situation,
    assert abs(b - ages) < 3, (b, ages)                                  # and any moment of that age would do
    f, fages = out["felt"][:, PART["state"]].mean(), out["felt|ages"][:, PART["state"]].mean()
    assert f > 95 and f - fages > 8                                      # (a code that knows the situation passes the same test)


def test_an_event_code_brings_everything_back():
    out = panel("event")
    b = dict(zip(P.PARTS, mean(out["belief"])))
    assert min(b[k] for k in ("things", "place", "state", "hidden")) > 75, b


def test_another_world_s_past_cannot_know_this_place():
    out = panel("noise", 4)
    assert out["sight|elsewhere"][:, PART["things"]].isnan().all() and out["sight|elsewhere"][:, PART["place"]].isnan().all()
    assert out["place"][:, PART["path"]].nanmean() > 55
    here = out["follows"][:, 0] == 1                                     # what followed at a place, follows there again
    lift = lambda c: float(out[c][here, PART["good"]].nanmean() - out[c][~here, PART["good"]].nanmean())
    assert lift("place") > .3 and abs(lift("place|dealt")) < .05 and abs(lift("sight|elsewhere")) < .1 and abs(lift("random")) < .05


def test_only_other_visits_count():
    x = {k: v.to(DEV) if torch.is_tensor(v) else v for k, v in world(3).items()}
    x["kind"] = x["kind"].long()
    t = torch.arange(200, 1400, 97, device=DEV)
    things, place = 1 - P.cover(x, t), torch.cdist(x["xy"][t], x["xy"])
    ok = P.allowed(t, things, place).cpu().numpy()
    xy = x["xy"].cpu().numpy()
    for q, now in enumerate(t.tolist()):
        for s in range(0, 1500, 7):
            away = any((abs(xy[u] - xy[now]) > (6, 8)).any() for u in range(s, now)) if s < now else False      # out of sight of here at some moment since
            assert ok[q, s] == (s <= now - P.LAG and away), (now, s)


def test_cover_is_what_two_views_share():
    x = {k: v.to(DEV) if torch.is_tensor(v) else v for k, v in world(5).items()}
    x["kind"] = x["kind"].long()
    x["kind"][400:, 5] = 9                                               # the ground changes under one cell
    t = torch.tensor([50, 300, 700], device=DEV)
    c, xy, k = P.cover(x, t).cpu().numpy(), x["xy"].cpu().numpy(), x["kind"].cpu().numpy()
    at = lambda i, s: tuple(xy[s] + (i // 9 - 3, i % 9 - 4))
    for q, now in enumerate(t.tolist()):
        for s in range(0, 1500, 53):
            was = {at(i, s): k[s, i] for i in range(63)}
            assert abs(c[q, s] - np.mean([was.get(at(i, now)) == k[now, i] for i in range(63)])) < 1e-6


def test_cover_in_a_real_maze():
    x = G.load("maze", "trained", "monitor")[1]
    x = {k: v.to(DEV) if torch.is_tensor(v) else v for k, v in x.items()}
    x["kind"] = x["kind"].long()
    t = torch.arange(100, 1000, 90, device=DEV)
    c = P.cover(x, t)
    assert (c[torch.arange(len(t)), t] > .99).all()                      # a view covers itself
    near = torch.cdist(x["xy"][t], x["xy"]) < .3
    turn = (x["heading"][t][:, None] - x["heading"] + np.pi) % (2 * np.pi) - np.pi
    assert c[near & (turn.abs() < .1)].mean() > .9 and c[near & (turn.abs() > 2.)].mean() < .02          # the same place, looking the same way, and the other way


def test_closeness_counts_the_farther_ones():
    r = torch.Generator(DEV).manual_seed(0)
    d = torch.randint(0, 9, (5, 60), device=DEV, generator=r).float()
    ok = torch.rand(5, 60, device=DEV, generator=r) > .3
    c = P.Rank(d, ok)(d)
    for q in range(5):
        for s in range(60):
            o = d[q][ok[q]]
            assert abs(c[q, s] - 100 * ((o > d[q, s]).float().mean() + .5 * (o == d[q, s]).float().mean())) < 1e-3


def test_nothing_comes_from_later():
    x, stats = world(7), P.Stats([world(7), world(8)])
    a = P.ask(x, stats, "craftax", "aligned", 0)
    y = {k: v.clone() if torch.is_tensor(v) else v for k, v in x.items()}
    for k in ("sight", "belief", "felt", "inner"):
        y[k][1000:] = 0
    b = P.ask(y, stats, "craftax", "aligned", 0)
    early = a["t"] < 1000
    for c in ("sight", "belief", "sight+felt+rough+belief"):
        assert (a[c + "|index"] <= a["t"] - P.LAG).all() and torch.equal(a[c + "|index"][early], b[c + "|index"][early]), c


def test_rare_things_are_weighed_by_the_past_alone():
    x = {k: v.to(DEV) if torch.is_tensor(v) else v for k, v in world(7).items()}
    x["kind"] = x["kind"].long()
    c, t = P.codes(x, P.Stats([world(7)]))["cells"], torch.tensor([300, 900], device=DEV)
    w = P.rarity(c[t], c, t)
    later = c.clone()
    later[900 - P.LAG + 1:] = c[5]
    assert torch.allclose(P.rarity(c[t], later, t), w, atol=1e-5) and torch.allclose(w.mean(1), torch.ones(2, device=DEV))


def test_a_window_is_all_that_is_given():
    g = torch.Generator(DEV).manual_seed(0)
    for size in (1, 3, 5):
        m = P.window(50, 7, size, g).view(50, 7, 9)
        assert (m.sum((1, 2)) == size ** 2).all() and ((m.sum(1) > 0).sum(1) == size).all()
    c = torch.nn.functional.normalize(torch.randn(6, 63, 16, device=DEV, generator=g), dim=2)
    only = P.window(6, 7, 3, g)
    hidden = torch.where(only[..., None] > 0, c, torch.randn_like(c))
    for form in ("aligned", "anywhere", "displaced"):
        assert torch.allclose(P.sights(c, c, None, form, only), P.sights(hidden, c, None, form, only), atol=1e-2), form


def test_following_forward_and_rivals():
    x = world(11)
    out = P.ask(x, P.Stats([x, world(12)]), "craftax", "aligned", 0)
    place = out["true place|ahead"][:, :, 1]
    assert place[:, 0].mean() > 99 and place[:, 0].mean() > place[:, 4].nanmean() > place[:, 6].nanmean()
    r = out["rivals"][~out["rivals"][:, 0].isnan()]
    assert (r[:, 0] >= 1).all() and r[:, 0].max() > 3 and r[:, 1][r[:, 0] == 1].isnan().all()
    t, i = out["t"], out["true things|index"]
    k = ~out["rivals"][:, 4].isnan() & (out["true things|cover"] > .99)
    assert k.sum() > 20 and out["rivals"][k, 4].mean() < out["rivals"][k, 6].mean()      # the most similar visit tells the way better than the past's average


def test_a_mix_learns_which_parts_count():
    out = panel("clock", 8, mixes=True)                                  # fitted on four worlds, read on the other four
    close = lambda c, k: out[c][:, PART[k]].nanmean()
    for want, part in (("things", "sight*"), ("place", "rough"), ("state", "felt")):
        full = close(f"mix: {want}", want)
        alike = close("sight+felt+rough+command+belief", want)
        assert full - alike > .2 * (100 - alike) and full > close(part, want) - 3, (want, full, alike)      # better than all alike, as good as the best alone,
        assert full - close(f"mix: {want} without {part}", want) > 3 * max(full - close(f"mix: {want} without command", want), .3), want     # which it can't do without
        assert out["weights"][f"{want} without {part}"][P.MIXED.index(part)] == 0


def test_a_blend_is_what_it_says():
    ok, near = torch.rand(4, 50, device=DEV) > .2, {"a": torch.rand(4, 50, device=DEV)}
    score, t, out = torch.randn(4, 50, device=DEV), torch.arange(4, device=DEV), {}
    P.judge("one", score, ok, near, t, out, deal=False)
    P.judge("sharp", (1e4 * score).masked_fill(~ok, -torch.inf).softmax(1), ok, near, t, out, deal=False, blend=True)
    P.judge("flat", torch.ones_like(score), ok, near, t, out, deal=False, blend=True)
    assert torch.allclose(out["one"], out["sharp"]) and torch.allclose(out["flat"][:, 0], (near["a"] * ok).sum(1) / ok.sum(1))
