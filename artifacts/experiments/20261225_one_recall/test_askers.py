"""The askers on trial, before they read anything: a made-up world whose answers are known.

    PYTHONPATH=../20261225_recall_panel:. ../../../.venv/bin/python -P -m pytest -q -c /dev/null --rootdir . -p no:cacheprovider test_askers.py
"""
import functools

import numpy as np
import pytest
import torch

import askers as A
import gather as G

DEV, PLACES = "cuda", np.array([[12, 12], [12, 48], [32, 30], [50, 14], [50, 50]])
RES = [(k, s) for k, s in list(A.THINGS.values())[:5]]                    # one thing at each place: water, tree, stone, coal, iron


@functools.cache
def made(seed, T=2600, sight=.15, blind=False, mined=False):
    """A walker sent from place to place by whatever it needs, which it feels. A need is met on arrival. The light comes and goes; a third of the ground changes once."""
    r = np.random.default_rng(seed)
    old = r.choice([2, 7, 13], size=(64, 64))
    new = np.where(r.random((64, 64)) < .33, r.choice([2, 7, 13], size=(64, 64)), old)
    for (y, x), (k, _) in zip(PLACES, RES):
        old[y, x + 1] = new[y, x + 1] = k
    if mined:                                                            # a second piece of coal by the first place, gone in the second half
        old[PLACES[0][0], PLACES[0][1] - 1] = 8
    pos, want, met = [np.array([30, 30])], [int(r.integers(5))], np.zeros(T, bool)
    for t in range(1, T):
        d = PLACES[want[-1]] - pos[-1]
        if (d == 0).all():
            met[t] = True                                                # (it arrives with this moment)
            want.append(int(r.choice([i for i in range(5) if i != want[-1]])))
            pos.append(pos[-1])
            continue
        a = int(abs(d[1]) > abs(d[0]))
        step = np.zeros(2, int)
        step[a] = np.sign(d[a])
        want.append(want[-1]), pos.append(pos[-1] + step)
    pos, want = np.array(pos), np.array(want)
    i = np.stack(np.divmod(np.arange(63), 9), 1) - (3, 4)
    at = pos[:, None] + i
    kind = np.where((np.arange(T) > T // 2)[:, None], new[at[..., 0], at[..., 1]], old[at[..., 0], at[..., 1]])
    state = np.zeros((T, 21))
    for t in np.flatnonzero(met):
        state[t:, RES[want[t - 1]][1]] += 1
    light = (np.sin(np.arange(T) / 90) + 1) / 2
    code = np.random.default_rng(0).normal(size=(20, 16))
    dark = np.random.default_rng(1).normal(size=16) * 2
    look = code[kind] + (1 - light)[:, None, None] * dark + sight * r.normal(size=(T, 63, 16))
    f, g = torch.tensor, torch.from_numpy(G.SP.grid(pos.astype(float)))
    gain = met.astype(float)
    after = np.full((T, 25), np.nan)
    c = np.r_[0, np.cumsum(gain)]
    after[:-8] = 0
    after[:-8, 0] = c[9:] - c[1:-8]
    felt = np.eye(5)[want] @ np.random.default_rng(2).normal(size=(5, 32))
    noise = lambda n: f(r.normal(size=(T, n))).half()
    return dict(sight=noise(63 * 16).view(T, 63, 16) if blind else f(look).half(), felt=noise(32) if blind else f(felt + .1 * r.normal(size=felt.shape)).half(), belief=noise(64), inner=noise(64),
                glow=f(np.stack([light, 1 - light, light ** 2], 1) + .02 * r.normal(size=(T, 3))).half(), command=f(np.r_[r.integers(0, 5, T - 1), -1]), xy=f(pos).float(),
                kind=f(kind.astype(np.int8)), view=G.SP.view(g).clone(), point=G.SP.point(g)[:, :63].clone(), state=f(state).float(), hidden=f((np.arange(T)[:, None] > np.sort(r.integers(0, T, 12))).astype(float)).float(), after=f(after).float(),
                light=f(light).float(), heading=torch.zeros(T), gain=f(gain).float(), end=torch.full((T,), T - 1), name=str(seed), asks=torch.zeros(T, 8), held=torch.zeros(T, 8))


@functools.cache
def tools(blind=False):
    return A.Tools("craftax", [made(s, blind=blind) for s in (100, 101, 102)])


def ask(asker, mixes, seeds=(0, 1, 2), blind=False):
    out = {}
    for s in seeds:
        got = getattr(A, asker)(A.Past(made(s, blind=blind), tools(blind), "craftax"), tools(blind), torch.tensor(mixes), torch.Generator(DEV).manual_seed(s))
        for r, d in got.items():
            for m, v in d.items():
                out.setdefault(r, {}).setdefault(m, []).append(v.cpu())
    return {r: {m: float(torch.stack(v).sum(0)[0] / torch.stack(v).sum(0)[1].clamp(min=1)) for m, v in d.items()} for r, d in out.items()}


def test_the_world_finds_what_stands_there():
    still, late = (1000., 0., 0., 0.), (1000., 0., 0., 10.)
    out = ask("world", [still, late, (300., 0., 30., 1.)])
    assert out["what"]["the newest sighting"] > .97 and out["what"][late] > .97          # nothing changes unseen here but once,
    assert out["revised"]["the newest sighting"] == 1 and out["revised"][late] > .95     # and what was seen since is known
    assert out["revised"][still] < .8                                    # without recency, old sightings outvote the new
    assert out["look"][300., 0., 30., 1.] > out["look"][late] + .02 and out["look"]["the best sighting there is"] >= out["look"]["the newest sighting"]      # the light then helps say how it looks now
    assert out["surprise"]["how long ago"] > .5


def test_the_motor_finds_what_it_wants_by_its_look_or_by_the_need():
    look, need, both, close = (100., 0., 0., 0., 0., 0.), (0., 0., 30., 0., 0., 0.), (100., 0., 30., 0., 0., 0.), (100., 0., 0., 0., 100., 0.)
    out = ask("motor", [look, need, both, close])
    assert out["found"][look] > .95 and out["found"]["chance"] < .1 and out["right"][look] > .95
    assert out["found, met before"][need] > .95 and out["found"][need] < 1
    assert out["nearest"][look] > .95                                    # (one of each kind: the only one is the nearest)


def test_a_thing_is_imagined_in_daylight():
    x, day = made(0, sight=8.), made(0, sight=.8)                         # nights so noisy that some piece of ground always resembles a tree
    x = {**x, "sight": torch.where((x["light"] > .75)[:, None, None], day["sight"], x["sight"])}
    p = A.Past(x, tools(), "craftax")
    out = A.motor(p, tools(), torch.tensor([(100., 0., 0., 0., 0., 0.), (100., 0., 0., 100., 0., 0.)]), torch.Generator(DEV).manual_seed(0))
    share = lambda m: float(out["right"][m][0] / out["right"][m][1])
    assert share((100., 0., 0., 100., 0., 0.)) > share((100., 0., 0., 0., 0., 0.)) + .15


def test_what_is_gone_is_found_out_by_asking_again():
    m = (100., 0., 0., 0., 0., 0.)
    got = {}
    for s in (0, 1, 2):
        out = A.motor(A.Past(made(s, mined=True), tools(), "craftax"), tools(), torch.tensor([m]), torch.Generator(DEV).manual_seed(s))
        for k in (m, f"{m}, asked again x10.0"):
            got.setdefault(k, []).append(out["found"][k].cpu())
    once, twice = (float(torch.stack(v).sum(0)[0] / torch.stack(v).sum(0)[1]) for v in got.values())
    assert twice > .97 and once < twice - .03, (once, twice)


def test_how_long_is_told_by_place_and_need_together():
    place, need, both, by_look = (100., 0., 0., 0., 0.), (0., 0., 30., 0., 0.), (100., 0., 30., 0., 0.), (0., 30., 0., 0., 0.)
    out = ask("moment", [place, need, both, by_look, (0., 0., 0., 30., 0.)])
    assert out["wait"][both] > .87 and out["wait"][both] > max(out["wait"][place], out["wait"][need]) + .12      # (some ways were never walked before)
    assert abs(out["wait"][0., 0., 0., 30., 0.] - .5) < .06              # a belief that knows nothing tells nothing,
    assert out["wait, with the belief"][(*both, 1.)] > out["wait"]["the belief itself"] + .15           # and what is recalled adds to it
    assert out["use"][place] > .93 and out["use"][need] > .93 and out["use"]["chance"] < .4


def test_codes_that_know_nothing_find_nothing():
    out = ask("motor", [(100., 0., 0., 0., 0., 0.)], blind=True)
    assert abs(out["found"][100., 0., 0., 0., 0., 0.] - out["found"]["chance"]) < .06
    out = ask("world", [(0., 0., 0., 0.)], blind=True)                   # no part given: the average of everything
    assert abs(out["look"][0., 0., 0., 0.]) < .02


def test_nothing_comes_from_later(monkeypatch):
    whole = made(5)
    cut = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in whole.items()}
    late = 1500
    for k in ("sight", "felt", "belief", "glow"):
        cut[k][late:] = torch.randn_like(cut[k][late:].float()).half()
    cut["kind"][late:] = 9                                               # (and the map as last seen)
    monkeypatch.setattr(A, "moments", lambda p, every, start=128: torch.arange(140, late - A.CAP - 1, 37, device=DEV))
    for asker, m in (("world", (300., 3., 3., 1.)), ("motor", (30., 10., 10., 3., 3., .3)), ("moment", (30., 3., 3., 3., .3))):
        a, b = (getattr(A, asker)(A.Past(x, tools(), "craftax"), tools(), torch.tensor([m]), torch.Generator(DEV).manual_seed(0)) for x in (whole, cut))
        key = tuple(torch.tensor(m).tolist())
        for r in a:
            if key in a[r] and r != "use":
                assert torch.allclose(a[r][key], b[r][key], rtol=1e-4), (asker, r)


def test_order_and_recall_by_hand():
    g = torch.Generator(DEV).manual_seed(0)
    a, b, c = torch.randint(0, 5, (30,), device=DEV, generator=g).float(), torch.randn(30, device=DEV, generator=g).round(decimals=1), torch.randint(0, 3, (30,), device=DEV, generator=g)
    n = s = 0
    for i in range(30):
        for j in range(i + 1, 30):
            if a[i] != a[j] and c[i] == c[j]:
                n, s = n + 1, s + (.5 if b[i] == b[j] else float((a[i] > a[j]) == (b[i] > b[j])))
    assert A.order(b, a, c).tolist() == [s, n]
    ok = torch.tensor([[True, True, False]], device=DEV)
    share, strength = A.recall([torch.tensor([[1., 0., 9.]], device=DEV), torch.tensor([[0., 1., 9.]], device=DEV)], [2., 1.], ok)
    e = np.exp([2., 1.])
    assert np.allclose(share.cpu(), [[*(e / e.sum()), 0]]) and np.isclose(float(strength), np.log(e.sum()))
