"""The two worlds' packages, whole: real games, small nets as they begin. One world at a time:

    NEW=1 ./run.sh craftax|maze -m pytest -q -c /dev/null --rootdir . -p no:cacheprovider test_arm.py
"""
import copy, json, math, os, pickle, subprocess, sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

import test_asking as TA
from saccade import asking as AS, data as D, model as M, motor as MO, train as TR, watch as WA
from saccade.motor import SP

HERE, DEV, MAZE = Path(__file__).resolve().parent, torch.device("cuda"), SP is not None
OLD = HERE.parent / "20261222_maze_3d" if MAZE else HERE.parents[2]
P, B, S = 8, 2, 64


def settle(m, st, c, cache):
    """As the trainer does before each chunk: what came of the last stored moments arrives with its first frame."""
    now = {n: torch.as_tensor(c[n][:, P - 1:P + 1], device=DEV) for n in ("reward", "terminated", "first", "valid")}
    m.denoiser.place.settle(st, now, 1, m.outcome.surprise(cache[:, -1], now["reward"][:, 1], now["terminated"][:, 1]))


@pytest.fixture(scope="module")
def cfg():
    c = TR.load_cfg()
    c["motor"]["entries"], c["motor"]["watches"], c["data"]["streams"] = 512, 1., B
    return c


@pytest.fixture(scope="module")
def eps(cfg):
    every = D.load_split(cfg)["train"]
    return [e for c in cfg["data"]["corpora"] for e in [e for e in every if e.store == c["store"]][:12]]


@pytest.fixture(scope="module")
def lived(cfg, eps):
    """Two streams through five chunks of the trainer's own pass, the reader off its zero gates: the model, a watcher, the store, and the last chunk with all that led to it."""
    torch.manual_seed(0)
    m = M.M0(cfg).to(DEV)
    if hasattr(TR, "set_location"):
        TR.set_location(m, cfg)
    g = torch.Generator(DEV).manual_seed(1)
    with torch.no_grad():
        for p in [*m.denoiser.parameters(), *m.belief.recollection.parameters()]:
            p.add_(torch.randn(p.shape, generator=g, device=DEV) * .03)
    w = MO.Watcher(m, cfg, DEV, 0)
    with torch.no_grad():
        for p in w.params:
            p.add_(torch.randn(p.shape, generator=g, device=DEV) * .03)
    f = m.denoiser.place.fields
    f.join(10 ** 9)
    s = WA.Lessons(eps, B, P, 3, None if MAZE else cfg["memory"]["sensor"], cfg["data"]["corpora"])
    longest = max(sum(eps[i].T + 1 for i in k) for k in D.worlds(eps))
    st = m.denoiser.place.store(B, longest + P + S, DEV, blank=P)
    state = m.belief.initial(B, DEV), torch.zeros(B, P + 1, 256, device=DEV), m.record.zero(B, DEV)
    for k in range(6):
        c = s.next(S)
        st.room(S, P)
        settle(m, st, c, state[1])
        f.watching, last = k < 5, k == 5
        if last:
            break
        with torch.no_grad():
            torch.manual_seed(k)
            _, *state = TR.p1_losses(m, c, *state[:2], cfg, np.zeros(B, bool), 0, state[2], st)
        st.t += S
    f.watching = False
    return dict(m=m, w=w, st=st, c=c, state=state)


def through(l, cfg, c=None, grad=False, store=None):
    """The last chunk through the trainer's pass, always with the same noise, on a copy of the store: -> the terms, the aside, the store."""
    st, a = (l["st"].clone() if store is None else store), []
    settle(l["m"], st, l["c"] if c is None else c, l["state"][1])
    with torch.set_grad_enabled(grad), torch.random.fork_rng(devices=[DEV]):
        torch.manual_seed(7)
        terms = TR.p1_losses(l["m"], l["c"] if c is None else c, *l["state"][:2], cfg, np.zeros(B, bool), 0, l["state"][2], st, aside=a)[0]
    return terms, a[0], st


def test_everything_else_begins_as_before(tmp_path):
    """The rest of the agent, and every random draw that follows, are those of the run it is compared with."""
    code = f"""
import sys, pickle, torch
from pathlib import Path
from saccade import train as TR, model as M
from saccade.predictive_eye import Controller
cfg = TR.load_cfg()
torch.manual_seed(1)
m = M.M0(cfg).to("cuda")
c = Controller(m, cfg, Path(sys.argv[1]), torch.device("cuda"), 1)
if len(sys.argv) > 3:
    from saccade.motor import Watcher
    Watcher(m, cfg, torch.device("cuda"), 1)
pickle.dump(dict(w={{k: v.cpu().numpy() for k, v in m.state_dict().items()}}, cpu=torch.get_rng_state().numpy(), cuda=torch.cuda.get_rng_state().numpy(),
                 head={{k: v.cpu().numpy() for k, v in c.published.state_dict().items()}}), open(sys.argv[2], "wb"))
"""
    got = []
    for n, path in enumerate((OLD, HERE / "arm" / ("maze" if MAZE else "craftax"))):
        (tmp_path / str(n)).mkdir()
        subprocess.run([sys.executable, "-P", "-W", "ignore", "-c", code, str(tmp_path / str(n)), str(tmp_path / f"{n}.pkl"), *(["new"] * n)], check=True,
                       env={**os.environ, "PYTHONPATH": str(path)})
        got.append(pickle.load(open(tmp_path / f"{n}.pkl", "rb")))
    old, new = got
    same = [k for k in old["w"] if not k.startswith(("denoiser.place.", "belief.association."))] + [k for k in old["w"] if k.startswith("denoiser.place.") and k.split(".")[2] in ("phi_v", "output", "read_in", "gate", "mix", "turn")]
    assert len(same) > 250 and all(np.array_equal(old["w"][k], new["w"][k], equal_nan=True) for k in same), [k for k in same if not np.array_equal(old["w"][k], new["w"][k], equal_nan=True)]
    assert all(np.array_equal(old["head"][k], new["head"][k]) for k in old["head"])
    assert np.array_equal(old["cpu"], new["cpu"]) and np.array_equal(old["cuda"], new["cuda"])


def test_the_same_games_in_the_same_order(cfg, eps):
    sensor = None if MAZE else cfg["memory"]["sensor"]
    a, b = D.Streams(eps, 4, P, 1, sensor, cfg["data"]["corpora"]), WA.Lessons(eps, 4, P, 1, sensor, cfg["data"]["corpora"])
    lessons = 0
    for k in range(20):
        x, y = a.next(S), b.next(S)
        if k == 9:                                                       # and on from a saved state
            kept = copy.deepcopy(b.state())
        for n in x:
            if MAZE and n in ("felt", "reward"):
                continue
            assert np.array_equal(x[n], y[n]), n
        if MAZE:
            assert np.array_equal(x["felt"][..., :3], y["felt"][..., :3])
        lessons += (y["teach"] < b.none).sum()
    assert lessons > 20 * S * 2
    c = WA.Lessons(eps, 4, P, 5, sensor, cfg["data"]["corpora"])
    c.load_state(kept)
    for _ in range(10):
        z = c.next(S)
    assert all(np.array_equal(y[n], z[n]) for n in y)


def test_what_it_watches(cfg, eps):
    """Craftax: the command to imitate is the one that was given, never a random one. Mazes: it is the teacher's for the thing now asked for, and a reward comes when that is touched."""
    s = WA.Lessons(eps, 4, P, 1, None if MAZE else cfg["memory"]["sensor"], cfg["data"]["corpora"])
    for _ in range(12):
        c = s.next(S)
        on = (c["teach"] < s.none) & c["valid"]
        if not MAZE:
            assert np.array_equal(c["teach"][on], c["action"][on]) and .3 < on[c["valid"]].mean() < 1
        for i in range(4):
            for u in np.unique(c["world"][i][c["valid"][i]]):
                v, at = s.visits.get(int(u)), c["world"][i] == u
                if v is None or not MAZE:
                    continue
                f, t = WA.facts()[s.eps[v["lives"][0]].key], c["ts"][i, at]
                goal = v["goal"][t]
                np.testing.assert_allclose(c["felt"][i, at, -3:], f["colours"].numpy()[goal])
                touched = f["touched"].numpy()
                for k in np.flatnonzero(c["reward"][i, at] > 0):
                    assert touched[t[k] - 1] >> v["goal"][t[k] - 1] & 1


def test_the_store_keeps_what_was_delivered(lived, cfg):
    l, c = lived, lived["c"]
    terms, a, st = through(l, cfg)
    place, new, t = l["m"].denoiser.place, slice(st.t, st.t + S), {k: torch.as_tensor(v, device=DEV) for k, v in c.items()}
    codes, there = st.split(place.fields, new)
    torch.testing.assert_close(st.look[:, new].float(), a["x"][0][:, P:, st.slots].float(), atol=2e-3, rtol=2e-3)
    torch.testing.assert_close(codes["light"].float(), a["x"][2][:, P:].float(), atol=2e-3, rtol=2e-3)
    torch.testing.assert_close(codes["belief"].float(), a["after"], atol=.01, rtol=.01)
    assert (codes["command"].argmax(-1) == t["prev_action"][:, P:] + 1).all()
    out, bins = l["m"].outcome, l["m"].outcome.bins                      # what surprised: what came, less what the belief before the next frame expected
    with torch.no_grad():
        p = out.reward(out.features(a["before"], None)).float().softmax(-1)
    came = F.one_hot(out.bin_of(t["reward"][:, P:]), bins) - p
    here = M.window(t["fixation"][:, P:])
    assert (st.at[:, new].long() == st.slot[here].long()).all()
    for b in range(B):                                                   # what came of a moment arrives with the next one of its life
        for j in range(P - 1, P + S - 1):
            row = st.t + j - P
            if not bool(t["valid"][b, j]):
                continue
            goes_on = not bool(t["first"][b, j + 1])
            assert bool(st.there[b, row, 5]) == goes_on
            if goes_on:
                a0 = sum(list(place.fields.moments.values())[:5])
                assert abs(float(st.codes[b, row, a0]) - float(M.SYMLOG(t["reward"][b, j + 1]))) < 1e-3 and float(st.codes[b, row, a0 + 1]) == float(t["terminated"][b, j + 1])
                torch.testing.assert_close(st.codes[b, row, a0 + 2:a0 + 2 + bins].float(), came[b, j + 1 - P].float(), atol=6e-3, rtol=6e-3)
            assert bool(st.there[b, row, 6]) == goes_on
    assert not st.there[:, st.t + S - 1, 5:7].any()                      # (nobody knows yet)
    keep = st.key[:, :st.t + S].clone(), st.kin[:, :st.t + S].clone()
    st.key.zero_(), st.kin.zero_()
    st.rekey(place.fields, st.t + S)                                     # the key is made again from the codes
    torch.testing.assert_close(st.key[:, new], keep[0][:, new], atol=.012, rtol=0), torch.testing.assert_close(st.kin[:, new], keep[1][:, new], atol=.012, rtol=0)
    z = place.store(B, st.world.shape[1], DEV, blank=P)
    st.t += S
    s = {k: v.clone() for k, v in st.state(P).items()}
    assert not {"key", "kin"} & s.keys()
    z.load(s)
    z.rekey(place.fields, z.t)
    torch.testing.assert_close(z.kin[:, z.t - S:z.t], keep[1][:, new], atol=.012, rtol=0)


def test_the_worlds_asking_is_the_formula(lived, cfg):
    """One read of the trainer's pass, question by question, against the plainest form (test_asking.plain)."""
    place = lived["m"].denoiser.place
    place.tally, take = [], AS.Recall.forward
    kept = []

    def forward(ctx, *a):
        out = take(ctx, *a)
        kept.append(([z.detach().clone() if torch.is_tensor(z) else z for z in a], [z.clone() for z in out]))
        return out
    AS.Recall.forward = staticmethod(forward)
    try:
        through(lived, cfg)
    finally:
        AS.Recall.forward = staticmethod(take)
        place.tally = None
    assert len(kept) == 4
    for a, (out, seen) in kept[::3]:
        y, count, fresh, none, lie, key, kin, val, src, where, spans, pair, quality, nt, length, *_ = a
        NS = len(y) // len(where)
        busy = torch.nonzero(spans[:, 1] > 3)[:, 0]
        pick = busy[torch.linspace(0, len(busy) - 1, 60, device=DEV).long()]
        assert len(busy) > 1000
        for i in pick.tolist():
            sp = spans.clone()[i:i + 1]
            f = i // NS
            one = lambda z: torch.cat([z.new_zeros(i % NS, *z.shape[1:]), z[i:i + 1]])
            o, s = TA.plain(one(y), one(count), one(fresh), one(none), one(lie), key, kin, val, src, where[f:f + 1], F.pad(sp, (0, 0, i % NS, 0)), pair, quality, place.fields.sizes(), NS)
            torch.testing.assert_close(out[i], o[-1], atol=2e-3, rtol=2e-3), torch.testing.assert_close(seen[i, :, :pair.shape[-1] + 2], s[-1][:, :pair.shape[-1] + 2], atol=5e-3, rtol=5e-3)
            row = src[sp[0, 0]:sp[0, 0] + sp[0, 1]].long() // NS
            assert (row < where[f] - 4).any() and (row <= where[f]).all()


def test_nothing_comes_from_later(lived, cfg):
    """The world and the motor at a frame don't change when later frames, rewards or commands do; nor does the motor with the command given at that very frame."""
    l, cut = lived, P + 40
    look = lambda c: (lambda t, a, st: (t, a, st))(*through(l, cfg, c))

    def out(c):
        """The denoiser's prediction of every frame and the motor's logits, on this chunk."""
        got = []
        hook = l["m"].denoiser.register_forward_hook(lambda m, i, o: got.append(o))
        try:
            terms, a, st = through(l, cfg, c)
            l["w"].dice.manual_seed(3)
            with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
                seen = MO.look_on(l["m"], cfg, a, st, l["w"].dice)
                torch.manual_seed(0)
                l["w"].dice.manual_seed(4)
                logits, first, _ = l["w"].motor(l["m"].denoiser.place.fields, st, seen, None, draw=l["w"].dice)
        finally:
            hook.remove()
        return got[0], logits, first, a["before"]
    base = out(l["c"])
    c = {k: v.copy() for k, v in l["c"].items()}
    c["action"][:, cut:] = (c["action"][:, cut:] + 1) % cfg["data"]["actions"]                              # the command given at frame `cut`, and all later
    c["prev_action"][:, cut + 1:] = np.where(c["first"][:, cut + 1:], -1, c["action"][:, cut:-1])
    c["frames"][:, cut + 1:] = 255 - c["frames"][:, cut + 1:]
    c["reward"][:, cut + 1:] = np.where(c["first"][:, cut + 1:], 0, .7)
    if MAZE:
        c["felt"][:, cut + 1:] = .5
    other = out(c)
    for x, y in zip(base[0], other[0]):
        assert (x[:, :cut + 1].float() - y[:, :cut + 1].float()).abs().max() < 2e-3 and (x[:, cut + 2:].float() - y[:, cut + 2:].float()).abs().max() > .01
    for x, y in zip(base[1:3], other[1:3]):
        assert (x[:, :cut - P + 1] - y[:, :cut - P + 1]).abs().max() < 5e-3 and (x[:, cut - P + 1:] - y[:, cut - P + 1:]).abs().max() > .01
    assert (base[3][:, cut - P + 1] - other[3][:, cut - P + 1]).abs().max() > .01           # (the command given at `cut` changes what is expected next ...
    c = {k: v.copy() for k, v in l["c"].items()}                         # ... its outcome doesn't)
    c["reward"][:, cut + 1:] += .9
    late = out(c)[3]
    assert (base[3][:, :cut - P + 2] - late[:, :cut - P + 2]).abs().max() == 0 and (base[3][:, cut - P + 2:] - late[:, cut - P + 2:]).abs().max() > 1e-3
    c = {k: v.copy() for k, v in l["c"].items()}                         # the first guess doesn't see where the eye looks at that frame
    c["fixation"][:, cut] = 9 - c["fixation"][:, cut] - 1
    if (c["fixation"][:, cut] != l["c"]["fixation"][:, cut]).any():
        assert (base[2][:, cut - P] - out(c)[2][:, cut - P]).abs().max() < 5e-3


def test_a_reward_doesnt_help_to_foresee_its_own_frame(lived, cfg):
    """What came of a moment is in its row, and arrives with the next frame. That frame is the one the world foresees: what its questions bring back must not tell; the
    questions of the frame after may."""
    l, t, place = lived, P + 40, lived["m"].denoiser.place
    assert l["c"]["valid"][:, t - 1:].all() and not l["c"]["first"][:, t].any()

    def told(c):
        place.tally = []
        try:
            through(l, cfg, c)
            return [seen.view(B, P + S, -1) for *_, seen in place.tally]
        finally:
            place.tally = None
    c = {k: v.copy() for k, v in l["c"].items()}
    c["reward"][:, t] += .9
    for x, y in zip(told(l["c"]), told(c), strict=True):
        d = (x - y).abs().amax((0, 2))
        assert d[:t + 1].max() == 0 and d[t + 1] > 1e-3, (float(d[:t].max()), float(d[t]), float(d[t + 1]))


def test_the_motors_memories(lived, cfg):
    """Its memories are its own world's and earlier; a spot is where it should be from the body; its key is the shared one; what it is told is the formula's answer."""
    l, (terms, a, st) = lived, through(lived, cfg)
    w, f = l["w"], l["m"].denoiser.place.fields
    mo = w.motor
    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
        w.dice.manual_seed(3)
        seen = MO.look_on(l["m"], cfg, a, st, w.dice)
        k, v, bulk = mo.remember(f, st, seen, draw=w.dice)
        lane, row, cell, ok = mo.drawn
        begin, _ = mo.present(f, seen)
        h = torch.randn(len(k), 2, mo.T, 256, device=DEV)
        there = torch.cat([f.there(), f.on.new_ones(5)])
        ask = mo.asks["2"]
        torch.nn.init.normal_(ask.question.lean.weight, std=.02), torch.nn.init.normal_(ask.question.fresh.weight, std=.02), torch.nn.init.normal_(ask.question.none.weight, std=.02)
        y, count, fresh, none = ask.question(h, there, begin)
        got = []
        plain = ask(h, there, begin, bulk, k, v, got)
    now, world = seen.row.flatten(), st.world
    assert ok.float().mean() > .5
    fr = torch.arange(len(k), device=DEV)[:, None].expand_as(row)
    assert (row[ok] < now[fr[ok]]).all() and (world[lane[fr[ok]], row[ok]] == world[lane[fr[ok]], now[fr[ok]]]).all()
    D_, T_, M_ = mo.D, f.T, f.M
    pick = torch.nonzero(ok)[::997]
    for i, e in pick.tolist():                                           # key and place, memory by memory, from the store
        b, r, s = int(lane[i]), int(row[i, e]), int(cell[i, e])
        torch.testing.assert_close(k[i, e + 1, :T_].float(), st.key[b, r, s].float(), atol=.02, rtol=0)
        torch.testing.assert_close(k[i, e + 1, T_:T_ + M_].float(), st.kin[b, r].float(), atol=.02, rtol=0)
        assert abs(float(k[i, e + 1, D_]) + float((now[i] - r).float().log())) < .03
        t = i % S + P
        if MAZE:
            g, p = l["c"]["position"][b, t].astype(np.float64), st.point[b, r, s, :3].double().cpu().numpy()
            fwd = g[8:11] / np.linalg.norm(g[8:11])
            d = p - g[12 + 4 * 81:15 + 4 * 81]
            side = np.array([-fwd[1], fwd[0], 0])                        # (the camera looks a little down)
            along, left = d @ fwd, side / np.linalg.norm(side) @ d
            x = np.array([along, left])
        else:
            spot, me = st.pos[b, r].float() + st.offset[s].float(), torch.as_tensor(l["c"]["position"][b, t], device=DEV)
            view = divmod(int(st.slots[s]), 9)
            x = (st.pos[b, r].cpu().numpy() + np.array(view) - (3, 4)) - l["c"]["position"][b, t]
        per = np.array(cfg["memory"]["asking"]["motor"]["periods"][:2])
        want = np.sin(2 * np.pi * x[:, None] / per).ravel() / 6 ** .5
        np.testing.assert_allclose(k[i, e + 1, T_ + M_:T_ + M_ + 4].float().cpu().numpy(), want, atol=.02)
    # what it is told: the plain formula, from the shares, the parts and the ages
    q, part = got[0].float(), ask.question.part
    for i in (0, len(k) // 2, len(k) - 1):
        kk, vv = k[i].float(), v[i].float()
        for j in (0, 5, 2 * mo.T * 4 - 1):
            half, tok, head = j // (mo.T * 4), j // 4 % mo.T, j % 4
            like = torch.zeros(len(kk), ask.question.P, device=DEV).index_add(1, part, kk[:, :D_] * y[i, half, tok, head])
            z = like @ count[i, half, tok, head] + kk[:, D_] * fresh[i, half, tok, head]
            z[0] = none[i, half, tok, head] + bulk[i]
            z[1:][~ok[i]] = -torch.inf
            want = z.softmax(0) @ vv
            told = F.scaled_dot_product_attention(q[None, None, i, j:j + 1].bfloat16(), k[i][None, None], v[i][None, None], scale=1.)[0, 0, 0].float()
            torch.testing.assert_close(told, want, atol=.06, rtol=.02)


def test_both_teach_the_key(lived, cfg):
    """The shared views get a gradient from the world and from the motor; the world gets nothing else from the motor."""
    l = lived
    w, m = l["w"], l["m"]
    m.zero_grad(set_to_none=True)
    terms, a, st = through(l, cfg, grad=True)
    terms["g1"].backward()
    assert all(p.grad.abs().sum() > 0 for p in w.views)
    others = {n: p.grad.clone() for n, p in m.named_parameters() if p.grad is not None and "fields.view" not in n}
    first = [p.grad.clone() for p in w.views]
    w.past = None
    w.begin(1.)
    for who in MO.ASKERS[:2]:                                            # (two streams, in one microbatch: nothing to compare with another)
        w.pulls[who].append(first)
    w.learn(a, st, np.arange(B))
    assert all(g.abs().sum() > 0 for g in w.grads[-len(w.views):]), [n for n, g in zip(f_names(m), w.grads[-len(w.views):]) if g.abs().sum() == 0]
    dead = [n for (n, _), g in zip(w.motor.named_parameters(), w.grads) if g.abs().sum() == 0]
    assert not dead, dead
    before = [p.detach().clone() for p in w.params]
    w.step(torch.optim.AdamW(m.parameters()))
    assert all(not torch.equal(p.grad, g) for p, g in zip(w.views, first)) and all(torch.equal(m.get_parameter(n).grad, g) for n, g in others.items())
    assert sum(not torch.equal(p, q) for p, q in zip(w.params, before)) == len(before)
    m.zero_grad(set_to_none=True)


f_names = lambda m: list(m.denoiser.place.fields.view)


def test_who_disturbs_whom():
    """Made-up gradients: three askers with known quarrels, under noise ten times larger. The reading finds the quarrels, and gives the noise nothing."""
    g = torch.Generator(DEV).manual_seed(0)
    r = lambda *s: torch.randn(s, device=DEV, generator=g, dtype=torch.float64)
    a, b, c, scale = r(8, 40), r(8, 40), r(8, 40), r(8, 40).abs() + .5
    b, c = 3 * b - 1.5 * a, c + a
    each = torch.stack([a, b, c])
    want, got = torch.einsum("aij,bij->ab", each / scale, each), torch.zeros(3, 3, device=DEV, dtype=torch.float64)
    for _ in range(4000):                                                # an update: two microbatches, each half of the gradient and its own noise, shared by all askers
        noise = 5 * r(2, 8, 40)
        got += MO.meeting([z / 2 + noise for z in each], scale) / 4000
    np.testing.assert_allclose(got.cpu().numpy(), want.cpu().numpy(), rtol=.1, atol=8)
    assert want[0, 1] < 0 < want[0, 2]


def test_mamba_asks_the_moments_of_its_world(lived, cfg):
    """Its question by question against the plainest form; what it may ask is its own world's, from before the chunk; empty questions blend the whole past, each over its span."""
    l, m = lived, lived["m"]
    rec, f, kept = m.belief.recollection, m.denoiser.place.fields, []
    st = l["st"].clone()
    settle(m, st, l["c"], l["state"][1])
    with torch.no_grad():
        past = rec.past(st)
        x = torch.randn(B, 2 * S, 256, device=DEV)
        fresh = torch.zeros(B, S, dtype=torch.bool, device=DEV)
        fresh[1, 40] = True                                              # (the second stream enters another world there)
        rec.tally = []
        out, after = rec(x, past, fresh)
        (y, count, recent, none, w), = rec.tally
        rec.tally = None
        codes, there = st.split(f, slice(0, st.t))
        whole, part = f.whole(codes, there), rec.question.part
        for b, t in ((0, 0), (0, 63), (1, 5), (1, 39), (1, 40), (1, 63)):
            rows = [r for r in range(st.t) if int(st.world[b, r]) == int(st.world[b, st.t - 1]) >= 0] if not (b == 1 and t >= 40) else []
            assert (after.born[b] >= 0).any() == (b == 0) and int(after.now[b]) == st.t + S
            for h in range(rec.question.H):
                if not rows:
                    assert w[b, t, h].abs().max() == 0
                    continue
                age = torch.tensor([math.log(max(st.t + t - r, 1)) for r in rows], device=DEV)
                k = f.moment({n: v[b, rows] for n, v in codes.items()}, {n: v[b, rows] for n, v in there.items()})
                like = torch.zeros(len(rows), rec.question.P, device=DEV).index_add(1, part, k * y[b, t, h])
                z = like @ count[b, t, h] - recent[b, t, h] * (age - age.min())
                p = torch.cat([none[b, t, h][None], z]).softmax(0)[1:]
                torch.testing.assert_close(w[b, t, h, rows], p, atol=1e-4, rtol=2e-3)
        (y, count, recent, none, w) = (z[0, 0] for z in (y, count, recent, none, w))
        new = M.Recollection(256, cfg, f).to(DEV)                        # as it begins: nothing asked, everything blended, four spans
        new.tally = []
        assert torch.equal(new(x, new.past(st))[0], x)                   # (and nothing said)
        y, count, recent, none, w = (z[0, 0] for z in new.tally[0])
        ages = (st.t - past.born[0]).float()[past.born[0] >= 0]
        mean = [float((w[h][past.born[0] >= 0] * ages).sum() / w[h].sum()) for h in range(4)]
        assert y.abs().max() == 0 and mean[0] > .8 * float(ages.mean()) and mean[0] > mean[1] > mean[2] > 2 * mean[3], (mean, float(ages.mean()))
    torch.testing.assert_close(past.what[0], rec.view(whole)[0], atol=1e-4, rtol=1e-3)


def test_the_eye_and_the_trainer_run_the_same_mamba(lived, cfg):
    """The look pass runs Mamba frame by frame in a compiled graph, with a past of constant size; the trainer, a chunk at once: the same beliefs, for the same looks."""
    l, m, c = lived, lived["m"], lived["c"]
    st = l["st"].clone()
    settle(m, st, c, l["state"][1])
    from saccade.gaze_rollout import LookHead, Rollout
    width = 2 * m.denoiser.W
    one = torch.ones((), device=DEV)
    roll = Rollout(m, LookHead(width, [48, 96]).to(DEV), torch.zeros(width, device=DEV), torch.ones(width, device=DEV), one * .125, one * 0, 32, True)
    data = {k: torch.as_tensor(v, device=DEV) for k, v in c.items() if k in ("frames", "prev_action", "first", "valid", "reward", "terminated", "action", "position", "world", "felt")}
    fix = c["fixation"][:, P:]
    u = (torch.as_tensor((fix[..., 0] - 1) * 7 + fix[..., 1] - 1, device=DEV, dtype=torch.float64) + .5) / len(M.CENTRES)

    class Audit:
        beliefs = []
        def before(self, t, carry, pred):
            self.beliefs.append(pred.clone())
        def after(self, *a):
            pass
    past = m.belief.recollection.past(st, st.world.shape[1])
    look, _ = roll(data, P, (*l["state"][0][:-1], past), l["state"][1], l["state"][2], u, cfg["shortcut"]["context_signal"], 5, Audit())
    assert torch.equal(M.CENTRES.to(DEV)[look], torch.as_tensor(fix, device=DEV))
    seen = torch.stack(Audit.beliefs, 1).float() * (~data["first"][:, P:])[..., None]
    _, a, _ = through(l, cfg)
    gap = (seen - a["before"]).square().mean((0, 2)).sqrt() / a["before"].square().mean().sqrt()
    assert gap.max() < .03, gap


def test_the_motor_can_learn_by_heart(lived, cfg):
    """Two streams' 128 frames, again and again: every lesson is learned, so nothing is crossed with anything."""
    l, (terms, a, st) = lived, through(lived, cfg)
    w = l["w"]
    motor, keep = w.motor, w.dice.get_state()
    w.motor = MO.Motor(cfg, sum(w.fields.moments.values())).to(DEV)
    opt = torch.optim.AdamW(w.motor.parameters(), 2e-3)
    with torch.autocast("cuda", torch.bfloat16):
        seen = MO.look_on(l["m"], cfg, a, st, w.dice)
    seen.teach = a["c"]["teach"][:, P:]
    for i in range(140):
        with torch.autocast("cuda", torch.bfloat16):                     # (opened anew at every step: inside one, weights keep their first bf16 copy)
            loss, right, on, _ = w.lose(seen, st, None)
        opt.zero_grad(), loss.backward(), opt.step()
    w.motor = motor
    w.dice.set_state(keep)
    assert float(right.sum() / on.sum()) > .97 and float(loss) < .25, (float(loss), float(right.sum() / on.sum()))


def test_a_training_goes_on_from_its_checkpoint(tmp_path, monkeypatch):
    """Stopped at a checkpoint and started again, a training goes on as if nothing had happened: the world, the motor, the games, the redrawn instructions, the organs that join."""
    c = TR.load_cfg()
    c["data"]["streams"], c["data"]["accumulate_at_64"], c["data"]["accumulate_at_256"], frames = 4, 2, 4, 4 * S
    c["p1"]["frames"], c["p1"]["checkpoint_every_fraction"] = 50 * frames, .1                      # a checkpoint after five updates
    c["optimizer"]["warmup_frames"] = 4 * frames
    c["memory"]["asking"]["late"] = {n: 3 * frames for n in c["memory"]["asking"]["late"]}
    c["motor"]["entries"] = 1024
    monkeypatch.setattr(TR, "monitor", lambda *a, **k: {"g1": 0.}), monkeypatch.setattr(TR.Controller, "release", lambda *a: None)

    def go(name, *ends):
        for n in ends:
            TR.p1(copy.deepcopy(c), 1, tmp_path / name, updates=n, steps=S, n_episodes=12, log_every=1)
        return [r for r in map(json.loads, open(tmp_path / name / "log.jsonl")) if "g1" in r]
    once, twice = go("once", 9), go("twice", 5, 9)
    assert [r["update"] for r in once] == [r["update"] for r in twice] == list(range(1, 10))
    for a, b in zip(once, twice):
        for k in ("g1", "tsp", "reward", "reward_forecast_1", "motor", "motor_lessons", "grad_norm", "motor_grad_norm"):
            assert abs(a[k] - b[k]) <= 3e-3 * abs(a[k]), (a["update"], k, a[k], b[k])              # (two uninterrupted runs: 1e-6 to 1e-4 apart, by the motor's sums)
    assert once[-1]["motor"] < once[0]["motor"] and any(np.any(r["key_met"]["came"]) for r in once[3:])
