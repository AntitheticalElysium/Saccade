"""AW1.6: the motor for a camera, how it watches, the agent living by it, its player and its exam. Real recorded mazes; AP1.6's world with the pilot's weights lent to it (20261227_ap16_mazes/card.py), so that its
memory is worth asking.

    bash run_tests.sh [WORDS]          # on the processor, by the kernels' formulas in 32 bits (processor.py): what must be equal is held to be equal. Four minutes. AW16_FAST=1 before it: with half of the speed-ups
    bash run_tests.sh card [WORDS]     # on the card, when it is free: the kernels, their 16 bits and AP1.6's speed-ups, with the canonical motor's own tolerances (saccade/tests/test_motor.py)
"""
import contextlib, copy, gc, json, os, runpy, sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from aw16 import D, GR, HERE, M, MO, SET, SP, TR, settings, torch
import torch.nn.functional as F
import lessons as LE, live as LV, train as TN
from runtime import optimized
from variants import install
from card import lend
from resume import fingerprint

CARD, FAST = torch.cuda.is_available(), bool(os.environ.get("AW16_FAST"))
if not CARD:
    import processor  # noqa: F401  (it puts the formulas in the kernels' place)
    torch.set_num_threads(5)
B, P, S, DEV = 2, 8, 64, torch.device("cuda" if CARD else "cpu")
within = lambda exact, rounded: rounded if CARD else exact               # how far apart two equal things may lie, here
on = lambda x: torch.as_tensor(x, device=DEV)
dice = lambda seed: torch.Generator(DEV).manual_seed(seed)


@contextlib.contextmanager
def quiet(cfg):
    """As the trainer and the living agent compute, without a gradient."""
    with torch.no_grad(), TR.autocast(DEV, cfg):
        yield


@pytest.fixture(scope="module", autouse=True)
def fast():
    """On the card: the kernels as pinned for the run, and AP1.6's speed-ups. On the processor: none; or, with AW16_FAST=1, those that rewrite the code and need no kernel of the card (the loss with its two passes as
    one, the record read once, Mamba's past renewed and its asking kept, no bookkeeping where nothing is taught)."""
    if not CARD:
        with install("bmm+record+rng+refresh") if FAST else contextlib.nullcontext(), optimized("pair+nograd+memo") if FAST else contextlib.nullcontext():
            assert TR.p1_losses.__code__.co_filename.startswith("<benchmark") == FAST
            yield
        return
    TR.pin_kernels()
    with TN.chosen():
        yield


@pytest.fixture(autouse=True)
def tidy():
    """What a test has used is given back."""
    yield
    gc.collect()


def off_zero(parameters, seed, size=.03):
    g = dice(seed)
    with torch.no_grad():
        for p in parameters:
            p.add_(torch.randn(p.shape, generator=g, device=DEV) * size)


@pytest.fixture(scope="module")
def cfg():
    c = copy.deepcopy(settings())
    c["motor"].update(entries=512, entries_in_play=512, watches=B)
    return c


@pytest.fixture(scope="module")
def world(cfg):
    torch.manual_seed(0)
    m = M.M0(cfg)
    lend(m)
    m.denoiser.place.fields.join(10 ** 9)
    return m.to(DEV).eval()


@pytest.fixture(scope="module")
def watcher(cfg, world):
    w = MO.Watcher(world, cfg, DEV, 0)
    off_zero(w.motor.parameters(), 2)
    return w


def unborn(m, n):
    """The state of n streams before their first frame."""
    return [m.belief.initial(n, DEV), torch.zeros(n, P + 1, 256, device=DEV), m.record.zero(n, DEV)]


@pytest.fixture(scope="module")
def lived(cfg, world, watcher):
    """Two streams of the trainer through three chunks of recorded mazes, asked again; and all that a fourth chunk needs."""
    s, st, state = LE.Lessons(D.load_split(cfg)["train"][:12], B, P, 3, None, cfg["data"]["corpora"]), world.denoiser.place.store(B, 1001 + P + S, DEV, blank=P), unborn(world, B)
    l = dict(m=world, w=watcher, st=st, cfg=cfg)
    for _ in range(3):
        _, state, _ = through(l, st, s.next(S), state)
        st.t += S
    return {**l, "c": s.next(S), "state": state}


def through(l, st, c, state):
    """The trainer's pass over a chunk, always with the same noise -> (aside, the state after, the store, its key made)."""
    m, aside = l["m"], []
    with quiet(l["cfg"]), torch.random.fork_rng(devices=[DEV]):
        now = {k: on(c[k][:, P - 1:P + 1]) for k in ("reward", "terminated", "first", "valid", "prev_action")}
        m.denoiser.place.settle(st, now, 1, m.outcome.surprise(state[1][:, -1], now["reward"][:, 1], now["terminated"][:, 1]))
        torch.manual_seed(7)
        _, *after = TR.p1_losses(m, c, state[0], state[1], l["cfg"], np.zeros(len(c["ts"]), bool), 0, state[2], st, aside=aside)
    return aside[0], after, st


def answers(l, c, past=None):
    """What the motor thinks before the look and what it answers, on this chunk, always with the same draws."""
    a, _, st = through(l, l["st"].clone(), c, l["state"])
    mo, f = l["w"].motor, l["m"].denoiser.place.fields
    with quiet(l["cfg"]):
        l["w"].dice.manual_seed(3)
        seen = MO.overhear(l["m"], l["cfg"], a, st, l["w"].dice)
        memories = mo.remember(f, st, seen, draw=l["w"].dice)
        thought = mo.think(f, seen, memories, past)
        return thought[0].float(), mo.decide(f, seen, memories, thought, past)[0]


# ---- the motor

def test_it_is_the_canonical_motor_but_for_the_camera(cfg):
    """The built file is what build.py's edits make of the canonical one, and nobody has touched it since. Same shapes as the canonical motor; and AP1.6's world finds its own configuration but for the motor's block."""
    assert (HERE / "arm/motor.py").read_text() == runpy.run_path(HERE / "build.py")["build"]()
    mo = MO.Motor(cfg, 543)
    assert mo.half == 4 and len(mo.layers) == 8 and mo.T == 8 and sorted(mo.asks) == ["0", "2", "4", "6"] and mo.asks["0"].question.D + 3 <= MO.WIDTH
    assert {k: v for k, v in settings().items() if k not in ("motor", "implementation")} == {k: v for k, v in TR.load_cfg().items() if k != "motor"}


def test_the_thought_never_sees_the_look(lived):
    """Where the eye looks at a frame, and what it finds there, change the answer at that frame and not the thought; the thoughts that follow may change."""
    l, t = lived, 30
    c = {k: v.copy() for k, v in l["c"].items()}
    c["fixation"][:, P + t] = np.where(c["fixation"][:, P + t] > 4, 2, 6)
    (thought, answer), (other, moved) = answers(l, l["c"]), answers(l, c)
    assert (thought[:, :t + 1] - other[:, :t + 1]).abs().max() < within(1e-4, 2e-3) * thought.abs().max()
    assert (answer[:, :t] - moved[:, :t]).abs().max() < within(1e-4, 5e-3) and (answer[:, t] - moved[:, t]).abs().max() > 1e-2 and (thought[:, t + 1:] - other[:, t + 1:]).abs().max() > 1e-2


def test_nothing_comes_from_later_nor_from_the_lesson(lived):
    """The command given at a frame, and every later picture, place, reward, instruction and command, don't touch the answer there; nor does the lesson."""
    l, t = lived, 40
    base = answers(l, l["c"])[1]
    c = {k: v.copy() for k, v in l["c"].items()}
    c["teach"][:] = (c["teach"] + 3) % 6
    assert torch.equal(answers(l, c)[1], base)
    c["action"][:, P + t:] = (c["action"][:, P + t:] + 1) % 6
    c["prev_action"][:, P + t + 1:] = c["action"][:, P + t:-1]
    later = slice(P + t + 1, None)
    c["frames"][:, later], c["reward"][:, later], c["felt"][:, later, -3:] = 255 - c["frames"][:, later], .7, 1 - c["felt"][:, later, -3:]
    c["position"][:, later] = c["position"][::-1, later]
    late = answers(l, c)[1]
    assert (base[:, :t + 1] - late[:, :t + 1]).abs().max() < within(1e-4, 5e-3) and (base[:, t + 1:] - late[:, t + 1:]).abs().max() > 1e-2


def test_it_hears_the_instruction_at_once(lived):
    """Asked for another colour at a frame, it thinks and answers otherwise at that very frame, and not before."""
    l, t = lived, 25
    c = {k: v.copy() for k, v in l["c"].items()}
    c["felt"][:, P + t, -3:] = 1 - c["felt"][:, P + t, -3:]
    (thought, answer), (other, moved) = answers(l, l["c"]), answers(l, c)
    assert (thought[:, :t] - other[:, :t]).abs().max() < within(1e-4, 2e-3) * thought.abs().max() and (thought[:, t] - other[:, t]).abs().max() > .01 * thought.abs().max() and (answer[:, t] - moved[:, t]).abs().max() > 1e-3


def moved(g, R, by):
    """A frame's geometry [.., SIZE] in a world turned by R and shifted by `by`: the same pictures of the same maze."""
    v, x, e = SP.view(g), SP.point(g), SP.eye(g)
    turned = v[..., :3] @ R.T
    v = torch.cat([turned, (v[..., 3] - (turned * by).sum(-1))[..., None]], -1)
    return torch.cat([v.flatten(-2), torch.cat([x[..., :3] @ R.T + by, x[..., 3:]], -1).flatten(-2), e @ R.T + by, SP.motion(g)], -1)


def test_its_memories(lived):
    """Its own maze's, and earlier; under the key that everyone uses; the sky isn't one; and what a question is told is the formula's answer. Each lies where the camera saw it, to the millimetre, and nothing
    in it hangs on where the maze's origin is, its north, or its floor."""
    l = lived
    a, _, st = through(l, l["st"].clone(), l["c"], l["state"])
    mo, f = l["w"].motor, l["m"].denoiser.place.fields
    with quiet(l["cfg"]):
        seen = MO.overhear(l["m"], l["cfg"], a, st, l["w"].dice)

        def ask(pos, st):
            k, v, bulk = mo.remember(f, st, MO.Seen(**{**vars(seen), "pos": pos}), draw=dice(4))
            return k.float(), v.float(), bulk
        k, v, bulk = ask(seen.pos, st)
        lane, row, cell, ok = mo.drawn
        now, fr = seen.row.flatten(), torch.arange(len(k), device=DEV)[:, None].expand_as(row)
        assert .4 < ok.float().mean() < .95 and (row[ok] < now[fr[ok]]).all() and (st.world[lane[fr[ok]], row[ok]] == st.world[lane[fr[ok]], now[fr[ok]]]).all() and not bulk.any()
        far = st.point[lane[fr], row, cell, 3]
        assert far[ok].max() < MO.FAR < far[~ok].min() and (k[:, 1:, mo.asks["0"].question.D + 1][~ok] < -9e3).all()                                              # (every draw it refuses is sky)
        n, D_ = f.T + f.M, mo.asks["0"].question.D
        i, e = (x[::97] for x in ok.nonzero(as_tuple=True))
        b, r, s = lane[i], row[i, e], cell[i, e]
        torch.testing.assert_close(k[i, e + 1, :n], torch.cat([st.key[b, r, s], st.kin[b, r]], -1).float(), atol=within(1e-5, .01), rtol=within(1e-5, .01))
        torch.testing.assert_close(k[i, e + 1, D_], -(now[i] - r).float().log(), atol=within(1e-5, .03), rtol=within(1e-5, .01))
        # where it lies: asked from the very pose of the last stored frame, that frame's cells lie on their own rays (space.camera), and the body stands there, facing ahead
        last = st.t - 1
        g = on(l["c"]["position"][:, P - 1])
        _, w, _ = ask(g[:, None].expand(-1, S, -1), st)
        i, e = (mo.drawn[3] & (mo.drawn[1] == last)).nonzero(as_tuple=True)
        s, d = mo.drawn[2][i, e], SP.point(g)[lane[i], mo.drawn[2][i, e], 3]
        px = lambda q: (7 * q + 3.5 - 32) / (32 / np.tan(np.radians(40)))
        want = torch.stack([d, -px(s % 9) * d, -px(s // 9) * d], -1)
        at = 16 + 64 + mo.whole.out_features + 4 * mo.near // 2                                                                                                       # (after the looks, the moment and the waves)
        assert len(i) > 100 and ((w[i, e + 1, at:at + 3] * 10 - want).abs() <= within(1e-3, .01 * want.abs() + .01)).all()
        torch.testing.assert_close(w[i, e + 1, at + 4:at + 10], torch.tensor([0., 0, 0, 1, 0, 0], device=DEV).expand(len(i), -1), atol=within(2e-4, 5e-3), rtol=0)
        # another origin, another north, another floor
        R = torch.linalg.qr(torch.randn(3, 3, generator=torch.Generator().manual_seed(1)))[0]
        R, by, other = (R * torch.linalg.det(R)).to(DEV), torch.tensor([7., -20., 3.], device=DEV), copy.copy(st)
        with torch.autocast(DEV.type, enabled=False):                    # (geometry keeps its 32 bits)
            other.point = torch.cat([st.point[..., :3] @ R.T + by, st.point[..., 3:]], -1)
            other.eye, other.ahead, there = st.eye @ R.T + by, st.ahead @ R.T, moved(seen.pos, R, by)
        k2, v2, _ = ask(there, other)
        assert (k2 - k)[..., :D_].abs().max() < within(2e-3, .02) and ((v2 - v).abs() <= within(2e-3, .01 * v.abs() + .02)).all() and (ask(seen.pos, other)[1] - v).abs().max() > .5
        # one question, written out
        q_, given, there, got = mo.asks["2"].question, mo.present(f, seen, seen.after)[0], torch.cat([f.there(), f.on.new_ones(5)]), []
        h = torch.randn(len(k), 1, mo.T, 256, generator=dice(5), device=DEV)
        y, count, fresh, none = q_(h, there, given)
        half = lambda z: z.bfloat16() if CARD else z
        mo.asks["2"](h, there, given, bulk, half(k), half(v), got)
        for i, j in ((0, 0), (len(k) // 2, 5), (len(k) - 1, mo.T * 4 - 1)):
            with torch.autocast(DEV.type, enabled=False):
                tok, head = j // 4, j % 4
                z = torch.zeros(len(k[i]), q_.P, device=DEV).index_add(1, q_.part, k[i][:, :D_] * y[i, 0, tok, head]) @ count[i, 0, tok, head] + k[i][:, D_] * fresh[i, 0, tok, head]
                z[0] = none[i, 0, tok, head] + bulk[i]
                z[1:][~ok[i]] = -torch.inf
                told = F.scaled_dot_product_attention(got[0][None, None, i, j:j + 1], half(k[i][None, None]), half(v[i][None, None]), scale=1.)[0, 0, 0].float()
                torch.testing.assert_close(told, z.softmax(0) @ v[i], atol=within(1e-4, .06), rtol=within(1e-4, .02))


def test_it_learns_alone_and_can_learn_by_heart(lived, monkeypatch):
    """Every weight of the motor learns; not one of the world's, the memory's key included. The same 64 frames again and again: every lesson is learned."""
    l, one = lived, slice(0, 1)
    a, _, st = through(l, l["st"].clone(), l["c"], l["state"])
    cfg = copy.deepcopy(l["cfg"])
    cfg["motor"].update(lr=2e-3, frames=10 ** 9, warmup_fraction=1e-9, weight_decay=0., watches=1, entries=256)
    w = MO.Watcher(l["m"], cfg, DEV, 5)
    first = {n: p.detach().clone() for n, p in w.motor.named_parameters()}
    with quiet(cfg):
        heard = MO.overhear(l["m"], cfg, MO.each(a, lambda x: x[one]), st.lanes(one), w.dice)
    monkeypatch.setattr(MO, "overhear", lambda *_: heard)                # (the world stands still: it needn't be overheard again)
    l["m"].zero_grad(set_to_none=True)
    for i in range(120):
        w.begin(l["c"], S)
        w.past = {}
        w.learn(a, st, np.arange(B))
        news = w.step()
        if news["motor_right"] > .98 and news["motor"] < .2:
            break
    assert all(p.grad is None for p in l["m"].parameters())
    still = [n for n, p in w.motor.named_parameters() if torch.equal(p, first[n])]
    assert not still, still
    assert news["motor_right"] > .98 and news["motor"] < .2 and w.n > 40, news


# ---- the living agent

EYE = dict(published=GR.LookHead(2 * 256, settings()["fixation"]["predictive_eye"]["hidden"]).state_dict(), mean=torch.zeros(512), std=torch.ones(512), served_version=1)

def test_living_is_what_training_was(lived, cfg, monkeypatch):
    """A recorded maze, lived step by step by the agent with the recorded commands and looks, against the trainer's passes over the same frames at once: the same answers, to a thousandth, across the 64th step,
    where what Mamba may ask is renewed. The same noise in both, every memory asked, and the chunks' values written in the context role, as life writes them."""
    m, T_ = lived["m"], 70
    den, f = m.denoiser, m.denoiser.place.fields
    ep = D.load_split(cfg)["dev"][30]
    look = D.fixation_prior(np.random.default_rng(0), (T_,))
    c = D.gather([ep], [[None] * P + [(0, 1, t + 100, *look[t]) for t in range(T_)]], None)                      # (from its 100th step on, as if born there)
    c["ts"], c["first"][:, P], c["prev_action"][:, P], c["reward"][:, P], c["reward"][:, P + 20], c["felt"][:, P, :3], c["position"][:, P, -3:] = c["ts"] - 100, True, -1, 0., 1., 0., 0.
    g = dice(11)
    draws = [torch.randn(1, P + T_, *s, generator=g, device=DEV) for s in ((M.N, 16), (M.G, 64), (8,))]
    monkeypatch.setattr(M, "context_noise", lambda parts, tau, gen=None: tuple(tau * z + (1 - tau) * n[:, draw_at] for z, n in zip(parts, draws)))
    motor = copy.deepcopy(lived["w"].motor)
    remember = motor.remember
    monkeypatch.setattr(motor, "remember", lambda fields, store, seen, **k: remember(fields, store, seen, every=True))
    st, state, past, chunks = den.place.store(1, P + T_, DEV, blank=P), unborn(m, 1), None, []
    for a, b in ((0, 64), (64, T_)):
        cc = {k: v[:, a:P + b] for k, v in c.items()}
        aside, state, _ = through(dict(m=m, cfg=cfg), st, cc, state)
        draw_at, at, t = slice(a, P + b), slice(st.t, st.t + b - a), aside["c"]
        with quiet(cfg):
            row = torch.arange(st.t - P, at.stop, device=DEV)[None]
            again = M.PlaceRun(den.place, st, torch.zeros_like(row), row, t["position"], t["world"].masked_fill(~t["valid"], -1), t["episode"], at.stop, t["fixation"], (st.key[:, at], st.kin[:, at]))
            M.place_context(den, aside["x"], t["prev_action"], aside["memory"], t["fixation"], t["episode"], t["valid"], t["position"], again, cfg)
            logits, past = motor(f, st, MO.overhear(m, cfg, aside, st, None), past)
        chunks.append(logits[0])
        st.t += b - a
    want = torch.cat(chunks)
    agent, got = LV.Agent(m, cfg, motor, LV.Eye(m, cfg, EYE), 1, T_, 0), []
    for t in range(T_):
        draw_at = slice(P + t, P + t + 1)
        x = {k: on(c[k][:, P + t]) for k in ("frames", "reward", "position", "felt", "action")}
        act, logits, fix = agent.step(x["frames"], x["reward"], x["position"], x["felt"][:, 3:], forced=x["action"], look=on(look[t]))
        assert fix[0].tolist() == look[t].tolist() and act.tolist() == x["action"].tolist()
        got.append(logits[0])
    got = torch.stack(got)
    gap, apart = (got - want).norm(dim=-1) / want.norm(dim=-1), (want[1:] - want[:-1]).norm(dim=-1) / want[1:].norm(dim=-1)
    print(f"living against training: answers at most {float(gap.max()):.1e} apart (before the 64th step {float(gap[:64].max()):.1e}); two frames that follow each other: {float(apart.median()):.2f}")
    assert gap.max() < within(2e-3, .06)
    assert apart.median() > within(30, 3) * gap.median()                  # (and frames do differ)
    for k in ("codes", "there", "value", "quality", "point", "key", "kin"):                                     # what is stored is the same too, but for what the last moment still waits for
        x, y = (getattr(s, k) for s in (agent.memory, st))
        x, y = ((z.movedim(2, 1) if k == "value" else z)[:, P:P + T_ - 1].float() for z in (x, y))
        print(f"{k}: at most {float((x - y).abs().max()):.1e} apart, of {float(y.abs().max()):.1f}")
        assert (x - y).abs().max() < within(.01, .1) * max(1, y.abs().max()), k      # (a step of the store's 16 bits, at most; the keys are made from what it holds)
    # left to itself, it looks and commands by itself, the same way with the same seed
    c["felt"], runs = c["felt"][..., 3:], []
    for _ in range(2):
        agent = LV.Agent(m, cfg, lived["w"].motor, agent.eye, 1, 8, 3)
        runs.append([[z.tolist() for z in agent.step(*(on(c[k][:, P + t]) for k in ("frames", "reward", "position", "felt")))[::2]] for t in range(4)])
    assert runs[0] == runs[1] and all(0 <= a[0] < 6 and 1 <= min(w[0]) and max(w[0]) <= 7 for a, w in runs[0])


# ---- the lessons

def equal(a, b, but=()):
    return all(np.array_equal(a[k], b[k]) for k in a if k not in but)


def parent(cfg, eps, n, steps):
    """The streams of an AP1 that stops in the middle of its games, and their state."""
    s = D.Streams(eps, n, P, 1, None, cfg["data"]["corpora"])
    for _ in range(steps):
        s.next(64)
    return s, s.state()


def test_the_rule_of_the_game():
    """Asked for what they were really asked, the recorded games give back their own rewards: 48 of them, reward for reward (but at step 0: in 25 of 3,024 games the body is born touching the thing, and the
    recorder saw no contact). Asked again: a reward comes with the touch of the thing asked for and only then, and another thing is asked for from that very moment."""
    cfg, paid = settings(), 0
    for ep in D.load_split(cfg)["dev"][:48]:
        f, fields = LE.facts()[ep.key], D.episode_fields(ep)
        hit = f["touched"].numpy() >> f["goal"].numpy()[:-1] & 1
        assert np.array_equal(hit[1:], fields["rewards"].numpy()[1:]) and np.allclose(f["colours"].numpy()[f["goal"].numpy()], fields["asked"].numpy())
        things = int((f["teach"] < LE.LOST).any(0).sum())
        goal, reward = LE.asked(f["touched"].numpy(), things, 0, np.random.default_rng(1))
        assert np.array_equal(reward[1:], f["touched"].numpy() >> goal[:-1] & 1) and ((goal[1:] != goal[:-1]) == (reward[1:] > 0)).all() and goal.max() < things
        paid += int(reward.sum())
    assert paid > 100


def test_the_same_walks_asked_again():
    """AP1.6's order goes on: the same mazes, pictures, places, commands and looks as its streams would have gone on to; only what is asked, its rewards and the lesson are new. Every lesson is the teacher's word for
    the thing asked for at that moment; and the streams are spread over the games' length, so that no batch is all exploring."""
    cfg = settings()
    eps = D.load_split(cfg)["train"][:40]
    old, state = parent(cfg, eps, 4, 6)
    s = LE.Lessons(eps, 4, P, 1, None, cfg["data"]["corpora"])
    s.load_state(copy.deepcopy(state))
    rng, queue = np.random.default_rng(), list(state["queue"][0])
    assert [w for w, _ in s.cur] == queue[::-1][:4] and s.at == [(0, 0)] * 4                     # the next games of AP1.6's queue, from their beginning
    c, starts = s.next(64), []
    known = (c["world"][:, :P] == [[u] for _, u in state["cur"]]).all() and (c["teach"][:, :P] == -1).all()
    assert known and (c["ts"][:, P] == 0).all() and c["first"][:, P].all()                      # AP1.6's last frames are the first lesson's context, and no lesson
    for i in range(60):
        for j in range(4):
            on = c["world"][j, P:] == s.cur[j][1]
            u, t = int(c["world"][j, -1]), int(c["ts"][j, -1])
            w, goal, reward = s.visits[u] if u in s.visits else (None,) * 3
            if w is not None:
                f, k = s.known(w), c["world"][j] == u
                ts = c["ts"][j, k]
                want = [int(f["teach"][x, goal[x]]) if x < 1000 else 6 for x in ts]
                assert np.array_equal(c["teach"][j, k], [x if x < 6 else -1 for x in want]) and np.array_equal(c["reward"][j, k], reward[ts]) and np.allclose(c["felt"][j, k, -3:], f["colours"][goal[ts]])
                plain = D.gather(s.eps, [[(w, u, int(x), *fix) for x, fix in zip(ts, c["fixation"][j, k].tolist())]], None)
                assert equal({q: v[0] for q, v in plain.items()}, {q: v[j, k] for q, v in c.items()}, ("felt", "reward"))
                assert np.array_equal(plain["felt"][0, :, :3], c["felt"][j, k, :3])
        starts.append(c["ts"][:, -1].copy())
        c = s.next(64)
    assert np.ptp(starts[45]) > 300 and not s.leave                                              # spread
    assert (c["teach"] >= -1).all() and (c["teach"] < 6).all()


def test_stopped_and_started_again_the_lessons_go_on(tmp_path):
    """Its state holds all of it: the same chunks follow, own games, dice and all. Its own games come next in the queue, each once as it was lived, then asked again."""
    cfg = settings()
    eps = D.load_split(cfg)["train"][:10]
    games = [dict(fields={k: v.clone() for k, v in D.episode_fields(e).items() if torch.is_tensor(v)}, facts={k: v.clone() for k, v in LE.facts()[e.key].items() if k != "objects"}) for e in D.load_split(cfg)["dev"][:2]]
    torch.save({"episodes": [g["fields"] for g in games]}, tmp_path / "games.pt"), torch.save([g["facts"] for g in games], tmp_path / "facts.pt")
    (tmp_path / "manifest.json").write_text(json.dumps({"shards": [{"file": "games.pt"}]}))
    _, state = parent(cfg, eps, 2, 3)
    s = LE.Lessons(eps, 2, P, 1, None, cfg["data"]["corpora"])
    s.load_state(state)
    for _ in range(5):
        s.next(64)
    s.join(tmp_path, 3)
    assert sorted(s.queue[0][-6:]) == [10, 10, 10, 11, 11, 11]
    seen = []
    for i in range(70):
        if i == 9:
            z = LE.Lessons(eps, 2, P, 1, None, cfg["data"]["corpora"])
            z.load_state(copy.deepcopy(s.state()))
        a = s.next(64)
        if 9 <= i < 40:
            assert equal(a, z.next(64))
        for j in range(2):
            w, u = s.cur[j]
            if w >= 10 and u not in [q for _, q in seen]:
                seen.append((w, u))
                own = D.episode_fields(s.eps[w])
                as_lived = np.array_equal(s.visits[u][1], games[w - 10]["facts"]["goal"].numpy()) and np.array_equal(s.visits[u][2][1:], own["rewards"].numpy())
                assert as_lived == (w not in [q for q, _ in seen[:-1]])                          # the first time as it was lived; then not
    assert len(seen) == 6 and s.rounds == [str(tmp_path)]


# ---- the training run

class Nobody:
    """In the place of the eye's teacher, or of the watcher: nothing happens."""
    capture = lambda self, rows: None
    begin = learn = prepare = load_state = lambda self, *a: None
    release = lambda self, *a: None
    step = lambda self: {}
    state = lambda self: {"motor": {}, "optimizer": None, "buffer": None, "anchor": None}


@pytest.fixture
def small(cfg, world, tmp_path, monkeypatch):
    """The trainer on two streams and blocks of 12 steps, the pilot's world as an AP1 that has just ended. The eye's teaching and the monitor, which AW1 leaves as they are, are off."""
    c = copy.deepcopy(cfg)
    c["data"].update(streams=2, accumulate_at_64=1, accumulate_at_256=1, chunk_steps=[12, 12])
    c["p1"].update(frames=1000)
    c["motor"].update(entries=64, watches=2, accumulate=2, frames=6 * 24, checkpoint_every_fraction=.5, warmup_fraction=.2)
    load, stub = D.load_split(c), []
    if not CARD:                                                         # (the card's own calls are stood in for)
        stub = [(torch.cuda, "get_rng_state", torch.get_rng_state), (torch.cuda, "set_rng_state", lambda s: None), (torch.cuda, "max_memory_allocated", lambda: 0), (torch.cuda, "current_device", lambda: 0),
                (TR, "pin_kernels", dict)]
    for owner, name, new in (*stub, (TR, "Controller", lambda *a: Nobody()), (TR, "monitor", lambda *a: {"g1": 0.}), (TR, "encoder_diagnostics", lambda *a: None),
                             (TR.D, "load_split", lambda _: {k: v[:6] for k, v in load.items()}), (TN, "OWN", tmp_path / "own"),
                             (TN, "identity", lambda theirs, parent: {**theirs, "source_sha256": {**theirs["source_sha256"], "aw16": "test"}})):
        monkeypatch.setattr(owner, name, new)
    eps = TR.D.load_split(c)["train"]
    streams, _ = parent(c, eps, 2, 3)
    model = copy.deepcopy(world).train()
    opt = torch.optim.AdamW(model.param_groups(), lr=1e-4)
    st = model.denoiser.place.store(2, 1001 + P + 12, DEV, blank=P)
    theirs = {**c, "motor": {"asleep": True}}
    torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), streams=streams.state(), **dict(zip(("carry", "cache", "record"), unborn(model, 2))), place=st.state(P),
                    state=dict(frames=1000, update=77, next_ckpt=11), cfg=theirs, world_seed=1, provenance={**TR.run_provenance(c), "kernels": {}}, rng=dict(cpu=torch.get_rng_state(), cuda=torch.cuda.get_rng_state()),
                    fixation_controller=dict(Nobody().state(), log_bytes=5, trace_rows=5)), tmp_path / "ap1.pt")

    def run(folder, updates=None, **names):
        torch.manual_seed(99)                                            # (whatever came before must not matter)
        TN.trainer(*[] if CARD else [('dev = torch.device("cuda")', 'dev = torch.device("cpu")')], **names)(c, 1, tmp_path / folder, tmp_path / "ap1.pt", updates=updates, log_every=1)
        gc.collect()
        ck = torch.load(tmp_path / folder / "latest.pt", weights_only=False)
        return {k: ck[k] for k in ("model", "motor", "state", "streams")}
    return run, tmp_path, c


def test_watching_leaves_the_world_as_it_was(lived, cfg):
    """To the last bit: while the motor watches a chunk and takes its step, nothing of the world's changes, neither its weights, nor what its own step will be made of, nor its memory, nor its random numbers."""
    m, w = lived["m"], MO.Watcher(lived["m"], cfg, DEV, 9)
    a, state, st = through(lived, lived["st"].clone(), lived["c"], lived["state"])
    for i, p in enumerate(m.parameters()):
        p.grad = torch.full_like(p, i)
    fields = m.denoiser.place.fields
    everything = lambda: fingerprint([m.state_dict(), [p.grad for p in m.parameters()], [getattr(st, k) for k in (*st.ROWS, "value", "key", "kin")], state, a, torch.get_rng_state(), torch.cuda.get_rng_state() if CARD else 0,
                                      fields.watching, len(getattr(fields, "pending", ())), lived["c"]])
    before = everything()
    for _ in range(2):
        w.begin(lived["c"], S * B)
        w.learn(a, st, np.arange(B))
        w.step()
    assert everything() == before and w.lessons > 100
    m.zero_grad(set_to_none=True)


def test_the_world_goes_on_as_if_nobody_watched(small, world):
    """AW1.6 begins at AP1.6's end: its world and its games go on as they would with nobody watching. Stopped after a save and started again, everything the watcher keeps comes back exactly, and the first update after the
    stop gives the numbers of a run that never stopped. (Whole runs are compared to the last bit on the card alone: this processor's library doesn't repeat its own sums to the last bit, and Adam makes much of
    that in weights whose gradient is still next to nothing.) The checkpoints hold what a reader needs, and a parent of another recipe is refused."""
    run, tmp, c = small
    a, half, b = run("a"), run("b", updates=3), run("b")
    apart = lambda x, y: max(float((z.float().nan_to_num() - y[k].float().nan_to_num()).abs().max()) for k, z in x.items())
    assert a["state"] == b["state"] == dict(frames=1144, update=83, next_ckpt=3, **{"from": 1000, "began": 77})
    assert apart(a["model"], b["model"]) <= within(1e-6, 0.) and torch.equal(a["motor"]["dice"], b["motor"]["dice"]) and a["motor"]["lessons"] == b["motor"]["lessons"] > 100
    w = MO.Watcher(world, c, DEV, 1)
    w.load_state(copy.deepcopy(half["motor"]))
    assert half["motor"]["past"] and fingerprint(w.state()) == fingerprint(half["motor"])
    assert equal({k: np.asarray(v, object) for k, v in a["streams"].items() if k in ("cur", "at", "hist", "queue")}, {k: np.asarray(v, object) for k, v in b["streams"].items()})
    rows, others = ([json.loads(x) for x in (tmp / f / "log.jsonl").read_text().splitlines()] for f in "ab")
    told, same = ([r for r in q if "motor" in r] for q in (rows, others))
    assert [r["update"] for r in told] == [r["update"] for r in same] == list(range(78, 84)) and sum("monitor" in r for r in rows) == 2
    assert all(np.isfinite([r["motor"], r["g1"], r["motor_grad_norm"]]).all() and 0 <= r["motor_right"] <= 1 for r in told)
    x, y = told[3], same[3]                                               # (the fourth update: the first after the stop)
    gaps = {k: abs(x[k] - y[k]) / max(abs(x[k]), 1e-9) for k in ("g1", "reward", "movement", "grad_norm", "motor", "motor_grad_norm")}
    print("the first update after the stop, against a run that never stopped:", {k: f"{v:.1e}" for k, v in gaps.items()})
    assert max(v for k, v in gaps.items() if not k.startswith("motor")) <= within(1e-4, 0.) and max(gaps.values()) <= within(1e-4, 1e-3)      # (on the card, fast attention sums its gradients in no fixed order: the
                                                                         # motor's updates repeat to a few digits, with or without a stop; its losses, from one state, to the last bit)
    kept = torch.load(tmp / "a/ckpt_01.pt", weights_only=False)
    assert "motor" in kept and "opt" not in kept and "streams" not in kept and (tmp / "a/ckpt_02.pt").exists()
    begun = torch.load(tmp / "ap1.pt", weights_only=False, map_location=DEV)["model"]
    assert np.mean([not torch.equal(z, begun[k]) for k, z in a["model"].items()]) > .8            # (the world does go on learning)
    assert apart(a["model"], run("c", Watcher=lambda *_: Nobody())["model"]) <= within(1e-6, 0.)
    c["shortcut"]["self_fraction"] = .5
    with pytest.raises(ValueError):
        run("d")


def test_its_own_games_join(small):
    """A round of its own games joins the lessons at the next start, once, if it is whole and was played by the save that the training starts from; and a start after that knows it still. A round that another save has
    played never joins."""
    run, tmp, c = small
    run("a", updates=2)
    folder = tmp / "own/round-01"
    folder.mkdir(parents=True)
    e = D.load_split(c)["dev"][0]
    torch.save({"episodes": [{k: v for k, v in D.episode_fields(e).items() if torch.is_tensor(v)}]}, folder / "games.pt"), torch.save([LE.facts()[e.key]], folder / "facts.pt")
    save, manifest = tmp / "a/latest.pt", lambda actor: (folder / "manifest.json").write_text(json.dumps({"shards": [{"file": "games.pt"}], "actor": actor}))
    assert run("a", updates=3)["streams"]["rounds"] == []                                        # not whole yet
    manifest("the hash of another save")
    assert run("a", updates=4)["streams"]["rounds"] == []                                        # another's
    manifest(TR.file_sha256(save))
    after = run("a", updates=5)
    assert after["streams"]["rounds"] == [str(folder)] and after["streams"]["queue"][0].count(6) == SET["own_games"]["reads"]
    last = run("a", updates=6)
    assert last["streams"]["rounds"] == [str(folder)] and last["streams"]["queue"][0].count(6) == SET["own_games"]["reads"]


# ---- playing

def test_a_game_that_it_plays_comes_back_as_a_lesson(cfg, world, watcher, tmp_path, monkeypatch):
    """Two real mazes in the simulator, one of each size: it looks and commands by itself, the teacher comments, and the round comes back as lessons: the first time, the pictures, places, motion, instruction and rewards
    that it was given, the commands that it gave, and the teacher's word for what it was asked."""
    import play as PL
    fed, step, T_ = [], LV.Agent.step, 12
    monkeypatch.setattr(LV.Agent, "step", lambda self, *x, **k: fed.append((x, step(self, *x, **k))) or fed[-1][1])
    eye = LV.Eye(world, cfg, EYE)
    monkeypatch.setattr(PL, "made", lambda _: (world, cfg, watcher.motor, eye)), monkeypatch.setattr(PL, "OWN", tmp_path / "own"), monkeypatch.setattr(PL, "BASE", tmp_path)
    torch.save({"streams": {"rounds": []}}, tmp_path / "latest.pt")
    monkeypatch.setitem(SET, "own_games", {**SET["own_games"], "games": 2, "steps": T_, "workers": 2})
    PL.own_round(3)
    folder = tmp_path / "own/round-03"
    s = LE.Lessons(D.load_split(cfg)["train"][:3], 2, P, 1, None, cfg["data"]["corpora"])
    s.queue[0] = [0, 1, 2]
    s.join(folder, 1)
    s.cur, s.at = [s._pull(0) for _ in range(2)], [(0, 0)] * 2
    c = s.next(T_ + 1)
    for j, (w, uid) in enumerate(s.cur if s.at[0][1] else [(q[-1][0], q[-1][1]) for q in s.hist]):
        i = w - 3                                                         # which of the two games stream j reads
        for t in range(T_):
            (frames, reward, pos, asked), (act, _, _) = fed[t]
            k = P + t
            assert np.array_equal(c["frames"][j, k], frames[i].cpu().numpy()) and np.array_equal(c["position"][j, k], pos[i].cpu().numpy()) and c["reward"][j, k] == float(reward[i]) and c["action"][j, k] == int(act[i])
            assert np.array_equal(c["felt"][j, k], np.r_[SP.motion(pos[i]).cpu().numpy(), asked[i].cpu().numpy()]) and c["first"][j, k] == (t == 0)
        facts = torch.load(folder / "facts.pt")[i]
        said = facts["teach"].numpy()[np.arange(T_), facts["goal"].numpy()[:-1]]
        assert np.array_equal(c["teach"][j, P:P + T_], np.where(said < 6, said, -1)) and (said < 6).mean() > .5 and c["teach"][j, P + T_] == -1
    r = json.loads((folder / "reading.json").read_text())
    assert len(r) == 2 and all(0 <= q["like_teacher"] <= 1 and q["squares"] >= 1 for q in r)
    mazes = [(9, 9_000_001)]                                              # (and an official game, which keeps no pictures, is read the same way)
    g = PL.play(LV.Agent(world, cfg, watcher.motor, eye, 1, 3, 0), PL.Simulators(mazes, 1), 3, pictures=False)
    assert g[0]["fields"]["observations"] is None and PL.reading(g)[0]["score"] == float(g[0]["fields"]["rewards"].sum()) and len(fed) == T_ + 3
    del fed[T_:]
    PL.own_round(3)                                                       # a round that this save has played isn't played again,
    assert len(fed) == T_
    torch.save({"streams": {"rounds": [str(folder)]}}, tmp_path / "latest.pt")
    PL.own_round(3)                                                       # nor one that it has learned from;
    assert len(fed) == T_
    torch.save({"streams": {"rounds": []}, "another": 1}, tmp_path / "latest.pt")
    PL.own_round(3)                                                       # another save plays its own
    assert len(fed) == 2 * T_


# ---- the exam

def test_the_exam(cfg, world, watcher, monkeypatch):
    """Two walks, each asked twice, with the same looks: what is written beside the motor's answers is the teacher's word for the thing asked for, at that very moment; a moment is paired with itself; "another maze's memories" are
    another's (and change nothing where the other is itself); and the table counts right."""
    import examine as EX
    eps, parts, looks, ahead = D.load_split(cfg)["dev"][:2], (world, cfg, watcher.motor, None), [], LE.Lessons.next
    monkeypatch.setattr(LE.Lessons, "next", lambda self, n: looks.append(ahead(self, n)) or looks[-1])
    z = [EX.sit(parts, eps, seed, 72) for seed in (1, 2)]
    half = len(looks) // 2
    assert all(equal(a, b, ("felt", "reward", "teach")) for a, b in zip(looks[:half], looks[half:])) and any((a["felt"] != b["felt"]).any() for a, b in zip(looks[:half], looks[half:]))
    for q in z:
        for m, t, g, teach, noticed, shown in zip(*(q[k] for k in ("maze", "t", "goal", "teach", "noticed", "shown"))):
            f = LE.facts()[f"maze-v2:{m // 24}:{m % 24}"]
            assert teach == (int(f["teach"][t, g]) if f["teach"][t, g] < 6 else -1) and noticed == f["noticed"][t, g] and shown == f["shown"][t, g]
        assert len(q["maze"]) == 144 and sorted(set(q["maze"])) == [48, 49] and np.array_equal(np.sort(q["t"]), np.repeat(np.arange(72), 2))
        assert np.abs(q["own"][q["t"] > 20] - q["other"][q["t"] > 20]).max() > 1e-3 and np.array_equal(q["own"][q["t"] == 0], q["other"][q["t"] == 0])      # (with nothing yet to remember, the same)
    alone = EX.sit(parts, eps[:1], 1, 40)
    assert np.array_equal(alone["own"], alone["other"])
    # nothing is left to chance: a block passed through three times, with the world's noise on, is answered three times the same to the last bit; and so is a sitting held again (Codex's control)
    s, dice, said, fields = LE.Lessons(eps[:1], 1, P, 1, None, cfg["data"]["corpora"]), torch.Generator(DEV).manual_seed(1), {}, world.denoiser.place.fields
    with torch.no_grad():
        for _, seen, st, name in EX.lived(world, cfg, s, 40, dice, lambda c, at: ((c, "once"), (c, "twice"))):
            said[name] = EX.answers(watcher.motor, fields, st, seen, {}, dice, cfg)
    assert np.array_equal(said["once"], said["twice"]) and np.array_equal(said["once"], said[None]) and np.array_equal(alone["own"], EX.sit(parts, eps[:1], 1, 40)["own"])
    # a motor that is always right, and one that is right only with its own memories
    for q in z:
        q["own"] = 9. * (np.arange(6) == np.maximum(q["teach"], 0)[:, None])
        q["other"] = 9. * (np.arange(6) == (np.maximum(q["teach"], 0)[:, None] + 1) % 6)
    out = EX.table(z)
    assert out["all"]["right"][:3] == [1., 1., 1.] and out["all"]["memory"][0] == 1. and out["all"]["nats"][0] < .01 and out["all"]["right"][3] == sum((q["teach"] >= 0).sum() for q in z)
    assert out["the same walk under two standing instructions, any two"]["right"][0] == (1. if out["the same walk under two standing instructions, any two"]["right"][3] else 0.)
    assert sum(out[k]["right"][3] for k in ("in view", "must remember it", "explores")) == out["all"]["right"][3]


def test_the_instruction_alone(cfg, world, watcher, monkeypatch):
    """Right after a reward, one thing is asked for, then another, from one and the same past: the exam's passes answer as the living agent does, copied at that very moment. An agent that doesn't hear the instruction gives
    the same command twice, and is never right twice. (Every memory asked, no noise, and the values written in the context role in both.)"""
    import examine as EX
    g, t = "maze-v2:2:23", 82
    rows, ep = json.loads(EX.PANEL.read_text())[g][str(t)], next(e for e in D.load_split(cfg)["dev"] if e.key == g)
    f, k = D.episode_fields(ep), world.denoiser.k_max
    assert float(f["rewards"][t - 1]) == 1 and all(int(LE.facts()[g]["teach"][t, r[i]]) == r[2 + i] for r in rows for i in (0, 1))
    motor = copy.deepcopy(watcher.motor)
    remember = motor.remember
    monkeypatch.setattr(motor, "remember", lambda fields, store, seen, **_: remember(fields, store, seen, every=True))
    monkeypatch.setattr(M, "context_noise", lambda parts, tau, gen=None: tuple(tau * z for z in parts)), monkeypatch.setattr(torch, "randn_like", torch.zeros_like)
    monkeypatch.setattr(M, "shortcut_levels", lambda shape, *_, **__: (torch.full(shape, cfg["shortcut"]["context_signal"], device=DEV), torch.full(shape, k.bit_length() - 1, device=DEV)))
    got = EX.turned((world, cfg, motor, None), [ep], {g: {str(t): rows}})
    s, looks = LE.Lessons([ep], 1, P, 1, None, cfg["data"]["corpora"]), []
    while len(looks) <= t:
        looks += s.next(min(64, t + 1 - len(looks)))["fixation"][0, P:].tolist()                  # (the exam's own looks)
    agent = LV.Agent(world, cfg, motor, LV.Eye(world, cfg, EYE), 1, t + 1, 0)
    for u in range(t + 1):
        x = [on(z[None]) for z in (f["observations"][u], f["rewards"][u - 1] if u else torch.tensor(0.), f["geometry"][u])]
        go = lambda who, colour: who.step(*x, on(colour[None]), forced=on(f["actions_taken"][u:u + 1].long()), look=on(looks[u]))[1][0].float().cpu().numpy()
        if u == t:
            again = {o: go(copy.deepcopy(agent, {id(z): z for z in (world, motor, cfg, agent.eye)}), LE.facts()[g]["colours"][o]) for r in rows for o in r[:2]}
        go(agent, f["asked"][u])
    for r, q in zip(rows, got, strict=True):
        want = np.stack([again[r[0]], again[r[1]]])
        assert (q["maze"], q["t"], q["age"], q["truth"]) == (g, t, r[4], tuple(r[2:4]))
        gap = np.linalg.norm(np.array(q["logits"]) - want) / np.linalg.norm(want)
        print(f"passes against the living agent: {gap:.1e} apart; one instruction against the other: {np.linalg.norm(want[0] - want[1]) / np.linalg.norm(want):.1e}")
        assert gap < within(2e-3, .06) and np.linalg.norm(want[0] - want[1]) > within(3, 1) * np.linalg.norm(np.array(q["logits"]) - want)
    deaf, right = ([{**q, "logits": [[9. * (a == q["truth"][i]) for a in range(6)] for i in pick]} for q in got] for pick in ((0, 0), (0, 1)))
    assert EX.turning(deaf)["both right, all pairs"][0] == 0 and EX.turning(deaf)["leans the right way, all pairs"][0] == .5
    assert EX.turning(right)["both right, all pairs"][0] == EX.turning(right)["leans the right way, all pairs"][0] == 1
