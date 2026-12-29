"""The dream step for a camera, and what reads it. Real recorded mazes; AP1.6's package with the pilot's weights lent to it (20261227_ap16_mazes/card.py), so that its memory is worth asking.

    bash run_tests.sh [WORDS]          # on the processor, by the kernels' formulas (AW1.6's processor.py), on two threads
    bash run_tests.sh card [WORDS]     # on the card, when it is free
"""
import copy, sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dream as DR
from dream import D, M, P, SP, TR, torch
import reading as RE
from aw16 import settings
from card import lend

CARD = torch.cuda.is_available()
if not CARD:
    import processor  # noqa: F401  (it puts the formulas in the kernels' place)
    torch.set_num_threads(2)
DEV = torch.device("cuda" if CARD else "cpu")
within = lambda exact, rounded: rounded if CARD else exact               # how far apart two equal things may lie, here
on = lambda x: torch.as_tensor(x, device=DEV)


@pytest.fixture(scope="module")
def world():
    torch.manual_seed(0)
    cfg = settings()
    m = M.M0(cfg)
    lend(m)
    m.denoiser.place.fields.join(10 ** 9)
    return m.to(DEV).eval().requires_grad_(False), cfg


@pytest.fixture(scope="module")
def two(world):
    """Two mazes, one of each size, and a life of 12 steps in them."""
    eps = D.load_split(world[1])["dev"]
    rec = RE.Recorded([eps[0], next(e for e in eps if len(np.unique(D.episode_fields(e)["asked"], axis=0)) > 3)], DEV)
    life = DR.Life(*world, 2, 40, 5)
    for t in range(12):
        life.see(*rec.senses(t))
        if t < 11:
            life.act(on(rec.commands[:, t]))
    return rec, life


def state(z):
    """Everything that a life carries on."""
    st = z.memory
    return [z.foreseen, z.record, z.tokens, *(x for kv in z.cache["kv"] for x in kv), *(getattr(c, f) for c in z.carry for f in c.__dataclass_fields__),
            *(getattr(st, k)[:, :st.t] for k in st.ROWS), st.value[:, :, :st.t], st.key[:, :st.t], st.kin[:, :st.t]]


def test_the_body_moves_as_it_did():
    """The recorded motions, carried out one after the other, lead the camera along the recorded way, to the millimetre; and the geometry made from it is the recorded one."""
    rec = RE.Recorded(D.load_split(settings())["dev"][:3], DEV)
    at, rot = rec.camera(0)
    for t in range(1, 200):
        at, rot = DR.moved(at, rot, rec.motion(t))
        assert np.abs((at - rec.cam[:, t])[:, :2]).max() < 1e-3 and np.abs(rot - rec.rot[:, t]).max() < 1e-3
        g = SP.camera(*rec.camera(t), SP.point(rec.places[:, t])[..., 3].double().numpy(), DR.FOCAL, DR.CENTRE, 7)
        assert np.abs(g[:, :-SP.MOTION] - rec.places[:, t, :-SP.MOTION].numpy()).max() < 1e-3


def test_a_life_is_what_training_was(world, monkeypatch):
    """A recorded maze lived a frame at a time, against the trainer's way of going through it, block by block (train.live), with the same looks: the same beliefs before every frame, across the 64th step, and the same
    memory."""
    (m, cfg), T_ = world, 70
    monkeypatch.setattr(M, "context_noise", lambda parts, tau, gen=None: tuple(tau * z for z in parts))
    ep = next(e for e in D.load_split(cfg)["dev"] if D.episode_fields(e)["rewards"][:60].sum() > 0)
    rec, z, want = RE.Recorded([ep], DEV), DR.Life(m, cfg, 1, T_, 5), []
    looks = [z.look() for _ in range(T_)]
    monkeypatch.setattr(z, "look", lambda: looks[z.memory.t - P])
    c = TR.tensors(D.gather([ep], [[(0, 1, t, *looks[t][0, 0].tolist()) for t in range(T_)]], None), DEV)
    with torch.no_grad(), TR.autocast(DEV, cfg):
        q = m.perception(c["frames"], c["fixation"])
        record, after = m.record.scan(q.p, c["first"], m.record.zero(1, DEV))
        before, _, st = TR.live(m, cfg, c, q, m.belief.percept_embed(q, after), record.cpu(), torch.Generator(DEV))
    for t in range(T_):
        want.append(z.foreseen[0, 0].float())
        z.see(*rec.senses(t))
        z.act(on(rec.commands[:, t]))
    gap = (torch.stack(want)[1:] - before[0, 1:].float()).norm(dim=-1) / before[0, 1:].float().norm(dim=-1)
    print(f"a frame at a time against block by block: beliefs at most {float(gap.max()):.1e} apart (before the 64th step {float(gap[:63].max()):.1e})")
    assert gap.max() < within(2e-3, .06) and rec.rewards[0, :T_].sum() > 0
    st.rekey(m.denoiser.place.fields, st.t)
    for k in ("codes", "there", "value", "quality", "point", "look", "sharp", "key", "kin"):                     # (but for what the last moment still waits for)
        x, y = ((q.movedim(2, 1) if k == "value" else q)[:, P:P + T_ - 1].float() for q in (getattr(z.memory, k), getattr(st, k)))
        assert (x - y).abs().max() < within(.01, .1) * max(1, y.abs().max()), k


def test_a_dream_told_everything_is_life(world, two, monkeypatch):
    """If what it draws is what was really there (the views, the motion, the distances, the reward), a dream leaves the agent exactly as life does: its belief, its record, what it keeps of the last frames, and its memory,
    number for number, across the renewal of what Mamba may ask. So a dreamt step differs from a real one by what is drawn, and by nothing else."""
    (m, cfg), (rec, life) = world, two
    monkeypatch.setattr(M, "context_noise", lambda parts, tau, gen=None: tuple(tau * z for z in parts))
    a, b = life.fork(20, 1), life.fork(20, 1)
    a.EVERY = b.EVERY = 16
    now = {}

    def drawn(den, act, told, fix, cache, pos, cfg_, gen, place):
        x = m.perception(rec.frame(now["t"])[:, None], fix)
        return x.parts()
    monkeypatch.setattr(M, "sample", drawn), monkeypatch.setattr(m.movement, "sample", lambda *_: on(rec.motion(now["t"])).float())
    monkeypatch.setattr(m.distance, "forward", lambda p: SP.point(on(rec.places[:, now["t"]]))[:, None, :, 3].log())
    monkeypatch.setattr(m.outcome, "bin_value", m.outcome.bin_value.clone())
    monkeypatch.setattr(torch, "multinomial", lambda chances, n, generator=None: m.outcome.bin_of(on(rec.rewards[:, now["t"]]))[:, None])
    for i in range(2):                                                   # (the bins of 0 and 1 hold those very values)
        m.outcome.bin_value[m.outcome.bin_of(torch.tensor(float(i), device=DEV))] = float(i)
    for t in range(12, 20):
        now["t"] = t
        a.act(on(rec.commands[:, t - 1])), b.act(on(rec.commands[:, t - 1]))
        a.see(*rec.senses(t)), b.dream(on(rec.asked[:, t]))
        assert np.abs(b.camera[0] - rec.cam[:, t])[:, :2].max() < 1e-3
        for x, y in zip(state(a), state(b), strict=True):
            assert float((x.float() - y.float()).abs().max()) <= within(2e-3, .1) * max(1., float(x.float().abs().max())), t


def test_a_dream_leaves_life_alone(world, two):
    """What it dreams stays in its own copies; two dreams from one moment with one seed are the same, and with two seeds are not."""
    rec, life = two
    before, runs = [x.clone() for x in state(life)], []
    for seed in (3, 3, 4):
        z = life.fork(3, seed)
        for t in range(12, 15):
            z.act(on(rec.commands[:, t - 1]))
            got = z.dream(on(rec.asked[:, 11]))
        runs.append((got["drawn"], z.camera[0]))
        assert 0 <= float(got["chance"].min()) and float(got["chance"].max()) <= 1 and got["drawn"].shape == (2, 63, 63, 3) and 0 <= float(got["drawn"].min()) <= float(got["drawn"].max()) <= 1
    assert all(torch.equal(x, y) for x, y in zip(before, state(life), strict=True)) and life.memory.t == P + 12
    assert torch.equal(runs[0][0], runs[1][0]) and np.array_equal(runs[0][1], runs[1][1]) and not torch.equal(runs[0][0], runs[2][0])


def test_what_is_drawn_is_what_training_draws(world, two, monkeypatch):
    """The first pass of a drawing, one frame that comes after a life lived step by step, against the trainer's pass over the last nine frames at once, the last of them still pure noise: the same view, to a few
    thousandths. And every pass that draws a frame asks the memory anew."""
    (m, cfg), (rec, _), den = world, two, world[0].denoiser
    monkeypatch.setattr(M, "context_noise", lambda parts, tau, gen=None: tuple(tau * z for z in parts))
    z, told, views = DR.Life(m, cfg, 2, 40, 5), [], []
    for t in range(12):
        with torch.no_grad(), TR.autocast(DEV, cfg):
            told.append(z.told(torch.float32))
            z.see(*rec.senses(t))
            views.append(m.perception(rec.frame(t)[:, None], z.c["fixation"]))
        z.act(on(rec.commands[:, t]))
    with torch.no_grad(), TR.autocast(DEV, cfg):
        st, noise, somewhere = z.memory, [torch.randn(2, 1, *q, device=DEV, generator=torch.Generator(DEV).manual_seed(1)) for q in ((M.N, 16), (M.G, 64), (8,))], 1 + 0 * z.one[..., None].expand(-1, -1, 2)
        told.append(z.told(torch.float32)), st.rekey(den.place.fields, st.t)
        ask = DR.Reads(den.place, st, z.lane, z.one * st.t, on(rec.places[:, 12:13]), z.one, z.one, st.t)
        pass_ = lambda x, signal: den.step(x, z.code(signal), z.command, told[-1], somewhere, z.cache, on(rec.places[:, 12:13]), place=ask)[0]
        alone = pass_(noise, 0)
        x = [torch.cat([*(z.tau * v.parts()[i].float() for v in views[4:]), noise[i]], 1) for i in range(3)]
        row, nine = torch.arange(4, 13, device=DEV).expand(2, -1) + P, z.one.expand(-1, 9)
        run = M.PlaceRun(den.place, st, z.lane.expand(-1, 9), row, on(rec.places[:, 4:13]), nine, nine, st.t)
        whole = den(x, torch.cat([z.code(cfg["shortcut"]["context_signal"]).expand(-1, 8), z.code(0)], 1), on(rec.commands[:, 3:12]), tuple(torch.cat([q[i] for q in told[4:]], 1) for i in (0, 1)),
                    torch.cat([*(v.fix for v in views[4:]), somewhere], 1), nine, nine == 1, on(rec.places[:, 4:13]), run)
        for i in (0, 2):
            gap = float((alone[i][:, 0].float() - whole[i][:, -1].float()).norm() / whole[i][:, -1].float().norm())
            print(f"one frame alone against the whole stretch: {gap:.1e} apart")
            assert gap < within(5e-3, .06)
        ask = DR.Reads(den.place, st, z.lane, z.one * st.t, on(rec.places[:, 12:13]).flip(0), z.one, z.one, st.t)
        lost = den.step(noise, z.code(0), z.command, told[-1], somewhere, z.cache, on(rec.places[:, 12:13]).flip(0), place=ask)[0]
        assert float((lost[0].float() - alone[0].float()).norm() / alone[0].float().norm()) > .05                 # (and the view does hang on where the camera stands)
        reads = dict(ask.reads)
        pass_([q + 1 for q in noise], 4)
        assert len(reads) == cfg["memory"]["stores"] and all(not torch.equal(reads[k], ask.reads[k]) for k in reads)


def test_forgetting_and_remembering_another(world, two):
    """With another maze's moments in the place of its own, all that is remembered is the other's, for the denoiser and for Mamba; its belief, its record and its last frames are still its own."""
    _, life = two
    z = life.fork(2, 1)
    z.recall(np.array([1, 0]))
    st, mine = z.memory, life.memory
    assert torch.equal(st.point[0, P:P + 12], mine.point[1, P:P + 12]) and torch.equal(st.value[:, 1, P:P + 12], mine.value[:, 0, P:P + 12]) and torch.equal(st.codes[1, P:P + 12], mine.codes[0, P:P + 12])
    assert torch.equal(z.carry[0].ssm, life.carry[0].ssm) and torch.equal(z.record, life.record) and not torch.equal(z.carry[-1].what, z.carry[-1].what.flip(0))


def test_a_source_left_as_life_left_it(world, two):
    """A dream may go on taking some of its past from life alone: that source doesn't change, whatever it dreams, and the others do. With all four, each of its pictures is the one that it would draw in one jump from the
    moment it closed its eyes."""
    rec, life = two
    now = lambda z: dict(memory=(z.memory.world >= 0).sum(), window=z.cache["kv"][0][0].float().sum(), record=z.record.sum(), belief=z.carry[0].ssm.sum())
    for lived in ((), *((x,) for x in DR.SOURCES), DR.SOURCES):
        z, jump, last = life.fork(10, 1, lived), life.fork(10, 1), P + 11
        jump.act(on(rec.commands[:, 11]))
        for t in range(12, 20):                                          # (long enough for the last real moment to leave the window of four, and be asked)
            z.act(on(rec.commands[:, t - 1]))
            if t == 12:
                before = now(z)
            place = (*rec.camera(t), rec.motion(t))
            jump.command, jump.memory.t = z.command, z.memory.t
            z.dice.manual_seed(t), jump.dice.manual_seed(t)
            got, straight = z.dream(on(rec.asked[:, 11]), camera=place)["expected"], jump.imagine(on(rec.places[:, t]))
        assert {k for k, v in now(z).items() if torch.equal(v, before[k])} == set(lived)
        assert torch.equal(z.memory.codes[:, last], life.memory.codes[:, last]) == torch.equal(z.memory.there[:, last], life.memory.there[:, last]) == ("memory" in lived)
        gap = float((got - straight).abs().max())
        print(f"{'+'.join(lived) or 'nothing'} from life: at most {gap:.1e} from the picture drawn in one jump")
        assert (gap < within(1e-5, .02)) == (len(lived) == 4)


def test_what_is_dreamt_can_be_doubted(world, two):
    """Filed in doubt, a dreamt moment is worth what training gives to a pass from pure noise; a moment that was lived keeps what it was worth. All else is as in any dream."""
    rec, life = two
    for doubted in (False, True):
        z = life.fork(3, 1, doubted=doubted)
        for t in (12, 13):
            z.act(on(rec.commands[:, t - 1])), z.dream(on(rec.asked[:, 11]))
        q = z.memory.quality[:, P:P + 14].exp()
        assert torch.allclose(q[:, :12], torch.full_like(q[:, :12], .8875)) and torch.allclose(q[:, 12:], torch.full_like(q[:, 12:], .1 if doubted else .8875)) and (z.memory.world[:, P:P + 14] == 1).all()


def test_the_measures(two):
    """A picture against itself has no error and a likeness of 1; a small shift of the body is read as such; the recorded body never stands in a wall, and one step outside the maze is one."""
    rec, t = two[0], 30
    read = lambda *x: {k: v.cpu().numpy() if torch.is_tensor(v) else v for k, v in RE.measured(*x).items()}
    real = rec.frame(t)[..., :3].float() / 255
    got = dict(drawn=real, expected=(real + .1).clamp(0, 1))
    z = read(got, rec.camera(t), rec, t)
    assert (z["drawn error"] == 0).all() and np.allclose(z["drawn likeness"], 1, atol=1e-5) and (z["expected error"] > .001).all() and (z["expected likeness"] < 1).all()
    assert (z["off"] == 0).all() and (z["turned"] == 0).all()
    at, rot = rec.camera(t)
    z = read(got, DR.moved(at, rot, np.array([[.3, .4, .1]] * 2)), rec, t)
    assert np.allclose(z["off"], .5, atol=1e-6) and np.allclose(z["turned"], np.degrees(.1), atol=1e-4)
    assert not any(read(got, rec.camera(u), rec, u)["walled"].any() for u in range(0, 1001, 50))
    assert read(got, (at + [100., 0, 0], rot), rec, t)["walled"].all()


def test_the_reading(world, tmp_path, capsys):
    """Both readings, in small, from the lives to their tables. Nothing of what really followed reaches a dream, beyond what it is told: with other pictures, other rewards and another way after the start, a dream left
    to itself stays the same."""
    eps = [e for e in D.load_split(world[1])["dev"][:6] if RE.size(e) == 9][:2]
    short, long = (dict(RE.PRACTICE, starts=(8, 12), steps=3), dict(RE.PUBLISHED, starts=(9,), steps=4))
    whole, films = RE.follow(*world, eps, 1, **short)
    assert whole["by itself"]["off"].shape == (2, 3, 2) and whole["really"]["paid"].shape == (2, 3, 2) and np.stack(films["by itself"]).shape == (3, 2, 63, 63, 3) == np.stack(films["really"]).shape
    assert (whole["told its place"]["off"] < 1e-6).all() and whole["by itself"]["off"].max() > 1e-4 and "awake, one step ahead" not in whole
    RE.save(tmp_path / "short.npz", [(eps, whole, films)], short["starts"])
    real, start = RE.Recorded.__init__, 9

    def tampered(self, *a):
        real(self, *a)
        self.frames[:, start + 1:], self.rewards[:, start + 1:], self.places[:, start + 1:] = 7, 1., self.places[:, :1]
        self.cam[:, start + 1:], self.rot[:, start + 1:] = self.cam[:, :1], self.rot[:, :1]
    runs = [RE.follow(*world, eps, 1, **dict(long, kinds=tuple(RE.KINDS)))]
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(RE.Recorded, "__init__", tampered)
        runs.append(RE.follow(*world, eps, 1, **dict(long, kinds=("by itself",))))
    assert all(np.array_equal(x, y) for x, y in zip(runs[0][1]["by itself"], runs[1][1]["by itself"], strict=True)) and np.array_equal(runs[0][0]["by itself"]["chance"], runs[1][0]["by itself"]["chance"])
    assert (runs[0][0]["told its heading"]["turned"] < 1e-5).all() and runs[0][0]["awake, one step ahead"]["expected error"].shape == (1, 4, 2)
    assert not np.array_equal(runs[0][0]["told its place"]["expected error"], runs[0][0]["told its place, another maze's memory"]["expected error"])
    RE.save(tmp_path / "long.npz", [(eps, *runs[0])], long["starts"])
    RE.table(tmp_path / "short.npz"), RE.table(tmp_path / "long.npz")
    RE.film(tmp_path / "long.npz", str(tmp_path / "long.mp4"))
    assert (tmp_path / "long.mp4").stat().st_size > 1000
    print(capsys.readouterr().out)
