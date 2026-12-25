"""Before any training (Codex's list in ../20261224_maze_motor_review/MOTOR.md, and ours).

    PYTHONPATH=.:../20261222_maze_3d MAMBA_DETERMINISTIC=1 python -P -m pytest -q -c /dev/null --rootdir . test_motor.py      # needs the GPU
"""
from dataclasses import fields
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F
import yaml

import lessons as L
import train as T
from motor import Motor, body
from saccade import data as D, model as M, space as SP
from world import DEV, Seen, World

CFG = yaml.safe_load((Path(__file__).parent / "motor.yaml").read_text())
P, S = 8, 64


@pytest.fixture(autouse=True)
def room():
    yield
    torch.cuda.empty_cache()


@pytest.fixture(scope="module")
def world():
    return World(CFG["world"]["checkpoint"], 0)


@pytest.fixture(scope="module")
def games(world):
    return L.recorded(world.cfg, "monitor")


@pytest.fixture(scope="module")
def motor(world):
    """Its zero-started parts moved: every path is open."""
    torch.manual_seed(0)
    m = Motor(CFG, world.cfg).to(DEV)
    with torch.no_grad():
        for p in m.parameters():
            p.add_(torch.randn_like(p) * 0.02)
    return m


@pytest.fixture
def quiet(monkeypatch):
    """The world's context pass without its noise, so that two ways of cutting time can be compared."""
    monkeypatch.setattr(M, "context_noise", lambda parts, tau, gen=None: tuple(tau * x for x in parts))


def lived(world, games, chunks, n=1):
    """n games after `chunks` chunks: the state, and the next chunk with its looks."""
    streams, s = L.Lessons(*games, n, P, 0, True), world.begin(n, (chunks + 2) * S)
    for k in range(chunks + 1):
        c = T.tensors(streams.next(S))
        c["fixation"][:, P:] = torch.randint(1, 8, c["fixation"][:, P:].shape, device=DEV, generator=torch.Generator(DEV).manual_seed(k))
        if k:
            c["fixation"][:, :P] = last
        last = c["fixation"][:, -P:].clone()
        if k < chunks:
            world(c, s), world.act(c, s)
    return s, c


def copy(s):
    return type(s)(M.carry_rows(s.carry, torch.arange(len(s.cache), device=DEV)), s.cache.clone(), s.record.clone(), s.store.clone(s.store.world.shape[1]))


def when(seen, a, b):
    """The same frames, a to b alone."""
    cut = lambda k, v: v[:, a:b] if torch.is_tensor(v) else [tuple(None if z is None else z[:, a:b] for z in q) for q in v] if k == "layers" else v
    return Seen(**{f.name: cut(f.name, getattr(seen, f.name)) for f in fields(Seen)})


def near(a, b, tolerance=0.02):
    a, b = a.float(), b.float()
    assert (a - b).abs().max() <= tolerance * b.abs().max().clamp(min=1e-6), float((a - b).abs().max() / b.abs().max())


def decide(world, motor, c, s, **how):
    seen = world(c, s, torch.Generator(DEV).manual_seed(1))
    with torch.no_grad():
        return seen, *motor(seen, s.store, T.goals(world, c, CFG["motor"]["goal_depths"]), every=True, **how)[:2]


def test_games_asked_again_follow_the_official_rule(games):
    """Asked for what they were really asked, the recorded games give back their own rewards and instructions."""
    for ep in games[0]:
        f = {k: v.numpy() for k, v in games[1][ep.key].items()}
        real = iter([(t + 1, g) for t, g in enumerate(f["goal"][1:]) if g != f["goal"][t] or f["touched"][t] >> f["goal"][t] & 1])

        class Recorded:
            def choice(self, options):
                t, g = next(real)
                assert g in options
                return g
        goal, reward = L.asked(f["touched"], len(np.unique(f["colours"], axis=0)), f["goal"][0], Recorded())
        assert np.array_equal(goal, f["goal"]) and np.array_equal(reward[1:], D.episode_fields(ep)["rewards"].numpy())


def test_lessons_are_the_corpus_and_the_teacher(games):
    ours, theirs, played = L.Lessons(*games, 3, P, 5, False), D.Streams(games[0], 3, P, 5, None), {}
    for _ in range(17):                                                  # past the first game's end
        played |= ours.games
        a, b = ours.next(S), theirs.next(S)
        played |= ours.games
        assert all(np.array_equal(a[k], b[k]) for k in b)
        for i, j in zip(*np.nonzero(a["valid"])):
            f, t = played[int(a["world"][i, j])], a["ts"][i, j]
            assert a["teach"][i, j] == (f["teach"][t, f["goal"][t]] if t < len(f["teach"]) else L.NONE)
            assert np.array_equal(a["felt"][i, j, -3:], f["colours"][f["goal"][t]])


def test_a_game_read_again_is_asked_again(games):
    one = [e for e in games[0] if D.episode_fields(e)["size"] == 15][0]
    s = L.Lessons([one], games[1], 1, P, 0, False)
    first = s.games[1]["goal"]
    for _ in range(16):
        s.next(S)
    assert np.array_equal(first, games[1][one.key]["goal"].numpy()) and not np.array_equal(first, s.games[2]["goal"]) and s.games[2]["goal"].max() < 6


def test_it_reads_the_world_s_own_keys(world, games):
    """The lighting token has no place, like the motor's: its attention, made again from what the motor is given, is what the world computed."""
    s, c = lived(world, games, 1)
    asked, got, hooks = {}, {}, []
    for i, b in enumerate(world.m.denoiser.blocks):
        hooks += [b.attn.qkv.register_forward_hook(lambda m, x, y, i=i: asked.__setitem__(i, y.detach())),
                  b.attn.out.register_forward_pre_hook(lambda m, x, i=i: got.setdefault(i, x[0].detach()) is None or None)]       # (the coarse frame's tokens come first)
    seen = world(c, s)
    for h in hooks:
        h.remove()
    for i, (b, (k, v, ok)) in enumerate(zip(world.m.denoiser.blocks, seen.layers)):
        q = b.attn.qn(asked[i].unflatten(-1, (3, 4, 64))[:, P:, M.N + M.G, 0])[:, :, :, None].float()               # [B, S, H, 1, 64]
        q = M.rope(q, seen.turn[:, :, None]) if b.temporal else q
        own = k.shape[3] - seen.tokens
        see = torch.ones(k.shape[3], dtype=torch.bool, device=DEV)
        see[own + seen.glimpse.start:own + seen.glimpse.stop] = False
        see = see.expand(*k.shape[:2], -1) if ok is None else ok & see
        w = (q @ k.float().transpose(-1, -2) / 8).masked_fill(~see[:, :, None, None], -torch.inf).softmax(-1)
        near((w @ v.float())[..., 0, :].flatten(-2), got[i][:, P:, M.N], 0.03)


def test_the_world_hears_nothing_from_the_motor(world, motor, games):
    s, c = lived(world, games, 1)
    before = {k: v.clone() for k, v in world.m.state_dict().items()}
    seen = world(c, s)
    loss = motor(seen, s.store, T.goals(world, c, CFG["motor"]["goal_depths"]))[0].square().mean()
    loss.backward()
    assert all(p.grad is None for p in world.m.parameters()) and all(torch.equal(v, before[k]) for k, v in world.m.state_dict().items())
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in motor.parameters())
    motor.zero_grad(set_to_none=True)


def test_nothing_comes_from_later(world, motor, games):
    s, c = lived(world, games, 1)
    k, other = P + 40, {q: v.clone() for q, v in c.items()}
    for q in ("frames", "reward", "felt", "position", "fixation"):
        other[q][:, k + 1:] = other[q][:, k + 1:].flip(1)
    other["action"][:, k:] = 5 - other["action"][:, k:]                  # its own command at that frame, too
    other["prev_action"][:, k + 1:] = 5 - other["prev_action"][:, k + 1:]
    _, a, first = decide(world, motor, c, copy(s))
    _, b, first_b = decide(world, motor, other, copy(s))
    near(a[:, :41], b[:, :41], 0.002), near(first[:, :41], first_b[:, :41], 0.002)
    assert (a[:, 41:] - b[:, 41:]).abs().max() > 0.01


def test_the_first_guess_has_not_seen_the_look(world, motor, games):
    s, c = lived(world, games, 1)
    other = {q: v.clone() for q, v in c.items()}
    other["fixation"][:, -1] = 8 - other["fixation"][:, -1] + (other["fixation"][:, -1] == 4)
    _, a, first = decide(world, motor, c, copy(s))
    _, b, first_b = decide(world, motor, other, copy(s))
    near(first[:, -1], first_b[:, -1], 0.002)
    assert (a[:, -1] - b[:, -1]).abs().max() > 0.002


def test_one_at_a_time_is_all_at_once(world, motor, games, quiet):
    """Life (a chunk of one new frame, the command given afterwards) against lessons (64 at once): the world's side and the motor's."""
    s, c = lived(world, games, 1)
    alone, looks = copy(s), T.goals(world, c, CFG["motor"]["goal_depths"])
    seen = world(c, s)
    with torch.no_grad():
        logits, guess, _ = motor(seen, s.store, looks, every=True)
        cold = [motor(when(seen, 0, 4), s.store, looks[:, :4], every=True)]
        past = cold[0][2]                                                # (the motor's own last frames start empty in both)
        for t in range(12):
            piece = {q: v[:, t:t + P + 1].clone() for q, v in c.items()}
            did = piece["action"][:, -1].clone()
            piece["action"][:, -1] = 0
            one = world(piece, alone)
            world.act(piece, alone, did)
            near(one.after[:, 0], seen.after[:, t]), near(one.before[:, 0], seen.before[:, t])
            for (_, v1, _), (_, v, _) in zip(one.layers, seen.layers):   # (the keys' angles count from each chunk's start; the logits below compare them)
                near(v1[:, 0, :, -seen.tokens:], v[:, t, :, -seen.tokens:], 0.05)
            near(alone.store.value[:, :, alone.store.t - 1], s.store.value[:, :, alone.store.t - 1], 0.06)
            if t >= 4:
                a, b, past = motor(one, alone.store, looks[:, t:t + 1], past, every=True)
                near(a[:, 0], logits[:, t], 0.05), near(b[:, 0], guess[:, t], 0.05)


def test_a_score_is_what_it_is_said_to_be(world, motor, games):
    s, c = lived(world, games, 1)
    seen, h = world(c, s), torch.randn(S, 8, 256, device=DEV)
    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
        mem = motor.remember(seen, s.store, False)
        look, now = motor.look(T.goals(world, c, CFG["motor"]["goal_depths"])), motor.situation((seen.after - motor.belief_mean) / motor.belief_std)
        ask, given = motor.asks["0"], torch.cat([look, now], -1).flatten(0, 1)
        fused, w = ask(h, mem, given), []
        near(ask(h, mem, given, w), fused, 1e-6)                         # (reading the attention changes nothing)
        q, x = ask.question(h, mem, given).float(), ask.norm(h)
        key, i = mem.key.float(), slice(1, None)
        want = ask.want(x).unflatten(-1, (4, 32)).float()
        like = [torch.einsum("fnd,fthd->fhtn", key[:, 0, i, a], given[:, None, None, b] + want[..., b]) / 16 for a, b in ((slice(32, 48), slice(0, 16)), (slice(48, 64), slice(16, 32)))]
        by_key = lambda j: torch.einsum("fhnd,fthd->fhtn", key[:, :, j, :32], ask.ask(x).float().unflatten(-1, (4, 32))) / 32 ** 0.5
        score = by_key(i) + sum(16 * ask.care[p].view(1, 4, 1, 1) * (l - ask.enough[p].view(1, 4, 1, 1)) for p, l in enumerate(like))
        fused = q @ key.transpose(-1, -2)
        fused, by_hand = fused[..., 1:] - fused[..., :1], score - by_key(slice(0, 1)) - mem.bulk.view(-1, 1, 1, 1)                  # against the empty answer
        ok = (key[:, 0, 1:, 66] == 0)[:, None, None].expand_as(score)
    assert (fused - by_hand)[ok].abs().max() < 1.5 and (fused - by_hand)[ok].square().mean().sqrt() < 0.15     # nats, of scores up to 76: half precision
    assert w[0].masked_select(~F.pad(ok, (1, 0), value=True)).max() == 0 and torch.allclose(w[0].sum(-1), torch.ones_like(w[0][..., 0]), atol=1e-3)


def test_memories_are_its_own_past(world, motor, games):
    """Only this maze's rows before the frame; and a place from here is where the depth sensor says."""
    streams, s = L.Lessons(*games, 2, P, 0, True), world.begin(2, 1200)
    for k in range(16):                                                  # into the second maze of each stream
        c = T.tensors(streams.next(S))
        s.store.room(S, P)
        seen = world(c, s)
        world.act(c, s)
    assert (c["ts"][:, P:] == 0).any() and (seen.row >= seen.start).all()
    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
        mem = motor.remember(seen, s.store, False)
        few = motor.remember(when(seen, 60, 64), s.store, True, since=5) # (the judge's cut: the last five frames alone, and "nothing" weighed for as many)
    age = seen.row[:, 60:].flatten()[:, None] - few.at[0]
    assert few.key.shape[2] == 1 + 5 * 81 and age[few.key[:, 0, 1:, 66] == 0].max() == 5 and torch.allclose(few.bulk.exp(), torch.tensor(5 * 81 / 5120, device=DEV))
    row, cell, here = mem.at
    ok, now, start = mem.key[:, 0, 1:, 66] == 0, seen.row.flatten()[:, None], seen.start.flatten()[:, None]
    lane = torch.arange(2, device=DEV).repeat_interleave(S)[:, None]
    assert ((row < now) & (row >= start) & (s.store.world[lane, row] == c["world"][:, P:].flatten()[:, None]))[ok].all()
    assert not ok[(now == start)[:, 0]].any()                            # a maze's first frame remembers nothing
    far = s.store.point[lane, row, cell][..., :3]
    near(here.norm(dim=-1), (far - SP.eye(seen.pose.flatten(0, 1))[:, None]).norm(dim=-1), 1e-5)                                   # to the millimetre, 100 m away
    x, g = SP.point(seen.pose[:, -1]), seen.pose[:, -1]
    here = torch.einsum("bij,bnj->bni", body(g), x[..., :3] - SP.eye(g)[:, None])
    near(here[..., 0], x[..., 3], 1e-4)
    assert (here[:, 40, 1:].abs() < 0.05 * x[:, 40, 3:]).all() and (here[:, 36, 1] > 0).all() and (here[:, 4, 2] > here[:, 76, 2]).all()     # centre, left column, top above bottom


def test_simulator_a_game_played_is_a_lesson(world, motor, tmp_path):
    """What it lived is what it will learn from: pictures, places, commands, what was asked and paid, and the teacher's word."""
    from play import play
    rows = play(world, motor, CFG["motor"]["goal_depths"], [(9, 20000000), (15, 20000001)], 24, drawn=True)
    own = L.keep(rows, tmp_path / "0000")
    c = L.Lessons([e for e, _ in own], {e.key: f for e, f in own}, 2, P, 0, False).next(24)
    for i in range(2):
        r = rows[[k for k in range(2) if np.array_equal(rows[k]["fields"]["observations"][0], c["frames"][i, P])][0]]
        f, a = r["fields"], r["facts"]
        assert np.array_equal(c["frames"][i, P:], f["observations"][:24]) and np.array_equal(c["action"][i, P:], f["actions_taken"])
        assert np.array_equal(c["reward"][i, P + 1:], f["rewards"][:23]) and np.array_equal(c["teach"][i, P:], a["teach"][torch.arange(24), a["goal"][:24].long()])
        assert np.array_equal(c["position"][i, P:], f["geometry"][:24]) and np.array_equal(c["felt"][i, P:, -3:], f["asked"][:24])
        assert (c["teach"][i, P:] < L.NONE).any() and len(f["actions_taken"].unique()) > 1
