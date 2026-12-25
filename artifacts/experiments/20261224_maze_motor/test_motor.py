"""Before any training (Codex's list in ../20261224_maze_motor_review/MOTOR.md, and ours).

    PYTHONPATH=.:../20261222_maze_3d MAMBA_DETERMINISTIC=1 python -P -m pytest -q -c /dev/null --rootdir . test_motor.py      # needs the GPU
"""
from dataclasses import fields, replace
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
from world import DEV, Life, Seen, World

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
            world(c, s)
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


def off(a, b):
    """How far a is from b, over how large b is."""
    return float((a.float() - b.float()).norm() / b.float().norm())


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


def test_its_own_games_come_first_and_are_asked_again(games):
    """A new game is read at once: as it was lived, then asked again. When none is left, recorded games are read; one under way is read to its end."""
    ep = [e for e in games[0] if D.episode_fields(e)["size"] == 15][0]
    own = replace(ep, store=str(D.ROOT / ep.store), key="0000:0")        # (a recorded game under another name)
    s, was = L.Lessons(games[0][:3], games[1], 1, P, 0), games[1][ep.key]["goal"].numpy()
    s.add([(own, games[1][ep.key])], 3)
    read, mine = [], []
    for _ in range(64):
        c = s.next(S)
        read += [g for u, g in sorted(s.games.items()) if u > len(read)]
        mine += c["own"][0, P:].tolist()
    assert [g["own"] for g in read] == [False, True, True, True, False] and mine == [0] * 1001 + [1] * 3003 + [0] * 92
    assert np.array_equal(read[1]["goal"], was) and not np.array_equal(read[2]["goal"], was) and not np.array_equal(read[3]["goal"], read[2]["goal"])


def test_streams_are_spread_over_the_game(games):
    s = L.Lessons(*games, 8, P, 0, spread=0.5)
    for _ in range(40):
        c = s.next(S)
        whole = np.diff(c["ts"][:, P - 1:], axis=1)
        assert ((whole == 1) | (c["ts"][:, P:] == 0)).all() and (c["first"] == (c["valid"] & (c["ts"] == 0))).all()
        assert all((np.diff(w[w >= 0]) >= 0).all() for w in c["world"])
    t = np.sort(c["ts"][:, -1])
    assert t[0] < 200 and t[-1] > 800 and np.diff(t).max() < 250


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


def test_the_kernel_finds_the_world_s_sightings(world, games):
    """Store.candidates against the world's own: the same places seen, in the same order, with the same terms. A point on the line between two cells may fall
    on either side of it."""
    streams, s = L.Lessons(*games, 2, P, 0, True), world.begin(2, 1200)
    for k in range(17):                                                  # into each stream's second maze
        for _ in world.lessons(T.tensors(streams.next(S)), s, 2):
            pass
    st = s.store
    row = torch.arange(st.t - 72, st.t, device=DEV).repeat(2)
    lane = torch.arange(2, device=DEV).repeat_interleave(72)
    pos = torch.from_numpy(np.concatenate([D.position(None, streams.eps[streams.pools[0][w][0]], np.arange(t - 72, t)) for (w, _), (_, t) in zip(streams.cur, [(0, 300), (0, 700)])])).to(DEV)
    a = (lane, row, pos, st.world[lane, row], st.life[lane, row], st.t)
    (src, where, spans, pair), (src_, where_, spans_, pair_) = st.candidates(*a), M.PlaceStore.candidates(st, *a)
    name = lambda src, spans: torch.repeat_interleave(torch.arange(len(spans), device=DEV), spans[:, 1].long()) * 10 ** 9 + src    # who asks, and what
    x, y = name(src, spans), name(src_, spans_)
    both, both_ = torch.isin(x, y), torch.isin(y, x)
    assert len(x) > 5 * 10 ** 4 and (~both).sum() + (~both_).sum() <= 2 + len(x) // 10 ** 6
    assert torch.equal(x[both], y[both_]) and torch.equal(where, where_) and (pair[both] - pair_[both_]).abs().max() < 0.01


def test_the_world_hears_nothing_from_the_motor(world, motor, games):
    s, c = lived(world, games, 1)
    before = {k: v.clone() for k, v in world.m.state_dict().items()}
    seen = world(c, s)
    loss = motor(seen, s.store, T.goals(world, c, CFG["motor"]["goal_depths"]))[0].square().mean()
    loss.backward()
    assert all(p.grad is None for p in world.m.parameters()) and all(torch.equal(v, before[k]) for k, v in world.m.state_dict().items())
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in motor.parameters())
    motor.zero_grad(set_to_none=True)


def test_tokens_are_not_copies(world, motor, games):
    """Given the same view, the first motor's eight tokens became one: 0.1% apart, where these begin with more than half of their size between them."""
    streams = L.Lessons(*games, 2, world.P, 0)
    for _, cc, seen, store in world.lessons(T.tensors(streams.next(16)), world.begin(2, 64), 2):
        with torch.no_grad():
            motor(seen, store, T.goals(world, cc, CFG["motor"]["goal_depths"]))
    assert motor.apart > 0.5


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
    """Life (one frame at a time, streaming, the command given afterwards, the contents of memory kept) against lessons (64 at once): the world's side and the
    motor's, from a maze's first frame on."""
    s, c = lived(world, games, 0, 2)
    looks, life = T.goals(world, c, CFG["motor"]["goal_depths"]), Life(world, 2, 60)
    seen = world(c, s)
    with torch.no_grad():
        logits, guess, _ = motor(seen, s.store, looks, every=True)
        table, past, worst = torch.zeros(2, 60, M.N, 160, device=DEV, dtype=torch.float16), None, 0.
        for t in range(48):
            one = life.see({k: v[:, P + t:P + t + 1].clone() for k, v in c.items() if k != "action"})
            a, b, past = motor(one, life.store, looks[:, t:t + 1], past, every=True, table=table)
            table[:, t:t + 1] = motor.contents(life.store, t, t + 1)
            life.act(c["action"][:, P + t])
            for x, y, least in ((one.after[:, 0], seen.after[:, t], 0.05), (life.store.value[:, :, t], s.store.value[:, :, P + t], 0.01), (a[:, 0], logits[:, t], 0.05),
                                (b[:, 0], guess[:, t], 0.05), *((v1[:, 0, :, -seen.tokens:], v[:, t, :, -seen.tokens:], 0.02) for (_, v1, _), (_, v, _) in zip(one.layers, seen.layers))):
                assert off(x, y) < least, (t, off(x, y), least)          # half precision: lessons cut at another frame differ from themselves by 0.7 to 1.8%
                worst = max(worst, off(x, y))
    print("life against lessons, at worst", worst)


def test_the_eye_looks_alike_in_life_and_lessons(world, games, monkeypatch):
    """The same draws, without the look pass's noise (its context at the clean end): the same looks, but where rounding tips a draw."""
    s, c = lived(world, games, 0, 4)
    draws, life, alike = torch.rand((4, S), dtype=torch.float64, device=DEV, generator=torch.Generator(DEV).manual_seed(0)), Life(world, 4, S), []
    monkeypatch.setattr(world, "context", world.m.denoiser.k_max)
    at = [slice(None)]
    monkeypatch.setattr(torch, "rand", lambda *a, **k: draws[:, at[0]])
    every = world.choose(c, s)
    for t in range(S):
        at[0] = slice(t, t + 1)
        c1 = {k: v[:, P + t:P + t + 1].clone() for k, v in c.items() if k not in ("action", "fixation")}
        one = world.choose(dict(c1, action=c["action"][:, :1] * 0, valid=c["valid"][:, P + t:P + t + 1]), life, 0)
        alike.append((one[:, 0] == every[:, t]).all(-1))
        life.see(dict(c1, fixation=every[:, t:t + 1]), torch.Generator(DEV).manual_seed(0))        # (the lesson's look is followed, so that one tipped draw doesn't change the next)
        life.act(c["action"][:, P + t])
    alike = torch.stack(alike).float()
    print("looks alike", float(alike.mean()))
    assert alike.mean() > 0.9 and len(every.flatten(0, 1).unique(dim=0)) > 5


def test_a_score_is_what_it_is_said_to_be(world, motor, games):
    """Ask's formula, by hand, from its parts; and what is told is the values' average under it."""
    s, c = lived(world, games, 1)
    seen, h, F_, ask, H = world(c, s), torch.randn(S, 16, 256, device=DEV), S, motor.asks["0"], 4
    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
        token, mem, bulk = motor.remember(seen, s.store, False)
        given, w = torch.cat([motor.look(torch.randn(F_, 16, 16, device=DEV)), motor.situation(torch.randn(F_, 16, 256, device=DEV))], -1), []
        told = ask(h, token, mem, given, motor.none, bulk, w)
        x, heads = ask.norm(h), lambda z: z.float().unflatten(-1, (H, -1)).transpose(1, 2)
        q, want, key, value = heads(ask.ask(x)), heads(ask.want(x)), heads(mem.key), heads(mem.value)
    with torch.no_grad():                                                # (in full precision)
        beside = mem.table[mem.idx.clamp(min=0).long(), 128:].float()                                  # each memory's look and situation
        z = q @ key.transpose(-1, -2) / 32 ** 0.5
        for part, d in enumerate((slice(0, 16), slice(16, 32))):
            like = ((given[:, None] + want)[..., d] @ beside[:, None, :, d].transpose(-1, -2)) / 16
            z = z + 16 * ask.care[part].view(1, H, 1, 1) * (like - ask.enough[part].view(1, H, 1, 1))
        nothing = (q * motor.none).sum(-1) / 32 ** 0.5 + bulk.view(-1, 1, 1)
        p = torch.cat([nothing[..., None], z.masked_fill(mem.idx[:, None, None] < 0, -torch.inf)], -1).softmax(-1)
        by_hand = ask.back((p[..., 1:] @ value).transpose(1, 2).flatten(-2))
    assert (p - w[0]).abs().max() < 0.01 and off(told, by_hand) < 0.01
    assert w[0][..., 1:].masked_select((mem.idx < 0)[:, None, None].expand_as(z)).max() == 0


def test_memories_are_its_own_past(world, motor, games):
    """Only this maze's rows before the frame; what each holds is what was seen there and then; and a place from here is where the depth sensor says."""
    streams, s = L.Lessons(*games, 2, P, 0, True), world.begin(2, 1200)
    for k in range(16):                                                  # into the second maze of each stream
        c = T.tensors(streams.next(S))
        s.store.room(S, P)
        seen = world(c, s)
    assert (c["ts"][:, P:] == 0).any() and (seen.row >= seen.start).all()
    with torch.no_grad():
        _, mem, _ = motor.remember(seen, s.store, False)
        _, few, bulk = motor.remember(when(seen, 60, 64), s.store, True, since=5)      # (the judge's cut: the last five frames alone, and "nothing" weighed for as many)
    T_, (point, pose, at_now, _) = s.store.t, mem.geometry
    lane = torch.arange(2, device=DEV).repeat_interleave(S)[:, None]
    row, cell, ok = mem.idx // 81 - lane * T_, mem.idx % 81, mem.idx >= 0
    now, start = seen.row.flatten()[:, None], seen.start.flatten()[:, None]
    assert ((row < now) & (row >= start) & (s.store.world[lane, row.clamp(min=0)] == c["world"][:, P:].flatten()[:, None]))[ok].all() and ok.float().mean() > 0.5
    assert not ok[(now == start)[:, 0]].any() and torch.equal(at_now[:, None], lane * T_ + now)       # a maze's first frame remembers nothing
    assert torch.equal(point[mem.idx[ok].long()], s.store.point[lane.expand_as(row)[ok], row[ok], cell[ok]])
    assert torch.allclose(mem.table[mem.idx[ok].long(), 128:144].float(), motor.look(s.store.look[lane.expand_as(row)[ok], row[ok], cell[ok]]), atol=5e-3)
    age = seen.row[:, 60:].flatten()[:, None] - (few.idx // 81 - torch.arange(2, device=DEV).repeat_interleave(4)[:, None] * T_)
    assert few.idx.shape[1] == 5 * 81 and age[few.idx >= 0].min() >= 1 and age[few.idx >= 0].max() == 5 and torch.allclose(bulk.exp(), torch.tensor(5 * 81 / 5120, device=DEV))
    g = seen.pose[:, -1]
    x = SP.point(g)
    here = (x[..., :3] - SP.eye(g)[:, None]) @ body(g).transpose(1, 2)
    near(here[..., 0], x[..., 3], 1e-4)
    assert (here[:, 40, 1:].abs() < 0.05 * x[:, 40, 3:]).all() and (here[:, 36, 1] > 0).all() and (here[:, 4, 2] > here[:, 76, 2]).all()     # centre, left column, top above bottom


def test_contents_hold_the_glimpse_where_it_fell(world, motor, games):
    s, c = lived(world, games, 0)
    world(c, s)
    with torch.no_grad():
        a = motor.contents(s.store, P, s.store.t)
        s.store.fine[:, P + 10] += 1
        b = motor.contents(s.store, P, s.store.t)
    changed = (a != b).any(-1)[0]                                        # [rows, 81]
    assert changed[10].nonzero()[:, 0].tolist() == sorted(M.window(s.store.fix[0, P + 10]).tolist()) and changed.sum() == 9


def test_simulator_a_game_played_is_a_lesson(world, motor, tmp_path):
    """What it lived is what it will learn from: pictures, places, commands, what was asked and paid, and the teacher's word."""
    from play import play
    rows = play(world, motor, CFG["motor"]["goal_depths"], [(9, 20000000), (15, 20000001)], 24, drawn=True)
    L.keep(rows, tmp_path / "0000")
    own = L.kept(tmp_path / "0000")
    c = L.Lessons([e for e, _ in own], dict((e.key, f) for e, f in own), 2, P, 0).next(24)
    for i in range(2):
        r = rows[[k for k in range(2) if np.array_equal(rows[k]["fields"]["observations"][0], c["frames"][i, P])][0]]
        f, a = r["fields"], r["facts"]
        assert np.array_equal(c["frames"][i, P:], f["observations"][:24]) and np.array_equal(c["action"][i, P:], f["actions_taken"])
        assert np.array_equal(c["reward"][i, P + 1:], f["rewards"][:23]) and np.array_equal(c["teach"][i, P:], a["teach"][torch.arange(24), a["goal"][:24].long()])
        assert np.array_equal(c["position"][i, P:], f["geometry"][:24]) and np.array_equal(c["felt"][i, P:, -3:], f["asked"][:24])
        assert (c["teach"][i, P:] < L.NONE).any() and len(f["actions_taken"].unique()) > 1
