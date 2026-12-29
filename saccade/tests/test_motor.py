"""The motor around the look (AGENT.md, decision 1; saccade/motor.py), how it watches (AW1), and the agent living by it (saccade/live.py). Real games, a small untrained world.
Run: MAMBA_DETERMINISTIC=1 .venv/bin/python -m pytest saccade/tests/test_motor.py -q
"""
import copy, json

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from saccade import data as D, gaze_rollout as GR, live as LV, model as M, motor as MO, train as TR
from saccade.tests.test_m0 import _same, _tiny, bitwise, cfg, free_gpu, split        # (fixtures)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="the memory's asking is a CUDA kernel")
B, P, S, DEV = 2, 8, 64, torch.device("cuda")


def off_zero(parameters, seed, size=.03):
    g = torch.Generator(DEV).manual_seed(seed)
    with torch.no_grad():
        for p in parameters:
            p.add_(torch.randn(p.shape, generator=g, device=DEV) * size)


@pytest.fixture(scope="module")
def lived():
    """Two streams of the trainer through three chunks: the model, a watcher, and all that a fourth chunk needs."""
    cfg = TR.load_cfg()
    cfg["motor"].update(entries=512, watches=B)
    torch.manual_seed(0)
    m = M.M0(cfg).to(DEV)
    TR.set_location(m, cfg)
    off_zero([*m.denoiser.parameters(), *m.belief.recollection.parameters()], 1)
    w = MO.Watcher(m, cfg, DEV, 0)
    off_zero(w.motor.parameters(), 2)
    m.denoiser.place.fields.join(10 ** 9)
    every = D.load_split(cfg)["train"]
    eps = [e for c in cfg["data"]["corpora"] for e in [e for e in every if e.store == c["store"]][:12]]
    s = D.Streams(eps, B, P, 3, cfg["memory"]["sensor"], cfg["data"]["corpora"], lessons=True)
    st = m.denoiser.place.store(B, max(sum(eps[i].T + 1 for i in k) for k in D.worlds(eps)) + P + S, DEV, blank=P)
    state = [m.belief.initial(B, DEV), torch.zeros(B, P + 1, 256, device=DEV), m.record.zero(B, DEV)]
    for _ in range(3):
        aside, state, _ = through(m, cfg, st, s.next(S), state)
        st.t += S
    return dict(m=m, w=w, st=st, c=s.next(S), state=state, cfg=cfg)


def through(m, cfg, st, c, state):
    """The trainer's pass over a chunk, always with the same noise -> (aside, the state after, the store, its key made)."""
    aside = []
    with torch.no_grad(), torch.random.fork_rng(devices=[DEV]), TR.autocast(DEV, cfg):
        TR.settle(m, st, TR.tensors({k: v for k, v in c.items() if k != "frames"}, DEV), P, state[1][:, -1])
        torch.manual_seed(7)
        _, *after = TR.p1_losses(m, c, state[0], state[1], cfg, np.zeros(B, bool), 0, state[2], st, aside=aside)
    return aside[0], after, st


def answers(l, c, past=None):
    """What the motor thinks before the look and what it answers, on this chunk, always with the same draws."""
    a, _, st = through(l["m"], l["cfg"], l["st"].clone(), c, l["state"])
    mo, f = l["w"].motor, l["m"].denoiser.place.fields
    with torch.no_grad(), TR.autocast(DEV, l["cfg"]):
        l["w"].dice.manual_seed(3)
        seen = MO.overhear(l["m"], l["cfg"], a, st, l["w"].dice)
        memories = mo.remember(f, st, seen, draw=l["w"].dice)
        thought = mo.think(f, seen, memories, past)
        return thought[0].float(), mo.decide(f, seen, memories, thought, past)[0]


def test_the_thought_never_sees_the_look(lived):
    """Where the eye looks at a frame, and what it finds there, change the answer at that frame and not the thought; the thoughts that follow may change."""
    l, t = lived, 30
    c = {k: v.copy() for k, v in l["c"].items()}
    c["fixation"][:, P + t] = np.where(c["fixation"][:, P + t] > 4, 2, 6)
    (thought, answer), (other, moved) = answers(l, l["c"]), answers(l, c)
    assert (thought[:, :t + 1] - other[:, :t + 1]).abs().max() < 2e-3 * thought.abs().max()
    assert (answer[:, :t] - moved[:, :t]).abs().max() < 5e-3 and (answer[:, t] - moved[:, t]).abs().max() > 1e-2 and (thought[:, t + 1:] - other[:, t + 1:]).abs().max() > 1e-2


def test_nothing_comes_from_later_nor_from_the_lesson(lived):
    """The command given at a frame, and every later frame, reward and command, don't touch the answer there; nor does the lesson."""
    l, t = lived, 40
    base = answers(l, l["c"])[1]
    c = {k: v.copy() for k, v in l["c"].items()}
    c["teach"][:] = (c["teach"] + 5) % 17
    assert torch.equal(answers(l, c)[1], base)
    c["action"][:, P + t:] = (c["action"][:, P + t:] + 1) % 17
    c["prev_action"][:, P + t + 1:] = np.where(c["first"][:, P + t + 1:], -1, c["action"][:, P + t:-1])
    c["frames"][:, P + t + 1:] = 255 - c["frames"][:, P + t + 1:]
    c["reward"][:, P + t + 1:] = np.where(c["first"][:, P + t + 1:], 0, .7)
    late = answers(l, c)[1]
    assert (base[:, :t + 1] - late[:, :t + 1]).abs().max() < 5e-3 and (base[:, t + 1:] - late[:, t + 1:]).abs().max() > 1e-2


def test_its_memories(lived):
    """Its own world's and earlier; the key everyone uses; a spot lies where it should from the body; what a question is told is the formula's answer."""
    l = lived
    a, _, st = through(l["m"], l["cfg"], l["st"].clone(), l["c"], l["state"])
    mo, f = l["w"].motor, l["m"].denoiser.place.fields
    with torch.no_grad(), TR.autocast(DEV, l["cfg"]):
        l["w"].dice.manual_seed(3)
        seen = MO.overhear(l["m"], l["cfg"], a, st, l["w"].dice)
        k, v, bulk = mo.remember(f, st, seen, draw=l["w"].dice)
        lane, row, cell, ok = mo.drawn
        given, _ = mo.present(f, seen, seen.after)
        ask, h, there, got = mo.asks["2"], torch.randn(len(k), 1, mo.T, 256, device=DEV), torch.cat([f.there(), f.on.new_ones(5)]), []
        y, count, fresh, none = ask.question(h, there, given)
        ask(h, there, given, bulk, k, v, got)
    now, fr = seen.row.flatten(), torch.arange(len(k), device=DEV)[:, None].expand_as(row)
    assert ok.float().mean() > .5 and (row[ok] < now[fr[ok]]).all() and (st.world[lane[fr[ok]], row[ok]] == st.world[lane[fr[ok]], now[fr[ok]]]).all()
    D_, n = ask.question.D, f.T + f.M
    for i, e in torch.nonzero(ok)[::997].tolist():
        b, r, s = int(lane[i]), int(row[i, e]), int(cell[i, e])
        torch.testing.assert_close(k[i, e + 1, :n].float(), torch.cat([st.key[b, r, s], st.kin[b, r]]).float(), atol=.01, rtol=.01)
        assert abs(float(k[i, e + 1, D_]) + float((now[i] - r).float().log())) < .03
        off = st.pos[b, r].cpu().numpy() + np.array(divmod(int(st.slots[s]), 9)) - (3, 4) - l["c"]["position"][b, i % S + P]      # (the body stands at row 3, column 4)
        want = np.sin(2 * np.pi * off[:, None] / np.array(l["cfg"]["motor"]["periods"][:2])).ravel() / 6 ** .5
        np.testing.assert_allclose(k[i, e + 1, n:n + 4].float().cpu().numpy(), want, atol=.02)
    q, part = got[0].float(), ask.question.part
    for i, j in ((0, 0), (len(k) // 2, 5), (len(k) - 1, mo.T * 4 - 1)):
        kk, vv, tok, head = k[i].float(), v[i].float(), j // 4, j % 4
        z = torch.zeros(len(kk), ask.question.P, device=DEV).index_add(1, part, kk[:, :D_] * y[i, 0, tok, head]) @ count[i, 0, tok, head] + kk[:, D_] * fresh[i, 0, tok, head]
        z[0] = none[i, 0, tok, head] + bulk[i]
        z[1:][~ok[i]] = -torch.inf
        told = F.scaled_dot_product_attention(q[None, None, i, j:j + 1].bfloat16(), k[i][None, None], v[i][None, None], scale=1.)[0, 0, 0].float()
        torch.testing.assert_close(told, z.softmax(0) @ vv, atol=.06, rtol=.02)


def test_it_learns_alone_and_can_learn_by_heart(lived):
    """Every weight of the motor learns; not one of the world's, the memory's key included. The same 128 frames again and again: every lesson is learned."""
    l = lived
    a, _, st = through(l["m"], l["cfg"], l["st"].clone(), l["c"], l["state"])
    cfg = copy.deepcopy(l["cfg"])
    cfg["motor"].update(lr=2e-3, frames=10 ** 9, warmup_fraction=1e-9, weight_decay=0.)
    w = MO.Watcher(l["m"], cfg, DEV, 5)
    first, rows = {n: p.detach().clone() for n, p in w.motor.named_parameters()}, np.arange(B)
    l["m"].zero_grad(set_to_none=True)
    for i in range(150):
        w.begin(l["c"], S * B)
        w.past = {}
        w.learn(a, st, rows)
        news = w.step()
    assert all(p.grad is None for p in l["m"].parameters())
    still = [n for n, p in w.motor.named_parameters() if torch.equal(p, first[n])]
    assert not still, still
    assert news["motor_right"] > .97 and news["motor"] < .25, news


def test_living_is_what_training_was(lived, monkeypatch):
    """A recorded life, lived step by step by the agent with the recorded commands and looks, against the trainer's passes over the same frames at once: the same answers, across the
    64th step, where what Mamba may ask is renewed. The same noise in both; every memory asked."""
    l, m, cfg = lived, lived["m"], lived["cfg"]
    f, T_ = m.denoiser.place.fields, 100
    ep = next(e for e in D.load_split(cfg)["dev"] if not e.world and e.T >= T_)
    look = D.fixation_prior(np.random.default_rng(0), (T_,))
    c = D.gather([ep], [[None] * P + [(0, 1, t, *look[t]) for t in range(T_)]], cfg["memory"]["sensor"])
    g = torch.Generator(DEV).manual_seed(11)
    draws = [torch.randn(1, P + T_, *s, device=DEV, generator=g) for s in ((M.N, 16), (M.G, 64), (8,))]
    monkeypatch.setattr(M, "context_noise", lambda parts, tau, gen=None: tuple(tau * z + (1 - tau) * n[:, draw_at] for z, n in zip(parts, draws)))
    motor = copy.deepcopy(l["w"].motor)
    remember = motor.remember
    monkeypatch.setattr(motor, "remember", lambda fields, store, seen, **k: remember(fields, store, seen, every=True))
    # the trainer's passes: two chunks
    st, state, past, chunks = m.denoiser.place.store(1, P + T_, DEV, blank=P), [m.belief.initial(1, DEV), torch.zeros(1, P + 1, 256, device=DEV), m.record.zero(1, DEV)], None, []
    for a, b in ((0, 64), (64, T_)):
        aside, cc = [], {k: v[:, a:P + b] for k, v in c.items()}
        with torch.no_grad(), TR.autocast(DEV, cfg):
            TR.settle(m, st, TR.tensors({k: v for k, v in cc.items() if k != "frames"}, DEV), P, state[1][:, -1])
            _, *state = TR.p1_losses(m, cc, state[0], state[1], cfg, np.zeros(1, bool), 0, state[2], st, aside=aside)
            draw_at = slice(a, P + b)
            seen = MO.overhear(m, cfg, aside[0], st, None)               # (it writes the values anew, in the context role, as life does)
            logits, past = motor(f, st, seen, past)
        chunks.append(logits[0])
        st.t += b - a
    want = torch.cat(chunks)
    # life
    eye = GR.published(m, dict(published=GR.LookHead(2 * 256, cfg["fixation"]["predictive_eye"]["hidden"]).state_dict(), mean=torch.zeros(512), std=torch.ones(512), served_version=0), cfg)
    agent, got = LV.Agent(m, cfg, motor, eye, 1, 0, capacity=16), []
    for t in range(T_):
        draw_at = slice(P + t, P + t + 1)
        x = {k: torch.as_tensor(c[k][:, P + t], device=DEV) for k in ("frames", "reward", "terminated", "position", "action")}
        act, logits, fix = agent.step(x["frames"], x["reward"], x["terminated"], x["position"], forced=x["action"], look=torch.as_tensor(look[t], device=DEV))
        assert fix[0].tolist() == look[t].tolist() and act.tolist() == x["action"].tolist()
        got.append(logits[0])
    got = torch.stack(got)
    gap = (got - want).norm(dim=-1) / want.norm(dim=-1)
    assert gap[:64].max() < .06 and gap[64:].max() < .06, (gap[:64].max(), gap[64:].max())
    apart = (want[1:] - want[:-1]).norm(dim=-1) / want[1:].norm(dim=-1)
    assert apart.median() > 3 * gap.median(), (apart.median(), gap.median())                               # (and frames do differ)


def test_the_world_goes_on_as_if_nobody_watched(cfg, tmp_path, monkeypatch, bitwise):
    """AW1 begins at an AP1's end: its world, eye and games go on exactly as they would have alone; stopped and started again, the watching goes on exactly too."""
    c = _tiny(cfg, monkeypatch)
    c["p1"]["frames"], c["p1"]["checkpoint_every_fraction"] = 2 * 256, .5
    c["motor"].update(entries=256, frames=4 * 256, watches=2, accumulate=2, checkpoint_every_fraction=.5)
    TR.p1(c, 3, tmp_path / "ap1", n_episodes=20)
    parent = tmp_path / "ap1/latest.pt"
    whole = TR.p1(c, 3, tmp_path / "a", n_episodes=20, log_every=1, parent=parent)
    TR.p1(c, 3, tmp_path / "b", updates=5, n_episodes=20, log_every=1, parent=parent)
    again = TR.p1(c, 3, tmp_path / "b", n_episodes=20, log_every=1, parent=parent)
    assert _same(whole, again) == 0
    x, y = (torch.load(tmp_path / d / "latest.pt", weights_only=False) for d in "ab")
    assert all(torch.equal(p, y["motor"]["motor"][n]) for n, p in x["motor"]["motor"].items()) and x["motor"]["lessons"] == y["motor"]["lessons"] > 0
    rows = [r for r in map(json.loads, (tmp_path / "a/log.jsonl").read_text().splitlines()) if "g1" in r]
    assert [r["update"] for r in rows] == [3, 4, 5, 6] and all(np.isfinite(r["motor"]) for r in rows)
    monkeypatch.setattr(TR, "Watcher", lambda *a: Nobody())
    alone = TR.p1(c, 3, tmp_path / "c", n_episodes=20, log_every=1, parent=parent)
    assert _same(whole, alone) == 0


class Nobody:
    begin = learn = load_state = lambda *a: None
    step = lambda self: {}
    state = lambda self: {"motor": {}}
