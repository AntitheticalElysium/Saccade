"""AP1.6 without the card: what is new in its package, on the processor, with Codex's reference for Mamba's recurrence (20261223_writer_review/cpu.py) in place of the kernels.

    CUDA_VISIBLE_DEVICES= .venv/bin/python -m pytest -q -c /dev/null --rootdir . -p no:cacheprovider test_ap16.py
"""
import inspect, json, os, pickle, subprocess, sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "20261223_writer_review")]
from base import FAST, M, TR, configuration, install, torch
from cpu import cpu

P, W = 8, 256


def off(a, b):
    """How far a is from b, as a share of it. (Not number for number: the recurrence rounds to 16 bits inside, so that a difference of a millionth in its input can come out as a thousandth.)"""
    return float((a - b).norm() / b.norm())


def reference():
    """Codex's recurrence, its small cancellation written so that nothing of a later input leaks into an earlier output (20261227_ap1_shared/forecast.py)."""
    body, old = inspect.getsource(cpu), "(b + h)[:, :, None, :] - torch.diag_embed(h)"
    assert body.count(old) == 1
    space = dict(cpu.__globals__)
    exec(body.replace(old, "b[:, :, None, :] + (h[:, :, None, :] - torch.diag_embed(h))"), space)
    return space["cpu"]


@pytest.fixture(scope="module")
def model():
    """The agent as it begins, but with every round's read-in off its zeros, and all organs in."""
    M.FunctionalMamba3.forward = reference()
    torch.manual_seed(1)
    m = M.M0(configuration()).eval()
    g = torch.Generator().manual_seed(2)
    with torch.no_grad():
        for p in m.belief.recollection.parameters():
            p.add_(torch.randn(p.shape, generator=g) * .1)
    m.denoiser.place.fields.join(10 ** 9)
    return m


def past(m, seed, rows=300, streams=1):
    """Moments that never were."""
    g, r = torch.Generator().manual_seed(seed), m.belief.recollection
    key = torch.nn.functional.normalize(torch.randn(streams, rows, r.question[0].D, generator=g), dim=-1) * 4
    return M.Past(key, torch.randn(streams, rows, r.view.out_features, generator=g), torch.arange(rows).expand(streams, -1), torch.full((streams,), rows))


def tokens(seed, steps=64, streams=1):
    return torch.randn(streams, 2 * steps, W, generator=torch.Generator().manual_seed(seed)) * .4


def believe(m, x, p, fresh=None, carry=None):
    """The belief, the carried state, and what each round asked."""
    r, b = m.belief.recollection, m.belief
    r.tally = []
    with torch.no_grad():
        y, state = b(x, (*(carry or b.initial(len(x), "cpu"))[:-1], p), fresh=fresh)
    asked, r.tally = r.tally, None
    return y, state, asked


def test_a_later_round_hears_the_earlier_ones(model):
    x = tokens(3)
    (_, _, a), (_, _, b) = believe(model, x, past(model, 4)), believe(model, x, past(model, 5))
    assert len(a) == 3 and all(torch.equal(u, v) for u, v in zip(a[0][:4], b[0][:4]))                 # the first round's question is the same whatever it once recalled ...
    assert all((a[k][0] - b[k][0]).abs().amax((0, 2, 3)).min() > 1e-4 for k in (1, 2))                # ... the others' differ, at every step
    ask, r = model.belief.recollection.ask, model.belief.recollection
    try:                                                                                              # what came back at the first step only, and in the first round only, still turns a later step's question
        r.ask = lambda p, *q: ask(p, *q) * ((torch.arange(p.shape[1])[None, :, None] == 0) & (q[-1] == 0))
        (_, _, a), (_, _, b) = believe(model, x, past(model, 4)), believe(model, x, past(model, 5))
    finally:
        del r.ask
    assert (a[1][0] - b[1][0])[:, 1:9].abs().amax((0, 2, 3)).min() > 1e-6


def test_each_round_reads_its_own_view_of_a_moment(model):
    x, p, other = tokens(3), past(model, 4), past(model, 5).what
    n = p.what.shape[-1] // 3
    what = torch.cat([p.what[..., :n], other[..., n:2 * n], p.what[..., 2 * n:]], -1)                 # another past, but only in what the second round reads
    a, b = believe(model, x, p)[2], believe(model, x, M.Past(p.key, what, p.born, p.now))[2]
    assert torch.equal(a[0][0], b[0][0]) and torch.equal(a[1][0], b[1][0]) and (a[2][0] - b[2][0]).abs().amax((0, 2, 3)).min() > 1e-4      # it reaches the third's question, and no other


def test_silent_later_rounds_leave_the_agent_as_it_was(model, tmp_path):
    """With nothing coming from rounds 2 and 3 it is, number for number, the pilot's agent, which asked once."""
    x, p, keep = tokens(6), past(model, 7), {k: v.clone() for k, v in model.belief.state_dict().items()}
    try:
        with torch.no_grad():
            for r in model.belief.recollection.read[1:]:
                r[-1].weight.zero_(), r[-1].bias.zero_()
        mine, silent = believe(model, x, p)[0], {k: v.clone() for k, v in model.belief.state_dict().items()}
    finally:
        model.belief.load_state_dict(keep)
    one = {k.replace("recollection.question.0.", "recollection.question.").replace("recollection.read.0.", "recollection.read."): v.numpy() for k, v in silent.items()
           if not any(s in k for s in ("question.1.", "question.2.", "read.1.", "read.2.", "recollection.view."))}
    first = M.Past(p.key, p.what.chunk(3, -1)[0], p.born, p.now)                                      # (what the first round reads of a moment)
    pickle.dump(dict(w=one, x=x.numpy(), past=[v.numpy() for v in vars(first).values()]), open(tmp_path / "in.pkl", "wb"))
    code = f"""
import sys, pickle, torch
sys.path.insert(0, {str(HERE.parent / "20261223_writer_review")!r})
import inspect; from cpu import cpu; from saccade import model as M, train as TR
body, space = inspect.getsource(cpu), dict(cpu.__globals__)
exec(body.replace("(b + h)[:, :, None, :] - torch.diag_embed(h)", "b[:, :, None, :] + (h[:, :, None, :] - torch.diag_embed(h))"), space)
M.FunctionalMamba3.forward = space["cpu"]
z = pickle.load(open(sys.argv[1], "rb")); m = M.M0(TR.load_cfg()).eval(); m.denoiser.place.fields.join(10 ** 9)
left = m.belief.load_state_dict({{k: torch.tensor(v) for k, v in z["w"].items()}}, strict=False)
assert not left.unexpected_keys and all("recollection.view" in k for k in left.missing_keys), left
with torch.no_grad():
    y = m.belief(torch.tensor(z["x"]), (*m.belief.initial(1, "cpu")[:-1], M.Past(*(torch.tensor(v) for v in z["past"]))))[0]
pickle.dump(y.numpy(), open(sys.argv[2], "wb"))
"""
    subprocess.run([sys.executable, "-P", "-W", "ignore", "-c", code, str(tmp_path / "in.pkl"), str(tmp_path / "out.pkl")], check=True, env={**os.environ, "PYTHONPATH": str(HERE.parent / "20261225_grown_together/arm/maze")})
    assert np.array_equal(pickle.load(open(tmp_path / "out.pkl", "rb")), mine.numpy()) and off(believe(model, x, p)[0], mine) > .01      # (and the later rounds do change it)


def test_nothing_of_the_future(model):
    x, p = tokens(8), past(model, 9)
    z = x.clone()
    z[:, 2 * 40:] += 1
    a, b = believe(model, x, p)[0], believe(model, z, p)[0]
    assert torch.equal(a[:, :80], b[:, :80]) and (a[:, 80:] - b[:, 80:]).abs().max() > .01


def test_a_stretch_is_the_same_step_by_step(model):
    x, p = tokens(10, 24), past(model, 11)
    whole, end, _ = believe(model, x, p)
    parts, carry, q = [], None, p
    for t in range(24):
        y, carry, _ = believe(model, x[:, 2 * t:2 * t + 2], q, carry=carry)
        parts, q = [*parts, y], carry[-1]
    assert off(torch.cat(parts, 1), whole) < .005 < .05 < off(believe(model, x, past(model, 17))[0], whole)          # (another past would show)
    assert torch.equal(q.now, end[-1].now) and torch.equal(q.born, end[-1].born) and int(q.now) == 300 + 24


def test_a_new_world_leaves_nothing_to_ask(model):
    x, fresh = tokens(12), torch.zeros(1, 64, dtype=torch.bool)
    fresh[0, 30] = True
    a, end, asked = believe(model, x, past(model, 13), fresh)
    assert all(q[4][:, 30:].abs().max() == 0 and q[4][:, :30].sum() > 0 for q in asked)               # no weight on any moment, in any round, from its first frame on
    assert (end[-1].born == -1).all()


def lived(cfg, steps=256, streams=2):
    """Frames that never were, in the trainer's own fields: one stream goes on through a maze, the other enters a new one on the way."""
    g, n = torch.Generator().manual_seed(14), steps + P
    t = dict(first=torch.zeros(streams, n, dtype=torch.bool), valid=torch.ones(streams, n, dtype=torch.bool), world=torch.ones(streams, n, dtype=torch.long), ts=torch.arange(n).expand(streams, -1).clone(),
             reward=torch.randint(0, 2, (streams, n), generator=g).float(), terminated=torch.zeros(streams, n, dtype=torch.bool), action=torch.randint(cfg["data"]["actions"], (streams, n), generator=g),
             felt=torch.randn(streams, n, 6, generator=g), position=torch.randn(streams, n, M.SP.SIZE, generator=g))
    t["valid"][:, :P], t["world"][:, :P], t["first"][:, P] = False, -1, True
    t["first"][1, P + 102], t["world"][1, P + 102:] = True, 2
    t["prev_action"] = torch.nn.functional.pad(t["action"], (1, 0))[:, :-1].masked_fill(t["first"], -1)
    t["reward"][t["first"]] = 0.
    t["episode"] = t["world"] * 4096
    shape = streams, steps
    seen = M.Percept(torch.randn(*shape, 81, 16, generator=g), torch.randn(*shape, 9, 64, generator=g), torch.randn(*shape, 8, generator=g), torch.randint(1, 8, (*shape, 2), generator=g))
    t["fixation"] = torch.nn.functional.pad(seen.fix, (0, 0, P, 0), value=4)
    return t, seen


def test_what_was_done_is_known_with_what_came_of_it(model):
    """The command carried out at a moment is filed with its outcome, never before; the one that led there is another field; and what the codes look like is learned only at the end of an update."""
    place, (t, seen) = model.denoiser.place, lived(configuration())
    f, g = place.fields, torch.Generator().manual_seed(15)
    h, s = torch.randn(2, 256, W, generator=g), torch.randn(2, 256, place.fields.moments["surprised"], generator=g)
    st = place.store(2, 256 + P, "cpu", blank=P)
    for a in range(0, 256, 64):
        z = slice(a, a + 64)
        c = {k: v[:, a:a + 64 + P] for k, v in t.items()}
        if a:
            place.settle(st, c, P, s[:, a])
        place.run(st, M.Percept(*(v[:, z] for v in (*seen.parts(), seen.fix))), c, P, h[:, z], s[:, z], reads=False)
        st.t += 64
        assert not st.split(f, slice(st.t - 1, st.t))[1]["executed"].any()                            # the last moment waits for what comes of it
    codes, there = st.split(f, slice(P, P + 256))
    known = there["executed"]
    assert torch.equal(known, there["came"]) and torch.equal(known, there["surprised"]) and not known[0, 255] and known[0, :255].all() and not known[1, 101]      # (its maze ends there)
    assert torch.equal((codes["executed"].argmax(-1) - 1)[known], t["action"][:, P:][known]) and torch.equal(codes["command"].argmax(-1) - 1, t["prev_action"][:, P:])
    before = {k: v.clone() for k, v in f.state_dict().items()}
    f.watching = True
    f.observe("executed", codes["executed"], known)
    assert all(torch.equal(v.nan_to_num(-9.), before[k].nan_to_num(-9.)) for k, v in f.state_dict().items())
    f.publish()
    assert not f.watching and torch.equal(f.mean_executed, codes["executed"].float()[known].mean(0))
    f.load_state_dict(before)


def test_long_blocks_ask_what_was_filed_every_64_steps(model):
    """In blocks of 256 steps, what Mamba may ask is renewed every 64 (Codex's refresh): the same answers, in all three rounds, as writing and reading the store one block after another; and the lesson still
    crosses the seams."""
    from refresh import Interval
    cfg, b, place = configuration(), model.belief, model.denoiser.place
    t, seen = lived(cfg)
    x = (torch.randn(2, 512, W, generator=torch.Generator().manual_seed(16)) * .4).requires_grad_()
    first, seq = t["first"][:, P:], t["first"][:, P:].long().cumsum(1).repeat_interleave(2, 1)
    st, out, carry = place.store(2, 256 + P, "cpu", blank=P), [], b.initial(2, "cpu")
    for a in range(0, 256, 64):
        z, c = slice(a, a + 64), {k: v[:, a:a + 64 + P] for k, v in t.items()}
        if a:
            with torch.no_grad():
                place.settle(st, c, P, model.outcome.surprise(out[-1][:, -1], t["reward"][:, P + a], t["terminated"][:, P + a]))
        y, carry = b(x[:, 2 * a:2 * a + 128], (*carry[:-1], b.recollection.past(st)), first[:, z].long().cumsum(1).repeat_interleave(2, 1), fresh=first[:, z])
        with torch.no_grad():
            last = torch.zeros_like(y[:, :1]) if not a else out[-1][:, -1:]
            foreseen = torch.cat([last, y[:, 1:-1:2]], 1) * (~first[:, z, None])
            place.run(st, M.Percept(*(v[:, z] for v in (*seen.parts(), seen.fix))), c, P, y[:, ::2], model.outcome.surprise(foreseen, t["reward"][:, P + a:P + a + 64], t["terminated"][:, P + a:P + a + 64]), reads=False)
        out, st.t = [*out, y], st.t + 64
    literal = torch.cat(out, 1)
    empty = place.store(2, 256 + P, "cpu", blank=P)
    y, _ = Interval(model, seen, t, P)(x, (*b.initial(2, "cpu")[:-1], b.recollection.past(empty)), seq, first)
    stale = b(x, (*b.initial(2, "cpu")[:-1], b.recollection.past(place.store(2, 256 + P, "cpu", blank=P))), seq, fresh=first)[0]
    assert off(y, literal) < .002 < .02 < off(stale[:, 128:], literal[:, 128:])                       # (without the renewal it would show)
    u, v = (torch.autograd.grad(z[0, -40:].sum(), x, retain_graph=True)[0] for z in (y, literal))
    assert off(u, v) < .01 and v[0, :100].norm() > 0 and v[1].abs().max() == 0


def test_nobody_to_imitate():
    """The trainer knows no teacher, and every faster operation finds the text that it replaces."""
    text = inspect.getsource(TR)
    assert not any(w in text for w in ("import Watcher", "watcher.", "WA.", "watch as")) and "D.Streams(eps" in text
    with install(FAST):
        assert "Interval" in TR.p1_losses.__globals__ and M.Recollection.ask.__code__.co_filename.startswith("<benchmark")


def test_stops_when_behind(tmp_path, monkeypatch):
    """The plan's rule (fast.py): over 15% above December's at two checkpoints in a row, and not before the second is saved and logged. Started again, it goes on. Some states are kept whole."""
    import fast
    monkeypatch.setattr(fast.D.Streams, "next", lambda self, steps: steps)
    monkeypatch.setattr(TR, "monitor", lambda: None)
    december, last = fast.levels(fast.DECEMBER), tmp_path / "latest.pt"
    assert len(december) == 10
    fast.watch(tmp_path)
    for k, against in enumerate((1.3, 1.1, 1.2, 1.16), 1):
        last.unlink(missing_ok=True), last.write_text(str(k))
        TR.monitor()
        with (tmp_path / "log.jsonl").open("a") as h:
            h.write(json.dumps(dict(checkpoint=k, monitor=dict(g1=against * december[k - 1]))) + "\n")
        if k == 4:
            with pytest.raises(fast.Behind):
                fast.D.Streams.next(None, 64)
        assert fast.D.Streams.next(None, 64) == 64
    assert {f.name: f.read_text() for f in tmp_path.glob("whole_*")} == {"whole_01.pt": "1", "whole_02.pt": "2"}
