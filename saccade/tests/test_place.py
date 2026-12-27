"""The one memory and how everyone asks it (AGENT.md decision 6; EYE_AND_MEMORY.md; saccade/asking.py, saccade/model.py): the operation against its plainest form, the store against
what was delivered, candidates against the location code's own matches, the chunked writer against the streaming one across chunks, lives and worlds, causality, compaction, zero gates,
copy-on-write dreams, Mamba's rounds against the formula, and what it may ask renewed inside long chunks.
Run: MAMBA_DETERMINISTIC=1 .venv/bin/python -m pytest saccade/tests/test_place.py -q
"""
import copy

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from saccade import asking as AS, data as D, fused as FU, model as M, train as TR

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="the asking is a CUDA kernel")
B, P, T, DEV = 2, 8, 24, "cuda"                                          # lanes, prefix, new frames per chunk


@pytest.fixture(scope="module")
def model():
    cfg = TR.load_cfg()
    torch.manual_seed(0)
    m = M.M0(cfg).to(DEV)
    TR.set_location(m, cfg)
    g = torch.Generator(DEV).manual_seed(1)
    with torch.no_grad():                                                # off the zero-initialised gates and heads
        for p in [*m.denoiser.parameters(), *m.belief.recollection.parameters()]:
            p.add_(torch.randn(p.shape, generator=g, device=DEV) * 0.03)
    m.denoiser.place.fields.join(10 ** 9)                                # every organ there
    return m.eval()


def stream(n_chunks=3, seed=2):
    """Global frames [B, F] (the first chunk's prefix empty): walks of -1 / 0 / +1 steps, so places repeat. Lane 0 dies
    and goes on in its world; lane 1 also changes world. A life starts at its world's origin."""
    F_, g = P + n_chunks * T, torch.Generator(DEV).manual_seed(seed)
    draw = lambda lo, hi, *s: torch.randint(lo, hi, s, generator=g, device=DEV)
    life, world, first = torch.ones(B, F_, dtype=torch.long, device=DEV), torch.ones(B, F_, dtype=torch.long, device=DEV), torch.zeros(B, F_, dtype=torch.bool, device=DEV)
    life[1], world[1], first[:, P] = 7, 5, True
    for lane, t, w in ((0, P + 30, 1), (1, P + 21, 5), (1, P + 45, 6)):
        if t >= F_:
            continue
        life[lane, t:] += 1
        world[lane, t:], first[lane, t] = w, True
    step = draw(-1, 2, B, F_, 2) * ~first[..., None]
    pos = step.cumsum(1)
    start = torch.where(first, torch.arange(F_, device=DEV), 0).cummax(1).values
    pos = pos - pos.gather(1, start[..., None].expand(-1, -1, 2))
    valid = torch.arange(F_, device=DEV).expand(B, F_) >= P
    act = draw(0, 17, B, F_).masked_fill(first | ~valid, -1)
    gauss = lambda *s: torch.randn(B, F_, *s, generator=g, device=DEV)
    x = gauss(M.N, 16), gauss(M.G, 64), gauss(8)
    memory = gauss(4, 256), gauss(M.N, 256)                              # the belief's tokens and the cells' reads of their record
    c = dict(episode=life, world=world, first=first, position=pos, valid=valid, prev_action=act, fixation=draw(1, 8, B, F_, 2), reward=draw(-1, 2, B, F_).float() * ~first,
             terminated=torch.zeros_like(first), belief=gauss(256))
    return c, x, memory, tuple(torch.randn_like(z) for z in x)


def cut(c, a, b):
    return {k: v[:, a:b] for k, v in c.items()}


def percept(x, c, a, b):
    return M.Percept(*(z[:, a:b] for z in x), c["fixation"][:, a:b])


def surprise(model, c):
    """What came with every frame less what a made-up belief expected [B, F, bins + 1]."""
    return model.outcome.surprise(c["belief"], c["reward"], c["terminated"])


def run_chunk(model, store, data, a, n=T):
    """The pass of the chunk whose new frames are a + P .. a + P + n, its last stored moment settled."""
    c, x, *_ = data
    mem, s, came = model.denoiser.place, slice(a + P, a + P + n), surprise(model, c)
    if a:
        mem.settle(store, cut(c, a, a + P + n), P, came[:, a + P])
    return mem.run(store, percept(x, c, s.start, s.stop), cut(c, a, a + P + n), P, c["belief"][:, s], came[:, s])


def chunked(model, data, capacity=200, chunks=None):
    """The chunks in their context role through the store: the store after them."""
    c, x, memory, noise = data
    den = model.denoiser
    store, F_ = den.place.store(B, capacity, DEV, blank=P), c["valid"].shape[1]
    reads = []
    for a in range(0, F_ - P if chunks is None else chunks * T, T):
        cc, sl = cut(c, a, a + P + T), slice(a, a + P + T)
        store.room(T, P)
        run = run_chunk(model, store, data, a)
        zc = tuple(7 / 8 * z[:, sl] + 1 / 8 * n[:, sl] for z, n in zip(x, noise))
        code = torch.full(cc["valid"].shape, M.shortcut_code(7, 3, 8), device=DEV)
        with torch.no_grad():
            den(zc, (code, code), cc["prev_action"], tuple(m[:, sl] for m in memory), cc["fixation"], cc["episode"], cc["valid"], cc["position"], run)
        store.t += T
        reads.append(run.reads)
    return store, reads


# ---- the operation

def plain(y, count, fresh, none, lie, key, kin, val, src, where, spans, pair, quality, sizes, NS):
    """Every question by itself, as the formula is written."""
    out, seen, P = [], [], len(sizes)
    part = torch.arange(P, device=DEV).repeat_interleave(torch.tensor(sizes, device=DEV))
    n, wide = pair.shape[-1], lie.shape[2]
    for i in range(len(y)):
        base, c = spans[i].tolist()
        at = torch.arange(base, base + c, device=DEV)
        off, now = src[at].long(), where[i // NS]
        row = off // NS
        k = torch.cat([key[off], kin[row]], 1).float()
        like = torch.zeros(c, P, device=DEV).index_add(1, part, k * y[i].float())
        age = (now - row).clamp(min=1).float().log()
        old = age - age.min() if c else age
        way = pair[off % NS, i % NS] if pair.ndim == 3 else pair[at]
        z = like @ count[i].float().T + way @ lie[i, :, :n].T - old[:, None] * fresh[i] + quality[row][:, None]
        p = torch.cat([none[i][None], z]).softmax(0)[1:]
        out.append(p.T @ val[off].float())
        seen.append(F.pad(p.T @ torch.cat([way, torch.ones(c, 1, device=DEV), age[:, None]], 1), (0, wide - n - 2)))
    return torch.stack(out), torch.stack(seen)


def made(table, seed=0, B=2, T=12, new=8, NS=6, H=4, D=16, rows=30):
    """A store of B streams with `rows` rows, the last `new` written by the frames that ask; each question has 0 to 25 sightings, never from its own future."""
    g = torch.Generator(DEV).manual_seed(seed)
    r = lambda *s: torch.randn(s, device=DEV, generator=g)
    sizes = [16] * 4 + [8] * 16
    cap, Q = rows + 3, B * T * NS
    where = torch.cat([lane * cap + torch.arange(rows - T, rows, device=DEV) for lane in range(B)]).int()
    src, spans, last = [], [], torch.full((B, rows * NS, T), -1)
    for i in range(Q):
        f, cell = divmod(i, NS)
        lane, t = divmod(f, T)
        now = rows - T + t
        c = int(torch.randint(0, 26, (1,), device=DEV, generator=g)) if i % 7 else 0
        pool = [s for s in range(now * NS) if last[lane, s, t] < 0]      # a sighting answers at most one cell of a frame
        pick = sorted(torch.randperm(len(pool), device=DEV, generator=g)[:c].tolist())
        pick = [pool[j] for j in pick]
        for s in pick:
            last[lane, s, t] = cell
        spans.append((len(src), len(pick)))
        src += [lane * cap * NS + s for s in pick]
    src, spans = torch.tensor(src, device=DEV, dtype=torch.int32), torch.tensor(spans, device=DEV, dtype=torch.int32)
    n, wide = (3, 8) if table else (10, 16)
    pair = r(NS, NS, n) if table else r(len(src), n)
    lie = F.pad(r(Q, H, n) * .3, (0, wide - n))
    store = dict(key=r(B, cap, NS, 64) * .25, kin=r(B, cap, 128) * .35, val=r(B, cap, NS, D), quality=-r(B, cap).abs())
    ask = dict(y=r(Q, 192) * .3, count=r(Q, H, 20).abs() * 3, fresh=r(Q, H).abs() * 2, none=r(Q, H), lie=lie)
    return sizes, ask, store, dict(src=src, where=where, spans=spans, pair=pair), dict(B=B, T=T, new=new, NS=NS, rows=rows, cap=cap)


@pytest.mark.parametrize("table", [True, False])
def test_recall_is_the_formula(table):
    sizes, ask, st, ix, n = made(table)
    a = slice(n["rows"] - n["new"], n["rows"])

    def go(fast):
        q = {k: v.clone().requires_grad_() for k, v in ask.items()}
        new = [st[k][:, a].clone().requires_grad_() for k in ("key", "kin", "val")]
        if fast:
            out, seen = AS.Recall.apply(*q.values(), *(st[k].flatten(0, d) for k, d in (("key", 2), ("kin", 1), ("val", 2))), ix["src"], ix["where"], ix["spans"], ix["pair"],
                                       st["quality"].flatten(), 4, n["T"], *new)
        else:
            full = [torch.cat([st[k][:, :a.start], v, st[k][:, a.stop:]], 1) for k, v in zip(("key", "kin", "val"), new)]
            # frames before the chunk's own rows (the context) are asked without gradient to them, as nothing of theirs is attached
            out, seen = plain(*q.values(), full[0].flatten(0, 2), full[1].flatten(0, 1), full[2].flatten(0, 2), ix["src"], ix["where"], ix["spans"], ix["pair"], st["quality"].flatten(), sizes, n["NS"])
        g = torch.Generator(DEV).manual_seed(5)
        used = torch.ones(seen.shape[2], device=DEV)
        used[ix["pair"].shape[-1] + 2:] = 0
        (out * torch.randn(out.shape, device=DEV, generator=g)).sum().add((seen * torch.randn(seen.shape, device=DEV, generator=g) * used).sum()).backward()
        return out, seen * used, [*(v.grad for v in q.values()), *(v.grad for v in new)]
    (o, s, g), (o2, s2, g2) = go(True), go(False)
    torch.testing.assert_close(o, o2, rtol=1e-4, atol=1e-5), torch.testing.assert_close(s, s2, rtol=1e-4, atol=1e-5)
    pad = ix["pair"].shape[-1]
    g2[4][..., pad:], g[4][..., pad:] = 0, 0
    for name, x, y in zip(("contents", "counts", "recency", "nothing", "how views lie", "key of things", "key of moments", "values"), g, g2):
        assert y.abs().max() > 0, name
        torch.testing.assert_close(x, y, rtol=2e-3, atol=2e-5 * float(y.abs().max()), msg=lambda m, name=name: f"{name}: {m}")


SET = dict(views=2, view_thing=16, view_moment=8, slots=8, rate=.01, floor=.05, late={"came": 100, "surprised": 100, "broken": 100})
THINGS, MOMENTS = {"look": 16, "sharp": 64}, {"light": 8, "moved": 2, "command": 18, "told": 288, "belief": 256, "came": 2, "broken": 8}


def test_fields():
    torch.manual_seed(0)
    f = AS.Fields(THINGS, MOMENTS, SET).to(DEV)
    assert (f.T, f.M, sum(f.sizes())) == (64, 128, 192) and len(f.there()) == 20
    x = {n: torch.randn(50, s, device=DEV) for n, s in MOMENTS.items()}
    here = {n: torch.ones(50, dtype=torch.bool, device=DEV) for n in MOMENTS}
    k = f.moment(x, here).view(50, 8, 2, 8)
    assert k[:, 5:].abs().max() == 0                                     # what came, the broken one (not joined yet) and the free place are empty
    torch.testing.assert_close(k[:, :5].norm(dim=-1), torch.ones(50, 5, 2, device=DEV), atol=.05, rtol=0)
    assert f.there().tolist() == [True] * 14 + [False] * 6
    f.join(99)
    assert f.there().sum() == 14
    f.join(100)
    k = f.moment(x, here).view(50, 8, 2, 8)
    assert k[:, 5:7].abs().max() > 0 and k[:, 7].abs().max() == 0 and f.there().sum() == 18
    here["light"][:25] = False                                           # a blank
    assert f.moment(x, here).view(50, 8, 2, 8)[:25, 0].abs().max() == 0
    at = torch.tensor([0, 3, -1, 5, -1, -1, 1, 2, 4], device=DEV).expand(7, 9)
    t = f.thing(torch.randn(7, 6, 16, device=DEV), torch.randn(7, 9, 64, device=DEV), at).view(7, 6, 4, 16)
    assert (t[:, :, 2:].abs().sum((0, 2, 3)) > 0).all() and t.shape == (7, 6, 4, 16)
    # a code smaller than a view keeps its likenesses exactly in a view that has just begun; a larger one is seen through a window
    a, cos = F.pad(x["moved"], (0, 1), value=1.), lambda v: F.normalize(v, dim=1) @ F.normalize(v, dim=1).T
    for v in f.view["moved"].weight.split(8):
        torch.testing.assert_close(cos(a), cos(a @ v.T), atol=1e-5, rtol=0)


def test_spread_of_codes():
    """Learned only in the trainer's own pass, and only once all of the update's streams have been read."""
    f = AS.Fields(THINGS, MOMENTS, SET).to(DEV)
    f.observe("light", torch.randn(100, 8, device=DEV))
    assert not f.pending                                                 # nobody is watching
    f.watching = True
    x = torch.randn(4000, 8, device=DEV) * 3 + 5
    f.observe("light", x)
    assert f.var_light.isnan().all()                                     # nothing yet: the update isn't over
    f.publish()
    torch.testing.assert_close(f.mean_light, x.mean(0)), torch.testing.assert_close(f.var_light, x.var(0, unbiased=False), rtol=1e-3, atol=1e-3)
    assert not f.watching and not f.pending
    for _ in range(800):
        f.watching = True
        f.observe("light", torch.randn(256, 8, device=DEV) * 2 - 1)
        f.publish()
    torch.testing.assert_close(f.mean_light, -torch.ones(8, device=DEV), atol=.1, rtol=0), torch.testing.assert_close(f.var_light, 4 * torch.ones(8, device=DEV), rtol=.1, atol=0)


@pytest.mark.parametrize("one", [True, False])
def test_question(one):
    torch.manual_seed(0)
    f = AS.Fields(THINGS, MOMENTS, SET).to(DEV)
    q = AS.Question(32, f.sizes(), 4, dict(sharp=(1, 64), fresh=(.3, 30), lean=1.), tokens=3, one=one).to(DEV)
    h, given = torch.randn(5, 3, 32, device=DEV), torch.zeros(5, 3, 192, device=DEV)
    given[..., :16] = AS.unit(torch.randn(5, 3, 16, device=DEV))
    y, count, fresh, none = q(h, f.there(), given)
    assert y.shape == ((5, 3, 192) if one else (5, 3, 4, 192)) and count.shape == (5, 3, 4, 20) and fresh.shape == none.shape == (5, 3, 4)
    torch.testing.assert_close(y[..., :16], (given if one else given[..., None, :].expand_as(y))[..., :16], atol=.02, rtol=0)      # it begins as what is given
    assert y[..., 16:].abs().max() == 0                                  # and nothing else
    torch.testing.assert_close(count.sum(-1), q.sharp0.exp().expand(5, 3, 4)), torch.testing.assert_close(count[..., 14:], torch.zeros(5, 3, 4, 6, device=DEV))
    assert len(q.fresh0.exp().flatten().round(decimals=3).unique()) == 12 and abs(q.fresh0.exp().max().item() - 30) < 1e-3
    (y.sum() + (count * torch.randn_like(count)).sum() + fresh.sum() + none.sum()).backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in q.parameters()) and q.wish.weight.grad.abs().max() > 0       # an empty part can learn to be filled


def test_the_questions_are_made_as_written(model):
    """The kernel that makes the denoiser's questions in one go, against the steps written out: what they hold, how much everything counts, and every gradient; with an organ missing."""
    mem = copy.deepcopy(model.denoiser.place)
    with torch.no_grad():
        mem.lie.normal_(std=.1), mem.question.sharp0[0, 0].fill_(6.5), mem.question.fresh0[0, 1].fill_(5.5)      # (two at their limits)
        mem.fields.on[3] = False
    g = torch.Generator(DEV).manual_seed(4)
    x, out = torch.randn(501, 256, device=DEV, generator=g), []
    for fast in (False, True):
        FU.ENABLED = fast
        try:
            mem.zero_grad()
            z = x.clone().requires_grad_()
            q = mem.ask(z)
            g.manual_seed(9)
            sum((a * torch.randn(a.shape, device=DEV, generator=g))[..., :a.shape[-1] if a.ndim < 3 or a is not q[4] else mem.pairs].sum() for a in q).backward()
        finally:
            FU.ENABLED = True
        out.append(([a.detach() for a in q], {"x": z.grad, **{n: p.grad.clone() for n, p in mem.named_parameters() if p.grad is not None}}))
    (a, ga), (b, gb) = out
    for x, y in zip(a, b):
        torch.testing.assert_close(x, y, rtol=1e-4, atol=1e-5)
    assert ga.keys() == gb.keys() and {"question.wish.weight", "question.lean0", "question.norm.weight", "lie"} <= ga.keys()
    for n in ga:
        torch.testing.assert_close(ga[n], gb[n], rtol=2e-3, atol=2e-5 * float(ga[n].abs().max()), msg=lambda m, n=n: f"{n}: {m}")


# ---- the store, and who may read what

def test_candidates_are_the_codes_matches(model):
    """The integer addresses find exactly the sightings whose learned codes match above the no-match score, among the
    rows of the frame's world from an earlier life or at least window + 1 frames back."""
    mem, (c, *_) = model.denoiser.place, stream()
    loc, F_ = mem.location, c["valid"].shape[1]
    store = mem.store(B, F_ + 5, DEV)
    store.pos[:, :F_], store.world[:, :F_], store.life[:, :F_] = c["position"], c["world"].masked_fill(~c["valid"], -1), c["episode"]
    lane, row = torch.arange(B, device=DEV)[:, None].expand(B, F_), torch.arange(F_, device=DEV).expand(B, F_)
    facts = [z.flatten(0, 1) for z in (lane, row, c["position"], c["world"].masked_fill(~c["valid"], -1), c["episode"])]
    src, where, spans, _ = store.candidates(*facts, F_)
    S, cells = len(store.slots), store.slots
    code = c["position"].double() @ loc.W.double().T
    code = code[:, :, None] + loc.psi.double()[cells]
    found = 0
    for q in range(0, B * F_, 7):
        b, t = divmod(q, F_)
        old = (c["world"][b] == c["world"][b, t]) & c["valid"][b] & (row[0] < t) & ((row[0] < t - mem.window) | (c["episode"][b] != c["episode"][b, t]))
        match = torch.cos(code[b, t][None, :, None] - code[b][:, None]).mean(-1) > model.cfg["memory"]["null_score"]      # [F, reading, source]
        for k in range(0, S, 9):
            a, n = spans[q * S + k].tolist()
            got = src[a:a + n].long() - b * (F_ + 5) * S
            want = (match[:, k] & old[:, None] & c["valid"][b, t]).nonzero()
            assert torch.equal(got, want[:, 0] * S + want[:, 1])         # in time order
            found += n
    assert found > 1000 and torch.equal(where.long(), facts[0] * (F_ + 5) + facts[1])


def test_the_store_keeps_what_was_delivered(model):
    """Every organ's code at its place, and which are there: what came of a moment, how it surprised and the command carried out arrive with the next frame of its life, across
    chunks too, and never for a life's last; the command that led to it is another field."""
    data = stream()
    c, x, *_ = data
    f, (store, _), came = model.denoiser.place.fields, chunked(model, data), surprise(model, data[0])
    codes, there = store.split(f, slice(P, store.t))
    n = store.t - P                                                      # row P + j is frame P + j here: nothing was dropped
    torch.testing.assert_close(store.look[:, P:store.t].float(), x[0][:, P:, store.slots], atol=2e-3, rtol=2e-3)
    torch.testing.assert_close(codes["light"].float(), x[2][:, P:], atol=2e-3, rtol=2e-3), torch.testing.assert_close(codes["belief"].float(), c["belief"][:, P:], atol=4e-3, rtol=2e-3)
    assert (codes["command"].argmax(-1) == c["prev_action"][:, P:] + 1).all() and (store.at[:, P:store.t].long() == store.slot[M.window(c["fixation"][:, P:])].long()).all()
    goes_on = ~c["first"][:, P + 1:]
    for k in f.NEXT:
        assert torch.equal(there[k][:, :-1], goes_on) and not there[k][:, -1].any()
    ok = goes_on.nonzero(as_tuple=True)
    torch.testing.assert_close(codes["came"][:, :-1][ok][:, 0].float(), M.SYMLOG(c["reward"][:, P + 1:][ok]), atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(codes["surprised"][:, :-1][ok].float(), came[:, P + 1:][ok].float(), atol=2e-3, rtol=2e-3)
    assert (codes["executed"][:, :-1][ok].argmax(-1) == c["prev_action"][:, P + 1:][ok] + 1).all() and n == 3 * T
    moved = c["position"][:, P:] - c["position"][:, P - 1:-1]
    assert torch.equal(codes["moved"], (moved * ~c["first"][:, P:, None]).half())


def test_streaming_equals_chunked(model, monkeypatch):
    """The per-frame stream (context_pass) files the rows the chunks file: every organ's code, the keys, all four values, facts and quality, across chunks, a death and a new world.
    Each value's pass carries the earlier reads, so the reads agree too."""
    den, data = model.denoiser, stream()
    c, x, memory, noise = data
    (store, _), came = chunked(model, data), surprise(model, c)
    store.rekey(den.place.fields, store.t)
    for lane in range(B):
        bank, one = M.PlaceStream(den.place, 1, DEV, 16), lambda z, f: z[lane:lane + 1, f:f + 1]   # 16 rows: it grows
        for f in range(P, c["valid"].shape[1]):
            if one(c["first"], f):                                       # the temporal window is the life's
                cache = den.new_cache()
            pos = one(c["position"], f)
            bank.settle(one(c["reward"], f), one(c["terminated"], f), one(c["prev_action"], f), one(came, f))
            bank.read(pos, one(c["episode"], f), one(c["world"], f))
            draw = tuple(one(n, f) for n in noise)                       # the chunked form's own draw
            monkeypatch.setattr(M, "context_noise", lambda parts, tau, gen=None: tuple(tau * z + (1 - tau) * n for z, n in zip(parts, draw)))
            cache = M.context_pass(den, tuple(one(z, f) for z in x), one(c["prev_action"], f), tuple(one(m, f) for m in memory), one(c["fixation"], f), cache, pos, model.cfg,
                                   place=bank, belief=one(c["belief"], f))
        st, at = bank.rows, slice(P, store.t)
        assert st.t == store.t - P
        for k in ("pos", "world", "life", "quality", "look", "sharp", "at", "codes", "there"):
            torch.testing.assert_close(getattr(st, k)[0, :st.t], getattr(store, k)[lane, at], rtol=2e-3, atol=2e-3, msg=lambda m, k=k: f"{k}: {m}")
        for k in ("key", "kin"):
            torch.testing.assert_close(getattr(st, k)[0, :st.t], getattr(store, k)[lane, at], rtol=2e-3, atol=4e-3, msg=lambda m, k=k: f"{k}: {m}")
        a, b = st.value[:, 0, :st.t].float(), store.value[:, lane, at].float()
        assert (a - b).norm() < 3e-3 * b.norm()


def test_reads_are_causal(model):
    """A frame's row reaches only frames at least window + 1 later, in its own chunk and the next."""
    mem, data = model.denoiser.place, stream()
    h, t = torch.randn(B, P + 2 * T, 95, 256, generator=torch.Generator(DEV).manual_seed(3), device=DEV), P + T - 9
    out = []
    for poke in (0, 1):
        z, seen, store = h.clone(), [], mem.store(B, 80, DEV, blank=P)
        z[:, t] += poke
        for a in (0, T):
            run = run_chunk(model, store, data, a)
            with torch.no_grad():
                run(4, z[:, a:a + P + T])
            store.t += T
            seen.append(run.reads[2][:, P:])
        out.append(torch.cat([z.new_zeros(B, P, 62, 16), *seen], 1))
    same = (out[0] == out[1]).flatten(2).all(-1)
    assert same[:, :t].all() and same[:, t + 1:t + mem.window + 1].all() and not same[:, t + mem.window + 1:].all(1).any()


def test_what_came_is_not_told_to_who_foresees_it(model):
    """What came of a moment is in its row, and arrives with the next frame, which is the one the world foresees: the questions of that frame and of the three after it can't find it."""
    out, t, mem = [], P + T + 5, model.denoiser.place
    for more in (0., .9):
        data = stream()
        data[0]["reward"][:, t] += more
        store = mem.store(B, 80, DEV, blank=P)
        h, told = torch.randn(B, P + T, 95, 256, generator=torch.Generator(DEV).manual_seed(3), device=DEV), []
        for a in (0, T):
            run, mem.tally = run_chunk(model, store, data, a), []
            with torch.no_grad():
                run(0, h)
            told.append(mem.tally[0][-1].view(B, P + T, -1)[:, P:])
            mem.tally = None
            store.t += T
        out.append(torch.cat(told, 1))
    gap, row = (out[0] - out[1]).abs().amax(2), t - 1 - P                # frame P + j at j; the moment that brought the reward
    assert gap[1, :row + mem.window + 1].max() == 0 and gap[1, row + mem.window + 1:].max() > 1e-4
    assert gap[0, :30].max() == 0 and gap[0, 30:].max() > 1e-4           # the first stream dies at frame P + 30: an earlier life's can be asked at once


def test_compaction_changes_no_read(model):
    """A store with room for one chunk more than the longest world drops finished worlds; the rows it keeps, and what is
    read, are those of a store that keeps everything. Its saved state resumes it."""
    data = stream(n_chunks=6)
    whole, reads = chunked(model, data)
    tight, again = chunked(model, data, capacity=P + 6 * T - 1)          # one compaction, at the last chunk
    assert tight.t < whole.t
    n = min(int((tight.world[i, :tight.t] == tight.world[i, tight.t - 1]).sum()) for i in range(B))
    torch.testing.assert_close(tight.value[:, 1, tight.t - n:tight.t], whole.value[:, 1, whole.t - n:whole.t], rtol=0, atol=0)
    assert all(torch.equal(a[s], b[s]) for a, b in zip(reads, again) for s in a)
    state, fresh = tight.state(P), model.denoiser.place.store(B, tight.world.shape[1], DEV)
    fresh.load(state)
    assert fresh.t == tight.t and all(torch.equal(getattr(fresh, k)[:, :fresh.t], getattr(tight, k)[:, :fresh.t]) for k in M.PlaceStore.ROWS)
    with pytest.raises(ValueError, match="exceed"):
        chunked(model, data, capacity=P + 2 * T)


def test_zero_gates_are_the_world_without_memory_and_train(model):
    """At zero gates the denoiser's outputs equal its outputs without the memory; with gates, gradients reach every
    memory parameter through the activation-checkpointed bf16 training pass, none reaches the percepts through the keys,
    and the teacher passes read detached rows."""
    m = copy.deepcopy(model)
    den, cfg, (c, x, memory, _) = m.denoiser, m.cfg, stream(1)
    came = surprise(m, c)
    pv = percept(x, c, P, P + T)
    leaf = M.Percept(pv.p.clone().requires_grad_(), pv.g, pv.v.clone().requires_grad_(), pv.fix)
    run = lambda: den.place.run(den.place.store(B, P + T, DEV, blank=P), leaf, c, P, c["belief"][:, P:], came[:, P:])
    code = torch.randint(0, 9, (B, P + T), device=DEV)
    args = c["prev_action"], memory, c["fixation"], c["episode"], c["valid"], c["position"]
    with torch.no_grad():
        for gate in den.place.gate:
            gate.zero_()
        plain, with_memory = (den(x, (code, code), *args, r) for r in (None, run()))
        for gate in den.place.gate:
            gate.fill_(0.1)
    assert all(torch.equal(a, b) for a, b in zip(plain, with_memory))
    den.train()
    den.checkpoint = True
    boot = torch.tensor([False, True], device=DEV)
    with torch.autocast(DEV, torch.bfloat16):
        loss = M.shortcut_loss(den, x, *args, cfg["shortcut"], boot, True, place=run())
    loss.sum().backward()
    grads = {n: p.grad for n, p in den.place.named_parameters()}
    assert all(v is not None and v.isfinite().all() and v.abs().sum() > 0 for v in grads.values()), \
        [n for n, v in grads.items() if v is None or v.abs().sum() == 0]
    assert leaf.p.grad is None and leaf.v.grad is None


def test_dreams_never_write_the_real_store(model):
    """A fork copies its rows on its first write: what a dream commits leaves the real stream's rows unchanged, and the
    real stream's later rows never reach the dream."""
    den, (c, x, memory, _) = model.denoiser, stream(1)
    came = surprise(model, c)
    real, cache = M.PlaceStream(den.place, B, DEV, 64), den.new_cache()

    def live(bank, cache, f):
        one = lambda z: z[:, f:f + 1]
        bank.settle(one(c["reward"]), one(c["terminated"]), one(c["prev_action"]), one(came))
        bank.read(one(c["position"]), one(c["episode"]), one(c["world"]))
        return M.context_pass(den, tuple(map(one, x)), one(c["prev_action"]), tuple(map(one, memory)), one(c["fixation"]), cache,
                              one(c["position"]), model.cfg, place=bank, belief=one(c["belief"]))
    for f in range(P, P + 12):
        cache = live(real, cache, f)
    keep = [getattr(real.rows, k).clone() for k in (*M.PlaceStore.ROWS, "value")]
    dream, dreamt = real.fork(), cache
    for f in range(P + 12, P + 18):
        dreamt = live(dream, dreamt, f)
    assert all(torch.equal(a, getattr(real.rows, k)) for a, k in zip(keep, (*M.PlaceStore.ROWS, "value")))
    held = dream.rows.value.clone()
    live(real, cache, P + 13)
    assert real.rows.t == 13 and dream.rows.t == 18 and torch.equal(held, dream.rows.value)
    with pytest.raises(AssertionError, match="only read"):
        real.pick(torch.tensor([1, 1, 0], device=DEV)).commit(None, None, None)


# ---- Mamba

def test_mamba_asks_the_moments_of_its_world(model):
    """Each round against the plainest form, question by question; what it may ask is its own world's, from before these frames; an asker as it begins says nothing, and blends its whole
    past over four spans."""
    f, mind, data = model.denoiser.place.fields, model.belief.recollection, stream()
    st, S = chunked(model, data)[0], 20
    with torch.no_grad():
        past = mind.past(st)
        x, fresh = torch.randn(B, 2 * S, 256, device=DEV, generator=torch.Generator(DEV).manual_seed(6)), torch.zeros(B, S, dtype=torch.bool, device=DEV)
        fresh[0, 12] = True                                              # (the first stream enters another world there)
        codes, there = st.split(f, slice(0, st.t))
        whole = f.whole(codes, there)
        seen = mind.view(whole).unflatten(-1, (len(mind.layers), -1))
        mind.tally = []
        said = [mind(x, past, fresh, k) - x for k in range(len(mind.layers))]
        rounds, mind.tally = mind.tally, None
        assert len({tuple(s.flatten()[:4].tolist()) for s in said}) == 3 and all(s[:, 1::2].abs().max() == 0 for s in said)      # each says its own; commands hear nothing
        for k, (y, count, recent, none, w) in enumerate(rounds):
            for b, t in ((0, 0), (0, 11), (0, 12), (1, 0), (1, S - 1)):
                rows = [r for r in range(st.t) if int(st.world[b, r]) == int(st.world[b, st.t - 1]) >= 0] if (b, t) != (0, 12) else []
                part = mind.question[k].part
                for h in range(mind.question[k].H):
                    if not rows:
                        assert w[b, t, h].abs().max() == 0
                        continue
                    age = torch.tensor([float(st.t + t - r) for r in rows], device=DEV).log()
                    key = f.moment({n: v[b, rows] for n, v in codes.items()}, {n: v[b, rows] for n, v in there.items()})
                    z = torch.zeros(len(rows), mind.question[k].P, device=DEV).index_add(1, part, key * y[b, t, h]) @ count[b, t, h] - recent[b, t, h] * (age - age.min())
                    p = torch.cat([none[b, t, h][None], z]).softmax(0)[1:]
                    torch.testing.assert_close(w[b, t, h, rows], p, atol=1e-4, rtol=2e-3)
                    assert (w[b, t, h].sum() - p.sum()).abs() < 1e-4     # and nothing of any other row
        torch.testing.assert_close(past.what[:, :st.t], seen.flatten(-2), atol=1e-4, rtol=1e-3)
        new = M.Recollection(256, model.cfg, f).to(DEV)
        new.tally = []
        assert torch.equal(new(x, new.past(st), None, 1), x)
        y, count, recent, none, w = (z[1, 0] for z in new.tally[0])
        ages = (st.t - past.born[1]).float()[past.born[1] >= 0]
        mean = [float((q[past.born[1] >= 0] * ages).sum() / q.sum()) for q in w]
        assert y.abs().max() == 0 and mean[0] > .8 * float(ages.mean()) and mean[0] > mean[1] > mean[2] > mean[3], (mean, float(ages.mean()))


def test_a_later_round_hears_the_ones_before(model):
    """What only the first round reads of the memories moves the questions of the second and the third, at that step, and none of the first's; what only the third reads moves no question."""
    mind, st = model.belief.recollection, chunked(model, stream())[0]
    x, n = torch.randn(B, 12, 256, device=DEV, generator=torch.Generator(DEV).manual_seed(8)), model.cfg["memory"]["asking"]["mamba"]["values"]
    past, asked = mind.past(st), []
    for k in (None, 0, 2):
        what = past.what.clone()
        if k is not None:
            what[..., k * n:(k + 1) * n] += 3
        mind.tally = []
        with torch.no_grad():
            model.belief(x, (*model.belief.initial(B, DEV)[:-1], M.Past(past.key, what, past.born, past.now)))
        asked.append([torch.cat([q.flatten() for q in r[:4]]) for r in mind.tally])
        mind.tally = None
    moved = [[float((a - b).abs().max()) for a, b in zip(asked[0], other)] for other in asked[1:]]
    assert moved[0][0] == 0 and min(moved[0][1:]) > 1e-3 and moved[1] == [0, 0, 0], moved


@pytest.fixture(scope="module")
def games(model):
    """Two streams of real games, as the trainer sees them: some hundreds of frames lived already, then a long chunk."""
    cfg = model.cfg
    every = D.load_split(cfg)["train"]
    eps = [e for c in cfg["data"]["corpora"] for e in [e for e in every if e.store == c["store"]][:12]]
    s = D.Streams(eps, B, P, 3, cfg["memory"]["sensor"], cfg["data"]["corpora"])
    longest = max(sum(eps[i].T + 1 for i in w) for w in D.worlds(eps))
    st = model.denoiser.place.store(B, longest + P + 256, DEV, blank=P)
    state = [model.belief.initial(B, DEV), torch.zeros(B, P + 1, 256, device=DEV), model.record.zero(B, DEV)]
    for k in range(5):
        c = s.next(64)
        if k:
            live(model, st, c, state)
        state = live(model, st, c, state)[1] if not k else state
        st.t += 64
    return st, s.next(256), state


def live(model, st, c, state):
    """The trainer's pass over a chunk, without gradient and always with the same noise -> (aside, the state after)."""
    t, aside = TR.tensors({k: v for k, v in c.items() if k != "frames"}, DEV), []
    with torch.no_grad(), torch.random.fork_rng(devices=[DEV]), TR.autocast(torch.device(DEV), model.cfg):
        TR.settle(model, st, t, P, state[1][:, -1])
        torch.manual_seed(7)
        _, *after = TR.p1_losses(model, c, state[0], state[1], model.cfg, np.zeros(B, bool), 0, state[2], st, aside=aside)
    return aside[0], after


def test_long_chunks_ask_like_short_ones(model, games):
    """256 frames at once, with what Mamba may ask renewed every 64: the beliefs and the rows of four chunks of 64."""
    st, c, state = games
    long, short = st.clone(), st.clone()
    a, _ = live(model, long, c, state)
    got = []
    for i in range(4):
        b, state = live(model, short, {k: v[:, 64 * i:P + 64 * (i + 1)] for k, v in c.items()}, state)
        got.append(b)
        short.t += 64
    for k in ("before", "after"):
        x, y = a[k], torch.cat([g[k] for g in got], 1)
        gap = ((x - y).square().mean((0, 2)) / y.square().mean()).sqrt()
        assert gap.max() < .02, (k, gap)
    new = slice(st.t, st.t + 256)
    x, y = long.codes[:, new].float(), short.codes[:, new].float()
    assert torch.equal(long.there[:, new], short.there[:, new]) and (x - y).norm() < .02 * y.norm()
    poor, (_, _, _) = {k: v.copy() for k, v in c.items()}, games          # and the renewal is not vacuous: what came in the first 64 frames is asked in the next
    kept, mind = [], model.belief.recollection
    for more in (0., .9):
        poor["reward"][:, P + 10] = c["reward"][:, P + 10] + more
        mind.tally = []
        live(model, st.clone(), poor, games[2])
        kept.append([w[..., st.t - 1:st.t + 64].sum(-1) for *_, w in mind.tally[len(mind.layers):2 * len(mind.layers)]])
        mind.tally = None
    assert max(float(w.max()) for w in kept[0]) > 1e-3 and max(float((x - y).abs().max()) for x, y in zip(*kept)) > 1e-5


def test_the_eye_and_the_trainer_run_the_same_mamba(model, games):
    """The look pass runs Mamba frame by frame in a compiled graph, with a past of constant size renewed every 64 frames; the trainer, a chunk at once: the same beliefs, for the same
    looks. And with nobody reading the windows, no window is scored."""
    from saccade.gaze_rollout import LookHead, Rollout
    st, c, state = games
    c = {k: v[:, :P + 160] for k, v in c.items()}
    a, _ = live(model, st.clone(), c, state)
    eyes, width, one = st.clone(), 2 * model.denoiser.W, torch.ones((), device=DEV)
    model.belief.recollection.room = eyes.world.shape[1]
    data = {k: torch.as_tensor(v, device=DEV) for k, v in c.items()}
    fix = c["fixation"][:, P:]
    u = (torch.as_tensor((fix[..., 0] - 1) * 7 + fix[..., 1] - 1, device=DEV, dtype=torch.float64) + .5) / len(M.CENTRES)
    with torch.no_grad(), TR.autocast(torch.device(DEV), model.cfg):
        TR.settle(model, eyes, {k: v for k, v in data.items() if k != "frames"}, P, state[1][:, -1])

    class Audit:
        def __init__(self, steps):
            self.by_step, self.beliefs, self.features = steps, [], {}

        def before(self, t, carry, pred):
            self.beliefs.append(pred.clone())

        def after(self, t, prior, features, *_):
            self.features[t] = features.clone()
    seen = []
    for steps in ((), (P + 3, P + 100)):
        roll, audit = Rollout(model, LookHead(width, [48, 96]).to(DEV), torch.zeros(width, device=DEV), torch.ones(width, device=DEV), one * .125, one * 0, 32, True), Audit(steps)
        look, _ = roll(data, P, state[0], state[1], state[2], u, model.cfg["shortcut"]["context_signal"], 5, audit, eyes)
        assert torch.equal(M.CENTRES.to(DEV)[look], torch.as_tensor(fix, device=DEV)) and len(roll.graphs) == 1 + bool(steps)
        assert all(audit.features[t].shape[-1] == width for t in steps)
        seen.append(torch.stack(audit.beliefs, 1).float() * (~data["first"][:, P:])[..., None])
    for b in seen:
        gap = (b - a["before"]).square().mean((0, 2)).sqrt() / a["before"].square().mean().sqrt()
        assert gap.max() < .03, gap
