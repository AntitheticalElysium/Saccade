"""The experience store and its two readers (AGENT.md decision 6, current form 12-22; saccade/model.py PlaceMemory and
Association): candidates and reads against direct references (the location code's own matches, the clock itself), the
chunked writer against the streaming one across chunks, lives and worlds, causality, compaction, zero gates, copy-on-write
dreams, Mamba's table against its sum by definition. Its equality with Codex's implementation on trained weights is
artifacts/experiments/20261222_memory_canonical.
Run: MAMBA_DETERMINISTIC=1 .venv/bin/python -m pytest saccade/tests/test_place.py -q
"""
import copy
import math

import pytest
import torch
import torch.nn.functional as F

from saccade import model as M, train as TR

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="the reader is a CUDA kernel")
B, P, T, DEV = 2, 8, 24, "cuda"                                          # lanes, prefix, new frames per chunk


@pytest.fixture(scope="module")
def model():
    cfg = TR.load_cfg()
    torch.manual_seed(0)
    m = M.M0(cfg).to(DEV)
    TR.set_location(m, cfg)
    g = torch.Generator(DEV).manual_seed(1)
    with torch.no_grad():                                                # off the zero-initialised gates and heads
        for p in [*m.denoiser.parameters(), *m.belief.association.parameters()]:
            p.add_(torch.randn(p.shape, generator=g, device=DEV) * 0.03)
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
    memory = gauss(4, 256), gauss(M.N, 1024)                             # the belief's tokens and the record
    return dict(episode=life, world=world, first=first, position=pos, valid=valid, prev_action=act,
                fixation=draw(1, 8, B, F_, 2)), x, memory, tuple(torch.randn_like(z) for z in x)


def cut(c, a, b):
    return {k: v[:, a:b] for k, v in c.items()}


def percept(x, c, a, b):
    return M.Percept(*(z[:, a:b] for z in x), c["fixation"][:, a:b])


def chunked(model, data, capacity=200, chunks=None):
    """The chunks in their context role through the store: the store after them."""
    c, x, memory, noise = data
    den = model.denoiser
    store, F_ = den.place.store(B, capacity, DEV, blank=P), c["valid"].shape[1]
    reads = []
    for a in range(0, F_ - P if chunks is None else chunks * T, T):
        cc, sl = cut(c, a, a + P + T), slice(a, a + P + T)
        store.room(T, P)
        run = den.place.run(store, percept(x, c, a + P, a + P + T), cc, P)
        zc = tuple(7 / 8 * z[:, sl] + 1 / 8 * n[:, sl] for z, n in zip(x, noise))
        code = torch.full(cc["valid"].shape, M.shortcut_code(7, 3, 8), device=DEV)
        with torch.no_grad():
            den(zc, (code, code), cc["prev_action"], tuple(m[:, sl] for m in memory), cc["fixation"], cc["episode"], cc["valid"], cc["position"], run)
        store.t += T
        reads.append(run.reads)
    return store, reads


def test_candidates_are_the_codes_matches(model):
    """The integer addresses find exactly the sightings whose learned codes match above the no-match score, among the
    rows of the frame's world from an earlier life or at least window + 1 frames back."""
    mem, (c, *_) = model.denoiser.place, stream()
    loc, F_ = mem.location, c["valid"].shape[1]
    store = mem.store(B, F_ + 5, DEV)
    store.append(slice(0, F_), torch.zeros(1, device=DEV), c["position"], c["world"].masked_fill(~c["valid"], -1), c["episode"])
    lane, row = torch.arange(B, device=DEV)[:, None].expand(B, F_), torch.arange(F_, device=DEV).expand(B, F_)
    facts = [z.flatten(0, 1) for z in (lane, row, c["position"], c["world"].masked_fill(~c["valid"], -1), c["episode"])]
    src, where, spans = store.candidates(*facts, F_)
    S, cells = len(store.slots), store.slots
    code = c["position"].double() @ loc.W.double().T
    code = code[:, :, None] + loc.psi.double()[cells]
    found = 0
    for q in range(0, B * F_, 7):
        b, t = divmod(q, F_)
        old = (c["world"][b] == c["world"][b, t]) & c["valid"][b] & (row[0] < t) & ((row[0] < t - mem.window) | (c["episode"][b] != c["episode"][b, t]))
        match = torch.cos(code[b, t][None, :, None] - code[b][:, None]).mean(-1) > mem.null      # [F, reading, source]
        for k in range(0, S, 9):
            a, n = spans[q * S + k].tolist()
            got = src[a:a + n].long() - b * (F_ + 5) * S
            want = (match[:, k] & old[:, None] & c["valid"][b, t]).nonzero()
            assert torch.equal(got, want[:, 0] * S + want[:, 1])         # in time order
            found += n
    assert found > 1000 and torch.equal(where.long(), facts[0] * (F_ + 5) + facts[1])


def direct(mem, s, x, store, index, key, val):
    """The read by definition: every candidate's own clock, softmax and stick-breaking over padded lists."""
    src, where, spans = (z.long() for z in index)
    S, m = len(store.slots), int(spans[:, 1].max())
    back = torch.arange(m, device=DEV)[None]                             # 0 = the newest
    ok = back < spans[:, 1:]
    off = src[(spans[:, :1] + spans[:, 1:] - 1 - back).clamp(min=0)] * ok
    age = (where.repeat_interleave(S)[:, None] - off // S).clamp(1, len(mem.clock_basis) - 1).float()
    sim = mem.match(store.sim)[off % S, torch.arange(len(spans), device=DEV)[:, None] % S]
    q = mem.query(x[:, :, store.slots].flatten(0, 2))
    k = key.flatten(0, 2)[off] + mem.clock(torch.stack([age.log(), sim], -1))
    z = (k.unflatten(-1, (mem.H, -1)) * q.view(len(q), 1, mem.H, -1)).sum(-1) / mem.hd ** 0.5 + store.quality.flatten()[off // S][..., None]
    z = z.masked_fill(~ok[..., None], -torch.inf)
    soft = torch.cat([mem.miss(q)[:, None, :mem.soft], z[..., :mem.soft]], 1).softmax(1)[:, 1:]
    left = F.pad(-F.softplus(z[..., mem.soft:]).cumsum(1), (0, 0, 1, -1)).exp()
    y = torch.einsum("qmh,qmc->qhc", torch.cat([soft, torch.sigmoid(z[..., mem.soft:]) * left], -1), val.flatten(0, 2)[off])
    return torch.einsum("qhj,hkj->qk", y, mem.output[s]).view(*x.shape[:2], S, mem.c)


def test_read_and_gradients_equal_the_direct_computation(model):
    """The kernel with its interpolated clock against the definition, over a chunk whose frames read earlier chunks' rows
    and their own chunk's: the reads, and the gradients of the hidden states and of every reader and writer weight."""
    mem, data = model.denoiser.place, stream()
    c, x, *_ = data
    store, _ = chunked(model, data, chunks=2)
    g, a = torch.Generator(DEV).manual_seed(5), 2 * T
    h, weight = (torch.randn(B, P + T, n, w, generator=g, device=DEV) for n, w in ((95, 256), (62, 16)))
    scale, out = torch.rand(B, P + T, generator=g, device=DEV) * 0.9 + 0.1, []
    for kernel in (True, False):
        mem.zero_grad()
        z = h.clone().requires_grad_()
        run = mem.run(store, percept(x, c, a + P, a + P + T), cut(c, a, a + P + T), P)
        run.scale = scale
        run(0, z), run(2, z)                                             # the first read writes the quality
        y = run.reads[1]
        if not kernel:
            at = slice(store.t, store.t + T)
            key, val = store.key.float(), store.value[1].float()
            key[:, at], val[:, at] = run.key.float(), mem.value(1, z[:, P:].detach(), c["fixation"][:, a + P:a + P + T], store.slots)
            y = direct(mem, 1, z, store, run.index, key, val)
        (y * weight).sum().backward()
        out.append((y.detach(), {"x": z.grad, **{n: p.grad.clone() for n, p in mem.named_parameters() if p.grad is not None}}))
    (y, gy), (r, gr) = out
    torch.testing.assert_close(y, r, rtol=2e-3, atol=2e-4)
    assert gy.keys() == gr.keys() and {"key.0.weight", "clock.0.weight", "phi_v.1.weight", "where.weight", "output"} <= gy.keys()
    for n in gr:
        assert (gy[n] - gr[n]).norm() < 1e-2 * gr[n].norm(), n
    assert mem.clock_error() < 1e-3


def test_streaming_equals_chunked(model, monkeypatch):
    """The per-frame stream (context_pass) writes the rows the chunks write: keys, all four values, facts and quality,
    across chunks, a death and a new world. Each value's pass carries the earlier reads, so the reads agree too."""
    den, data = model.denoiser, stream()
    c, x, memory, noise = data
    store, _ = chunked(model, data)
    for lane in range(B):
        bank, one = M.PlaceStream(den.place, 1, DEV, 16), lambda z, f: z[lane:lane + 1, f:f + 1]   # 16 rows: it grows
        for f in range(P, c["valid"].shape[1]):
            if one(c["first"], f):                                       # the temporal window is the life's
                cache = den.new_cache()
            pos = one(c["position"], f)
            bank.read(pos, one(c["episode"], f), one(c["world"], f))
            draw = tuple(one(n, f) for n in noise)                       # the chunked form's own draw
            monkeypatch.setattr(M, "context_noise", lambda parts, tau, gen=None: tuple(tau * z + (1 - tau) * n for z, n in zip(parts, draw)))
            cache = M.context_pass(den, tuple(one(z, f) for z in x), one(c["prev_action"], f), tuple(one(m, f) for m in memory),
                                   one(c["fixation"], f), cache, pos, model.cfg, place=bank)
        st, at = bank.rows, slice(P, store.t)
        assert st.t == store.t - P
        for k in ("pos", "world", "life", "quality"):
            assert torch.equal(getattr(st, k)[0, :st.t], getattr(store, k)[lane, at]), k
        torch.testing.assert_close(st.key[0, :st.t], store.key[lane, at], rtol=2e-3, atol=2e-3)
        a, b = st.value[:, 0, :st.t].float(), store.value[:, lane, at].float()
        assert (a - b).norm() < 3e-3 * b.norm()


def test_reads_are_causal(model):
    """A frame's row reaches only frames at least window + 1 later, in its own chunk and the next."""
    mem, (c, x, *_) = model.denoiser.place, stream()
    h, t = torch.randn(B, P + 2 * T, 95, 256, generator=torch.Generator(DEV).manual_seed(3), device=DEV), P + T - 9
    out = []
    for poke in (0, 1):
        z, seen, store = h.clone(), [], mem.store(B, 80, DEV, blank=P)
        z[:, t] += poke
        for a in (0, T):
            run = mem.run(store, percept(x, c, a + P, a + P + T), cut(c, a, a + P + T), P)
            with torch.no_grad():
                run(4, z[:, a:a + P + T])
            store.t += T
            seen.append(run.reads[2][:, P:])
        out.append(torch.cat([z.new_zeros(B, P, 62, 16), *seen], 1))
    same = (out[0] == out[1]).flatten(2).all(-1)
    assert same[:, :t].all() and same[:, t + 1:t + mem.window + 1].all() and not same[:, t + mem.window + 1:].all(1).any()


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
    pv = percept(x, c, P, P + T)
    leaf = M.Percept(pv.p.clone().requires_grad_(), pv.g, pv.v.clone().requires_grad_(), pv.fix)
    run = lambda: den.place.run(den.place.store(B, P + T, DEV, blank=P), leaf, c, P)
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
    real, cache = M.PlaceStream(den.place, B, DEV, 64), den.new_cache()

    def live(bank, cache, f):
        one = lambda z: z[:, f:f + 1]
        bank.read(one(c["position"]), one(c["episode"]), one(c["world"]))
        return M.context_pass(den, tuple(map(one, x)), one(c["prev_action"]), tuple(map(one, memory)), one(c["fixation"]), cache,
                              one(c["position"]), model.cfg, place=bank)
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
        real.pick(torch.tensor([1, 1, 0], device=DEV)).commit(None, None)


def test_the_association_is_its_sum(model):
    """Mamba's table against the read by definition, across chunk lengths, deaths and new worlds; one frame at a time, as
    the look pass runs it (the carry reset before the frame), the same; the gradient reaches the addresses."""
    from saccade.gaze_rollout import reset_carry

    a, n = model.belief.association, 90
    g = torch.Generator(DEV).manual_seed(4)
    x = torch.randn(3, 2 * n, 256, generator=g, device=DEV)
    first = torch.rand(3, n, generator=g, device=DEV) < 0.08
    fresh = first & (torch.rand(3, n, generator=g, device=DEV) < 0.4)
    first[:, 0] = fresh[:, 0] = True
    p, u = x[:, ::2], x[:, 1::2]
    k, v = a.key(a.norm(u)).softmax(-1), a.value(p).softmax(-1)
    world, life = fresh.cumsum(1), first.cumsum(1)
    t = torch.arange(n, device=DEV)
    ok = (world[:, :, None] == world[:, None]) & (t[None, :] <= t[:, None]) & ((t[None, :] <= t[:, None] - a.lag) | (life[:, None] < life[:, :, None])) & ~first[:, None]
    w = (a.query(a.norm(p)).softmax(-1) @ F.pad(k[:, :-1], (0, 0, 1, 0)).transpose(1, 2)) * ok
    r = (w @ v) / w.sum(-1, keepdim=True).clamp_min(1e-10)
    want = p + a.read(torch.cat([a.norm(p), 16 * ((r + 1e-9).sqrt() - math.sqrt(1e-9))], -1))
    out, c, at = [], a.initial(3, DEV), 0
    for size in (3, 1, 40, 7, 39):
        y, c = a(x[:, 2 * at:2 * (at + size)], c, first[:, at:at + size], fresh[:, at:at + size])
        out.append(y)
        at += size
    torch.testing.assert_close(torch.cat(out, 1)[:, ::2], want, rtol=1e-4, atol=2e-5)
    c, step = a.initial(3, DEV), []
    for i in range(n):
        y, c = a(x[:, 2 * i:2 * i + 2], reset_carry((c,), first[:, i], fresh[:, i])[0])
        step.append(y)
    torch.testing.assert_close(torch.cat(step, 1)[:, ::2], want, rtol=1e-4, atol=2e-5)
    y, _ = a(x, a.initial(3, DEV), first, fresh)
    y.square().sum().backward()
    assert all(q.grad is not None and q.grad.abs().sum() > 0 for q in a.parameters())
    a.zero_grad()
