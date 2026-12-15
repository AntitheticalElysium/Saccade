"""The place memory (AGENT.md decision 6, current form 12-03; saccade/model.py PlaceMemory) on the CPU: the read's
route against a brute-force reference, the chunked writer against the streaming one across chunks and an episode
change, causality, zero gates, the sampler's copy-on-write. Its equality with the trained four-store experiment is
artifacts/experiments/20261203_place_canonical (GPU).
Run: .venv/bin/python -m pytest saccade/tests/test_place.py -q
"""
import copy

import pytest
import torch

from saccade import model as M, train as TR

B, P, T = 2, 8, 24                                                       # lanes, prefix, new frames per chunk


@pytest.fixture(scope="module")
def mem():
    cfg = TR.load_cfg()
    torch.manual_seed(0)
    model = M.M0(cfg)
    TR.set_location(model, cfg)
    g = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for p in model.denoiser.place.parameters():                      # an untrained store reads its zero prior
            p.copy_(torch.randn(p.shape, generator=g) * 0.05)
    return model.denoiser.place


def episodes(n_chunks=2, seed=2):
    """Global frames [B, F] (the first chunk's prefix empty): lane 1 starts a new episode mid-way; walks of -1/0/+1
    steps, so poses repeat."""
    F_ = P + n_chunks * T
    g = torch.Generator().manual_seed(seed)
    uid = torch.ones(B, F_, dtype=torch.long)
    uid[1] = 5
    ts = torch.arange(F_).expand(B, F_).clone() - P + 3                  # lane 0 starts 3 frames into its episode
    cut = P + n_chunks * T // 2 + 5                                      # inside the last chunk's new frames
    uid[1, cut:], ts[1, cut:] = 6, torch.arange(F_ - cut)
    pos = torch.randint(-1, 2, (B, F_, 2), generator=g).cumsum(1)
    pos[1, cut:] = torch.randint(-1, 2, (F_ - cut, 2), generator=g).cumsum(0)
    valid = torch.ones(B, F_, dtype=torch.bool)
    valid[:, :P] = False
    fix = torch.randint(1, 8, (B, F_, 2), generator=g)
    h = [torch.randn(B, F_, M.NT, 256, generator=g).bfloat16().float() for _ in range(4)]   # each store's writing layer's
    return uid, ts, pos, valid, fix, h                                   # states, bf16 as under training's autocast (the
                                                                         # pending ones are carried in bf16)


def chunked(mem, uid, ts, pos, valid, fix, h):
    """Every frame's reads per store [B, F, SLOTS c] from consecutive chunks (prefix P), the state carried."""
    st, out = mem.empty(B, P, "cpu"), {s: torch.zeros(B, uid.shape[1], M.SLOTS * mem.c) for s in range(4)}
    for a in range(0, uid.shape[1] - P, T):
        sl = slice(a, a + P + T)
        run = mem.run(st, pos[:, sl], ts[:, sl], fix[:, sl], uid[:, sl], valid[:, sl], P)
        for s in range(4):
            out[s][:, sl] = torch.where(valid[:, sl, None], mem.chunk(s, h[s][:, sl], run), out[s][:, sl])
        st = run.next_state()
    return out


def reference_route(mem, uid, ts, pos, valid):
    """Decision 6 item 4 by brute force, in float64: per frame, every earlier sighting since the store's start."""
    loc = mem.location
    cells = loc.world.nonzero()[:, 0].tolist()
    W, psi = loc.W.double(), loc.psi.double()
    code = lambda p, k: p.double() @ W.T + psi[k]
    sim = lambda a, b: torch.cos(a - b).mean().item()
    supported, rows = set(), set()
    for b, t in valid.nonzero().tolist():
        here = [u for u in range(uid.shape[1]) if valid[b, u] and uid[b, u] == uid[b, t]]
        first = {}
        for u in here:
            first.setdefault(tuple(pos[b, u].tolist()), ts[b, u].item())
        old = [p for p, f in first.items() if f <= ts[b, t] - mem.window - 1]
        recent = {tuple(pos[b, u].tolist()) for u in here if ts[b, t] - mem.recent <= ts[b, u] < ts[b, t]}
        if tuple(pos[b, t].tolist()) in old:
            supported.add((b, t))
        for d in cells if old else []:
            q = code(pos[b, t], d)
            score = lambda ps: max((sim(q, code(torch.tensor(p), k)), p, k) for p in ps for k in cells)
            best = score(old)
            rival = score(recent)[0] if recent else -1e9
            if best[0] > mem.null and best[0] >= rival:
                rows.add((b, t, d, best[2], best[1]))
    return supported, rows


def test_route_equals_brute_force(mem):
    uid, ts, pos, valid, *_ = episodes(1)
    seen = torch.cat([uid[..., None], ts[..., None], pos], -1).masked_fill(~valid[..., None], -1)
    sup, a = mem.route(seen, uid, ts, pos, valid)
    ref_sup, ref_rows = reference_route(mem, uid, ts, pos, valid)
    assert set(map(tuple, sup.nonzero().tolist())) == ref_sup and ref_sup
    phase = mem.location.phase
    donors = {tuple(p.tolist()): p for p in pos.reshape(-1, 2)}
    got = {(b, t, d, s, next(k for k, p in donors.items() if torch.allclose(phase(p), g, rtol=0, atol=1e-5)))
           for b, t, d, s, g in zip(a.lane.tolist(), a.time.tolist(), a.dst.tolist(), a.src.tolist(), a.g_phase[a.group])}
    assert got == ref_rows and len(got) > 20


def test_streaming_equals_chunked(mem):
    """The chunk solve (one factorisation per chunk, pending frames from the carried state, the next chunk's prefix
    read again) and the per-frame stream (PlaceStream: one write, then one read) give every frame the same reads, across
    chunks and an episode change; the prefix frames' reads repeat the previous chunk's."""
    uid, ts, pos, valid, fix, h = episodes()
    ref = chunked(mem, uid, ts, pos, valid, fix, h)
    stream = M.PlaceStream(mem, B, "cpu")
    for f in range(P, uid.shape[1]):
        one = lambda z: z[:, f:f + 1]
        stream.read(one(pos), one(ts), one(uid), one(fix))
        for s in range(4):
            torch.testing.assert_close(stream.values[s][:, 0], ref[s][:, f], rtol=1e-4, atol=1e-5)
        stream.capture = [one(z) for z in h]
        stream.commit()
    st, again = mem.empty(B, P, "cpu"), {}
    for a in (0, T):                                                     # the second chunk's prefix = the first's tail
        sl = slice(a, a + P + T)
        run = mem.run(st, pos[:, sl], ts[:, sl], fix[:, sl], uid[:, sl], valid[:, sl], P)
        again[a] = [mem.chunk(s, h[s][:, sl], run) for s in range(4)][0]
        st = run.next_state()
    torch.testing.assert_close(again[T][:, :P], again[0][:, T:], rtol=1e-4, atol=1e-5)


def test_reads_are_causal(mem):
    """A frame's state reaches only frames at least window + 1 later (World-T3 writes a frame leaving the window)."""
    uid, ts, pos, valid, fix, h = episodes()
    t = P + T - 3                                                        # its write lands in the next chunk
    poked = [z.clone() for z in h]
    poked[2][:, t] += 1
    a, b = (chunked(mem, uid, ts, pos, valid, fix, z) for z in (h, poked))
    assert torch.equal(a[2][:, :t + mem.window + 1], b[2][:, :t + mem.window + 1])
    assert not torch.equal(a[2][0, t + mem.window + 1], b[2][0, t + mem.window + 1])


def test_zero_gates_are_the_world_without_memory_and_train(mem):
    """At zero gates the denoiser's outputs equal its outputs without the memory; with gates, gradients reach every
    memory parameter through the activation-checkpointed training pass, and the teacher passes read detached rows."""
    cfg = TR.load_cfg()
    torch.manual_seed(0)
    model = M.M0(cfg)
    den = model.denoiser
    g = torch.Generator().manual_seed(4)
    with torch.no_grad():                                                # off the zero-initialised heads and adaLN: a
        for p in den.parameters():                                       # denoiser whose outputs depend on its inputs
            p.add_(torch.randn(p.shape, generator=g) * 0.02)
    den.place.load_state_dict(mem.state_dict())
    uid, ts, pos, valid, fix, _ = episodes(1)
    g = torch.Generator().manual_seed(3)
    x = (torch.randn(B, P + T, M.N, 16, generator=g), torch.randn(B, P + T, M.G, 64, generator=g),
         torch.randn(B, P + T, 8, generator=g))
    code = torch.randint(0, 9, (B, P + T), generator=g)
    act, belief = torch.randint(0, 17, (B, P + T), generator=g), torch.randn(B, P + T, 4, 256, generator=g)
    run = lambda: den.place.run(den.place.empty(B, P, "cpu"), pos, ts, fix, uid, valid, P)
    with torch.no_grad():
        for gate in den.place.gate:
            gate.zero_()
        plain = den(x, (code, code), act, belief, fix, uid, valid, pos=pos)
        with_memory = den(x, (code, code), act, belief, fix, uid, valid, run(), pos=pos)
    assert all(torch.equal(a, b) for a, b in zip(plain, with_memory))
    with torch.no_grad():
        for gate in den.place.gate:
            gate.fill_(0.1)
    den.train()
    den.checkpoint = True
    sc = cfg["edm"]["shortcut"]
    boot = torch.tensor([False, True])
    loss = M.shortcut_loss(den, x, act, belief, fix, uid, valid, sc, boot, True, place=run(), pos=pos)
    loss.sum().backward()
    grads = {n: p.grad for n, p in den.place.named_parameters()}
    assert all(v is not None and v.isfinite().all() and v.abs().sum() > 0 for v in grads.values()), \
        [n for n, v in grads.items() if v is None or v.abs().sum() == 0]


def test_dreams_never_write_the_real_store(mem):
    """PlaceStream.fork is copy-on-write: frames committed in a dream leave the real stream's store, pending writes and
    sightings unchanged."""
    uid, ts, pos, valid, fix, h = episodes(1)
    real = M.PlaceStream(mem, B, "cpu")
    for f in range(P, P + 12):
        one = lambda z: z[:, f:f + 1]
        real.read(one(pos), one(ts), one(uid), one(fix))
        real.capture = [one(z) for z in h]
        real.commit()
    before = copy.deepcopy((real.P, real.Wd, real.uid, real.seen, [w for w, _ in real.pending]))
    dream = real.fork()
    for f in range(P + 12, P + 20):
        one = lambda z: z[:, f:f + 1]
        dream.read(one(pos), one(ts), one(uid), one(fix))
        dream.capture = [one(z) + 1 for z in h]
        dream.commit()
    after = (real.P, real.Wd, real.uid, real.seen, [w for w, _ in real.pending])
    flat = lambda z: [t for t in torch.utils._pytree.tree_leaves(z)]
    assert all(torch.equal(a, b) for a, b in zip(flat(before), flat(after)))
    assert not torch.equal(dream.Wd, real.Wd)


@torch.no_grad()
def test_stream_rebases_a_changed_prior_without_touching_its_parent(mem):
    """The chunk convention keeps data-only evidence when slow prior weights change."""
    memory = copy.deepcopy(mem)
    uid, ts, pos, _, fix, hidden = episodes(1)
    real = M.PlaceStream(memory, B, "cpu")
    for frame in range(P, P + 10):
        one = lambda array: array[:, frame:frame + 1]
        real.read(one(pos), one(ts), one(uid), one(fix))
        real.capture = [one(value) for value in hidden]
        real.commit()
    dream = real.fork()
    saved = real.W.clone()
    split = real.Wd.clone()
    for store in memory.stores:
        store.W2_0.add_(0.0125)
    dream._sync_prior()
    current = torch.stack([store.W2_0 for store in memory.stores])
    expected = split + current @ (memory.lam * real.P).float()
    torch.testing.assert_close(dream.W, expected, atol=2e-6, rtol=2e-5)
    assert torch.equal(real.W, saved)
