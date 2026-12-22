"""The 3D arm's parts against their definitions, on a synthetic walk in a room (exact poses, exact depths).
Run: PYTHONPATH=<this folder> MAMBA_DETERMINISTIC=1 python -P -m pytest test_arm.py -q
Without a GPU, the kernels interpreted (slow): ARM_DEVICE=cpu TRITON_INTERPRET=1 CUDA_VISIBLE_DEVICES= , the same line"""
import copy, math, os

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from saccade import model as M, space as SP, train as TR

B, P, T, DEV = 2, 8, 24, os.environ.get("ARM_DEVICE", "cuda")
FOCAL = 32 / np.tan(np.radians(40))


def room(L, seed):
    """A camera walking in a 12 x 12 x 3 m box: geometry [L, SIZE] with the true depth of every cell."""
    r = np.random.default_rng(seed)
    yaw = np.cumsum(r.normal(0, 0.25, L))
    xy = np.clip(np.cumsum(0.3 * np.stack([np.cos(yaw), np.sin(yaw)], 1), 0), -4.5, 4.5)
    pos = np.concatenate([xy, np.full((L, 1), 0.9)], 1)
    f, z = np.stack([np.cos(yaw), np.sin(yaw), 0 * yaw], 1), np.array([0., 0, 1])
    right = np.cross(f, z)
    R = np.stack([right, np.broadcast_to(z, f.shape), -f], 2)            # columns: x right, y up, z backwards
    px = (7 * np.arange(9) + 3.5 - 32) / FOCAL
    ray = np.einsum("tij,cj->tci", R, np.stack([np.tile(px, 9), -np.repeat(px, 9), -np.ones(81)], 1))
    lo, hi = np.array([-6, -6, 0.]), np.array([6, 6, 3.])
    with np.errstate(divide="ignore"):
        d = np.where(ray > 0, (hi - pos[:, None]) / ray, (lo - pos[:, None]) / ray)
    return SP.camera(pos, R, np.where(ray == 0, np.inf, d).min(-1), FOCAL, 32., 7)


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    m = M.M0(TR.load_cfg()).to(DEV)
    g = torch.Generator(DEV).manual_seed(1)
    with torch.no_grad():
        for p in [*m.denoiser.parameters(), *m.belief.association.parameters()]:                 # (zero gates and terms opened)
            p.add_(torch.randn(p.shape, generator=g, device=DEV) * 0.03)
    return m.eval()


def stream(chunks=3):
    L, g = P + chunks * T, torch.Generator(DEV).manual_seed(2)
    pos = torch.as_tensor(np.stack([room(L, s) for s in range(B)]), device=DEV)
    one = torch.ones(B, L, dtype=torch.long, device=DEV)
    life = one * torch.tensor([[1], [7]], device=DEV)
    first = torch.zeros(B, L, dtype=torch.bool, device=DEV)
    first[:, P] = True
    valid = torch.arange(L, device=DEV).expand(B, L) >= P
    gauss = lambda *s: torch.randn(B, L, *s, generator=g, device=DEV)
    c = dict(episode=life, world=life, first=first, position=pos, valid=valid, prev_action=torch.randint(0, 6, (B, L), generator=g, device=DEV),
             fixation=torch.randint(1, 8, (B, L, 2), generator=g, device=DEV))
    x = gauss(M.N, 16), gauss(M.G, 64), gauss(8)
    return c, x, (gauss(4, 256), gauss(M.N, 1024)), tuple(torch.randn_like(z) for z in x)


def chunked(m, data, chunks):
    c, x, memory, noise = data
    store, outs, runs = m.denoiser.place.store(B, 200, DEV, blank=P), [], []
    for a in range(0, chunks * T, T):
        sl = slice(a, a + P + T)
        cc, new = {k: v[:, sl] for k, v in c.items()}, slice(a + P, a + P + T)
        run = m.denoiser.place.run(store, M.Percept(*(z[:, new] for z in x), c["fixation"][:, new]), cc, P)
        zc = tuple(7 / 8 * z[:, sl] + 1 / 8 * n[:, sl] for z, n in zip(x, noise))
        code = torch.full(cc["valid"].shape, M.shortcut_code(7, 3, 8), device=DEV)
        with torch.no_grad():
            o = m.denoiser(zc, (code, code), cc["prev_action"], tuple(q[:, sl] for q in memory), cc["fixation"], cc["episode"], cc["valid"], cc["position"], run)
        store.t += T
        outs.append(tuple(q[:, P:] for q in o)), runs.append(run)
    return store, outs, runs


def test_what_two_views_say_of_each_other():
    """SP.terms against plain trigonometry, and unmoved by a shift and a turn of the whole world."""
    g = torch.as_tensor(room(40, 4)).double()
    v, x = SP.view(g[30]), SP.point(g[:26]).flatten(0, 1)
    row = torch.arange(26).repeat_interleave(81)
    uv, w = SP.project(v, x[:, :3])
    keep = (w > 0.3) & (uv > 0).all(-1) & (uv < 9).all(-1)
    x, row, uv, w = x[keep], row[keep], uv[keep], w[keep]
    a = SP.terms(x, w, uv - uv.floor() - .5, SP.eye(g[30]).expand(len(x), 3), SP.eye(g)[row])
    here, there = x[:, :3] - SP.eye(g[30]), x[:, :3] - SP.eye(g)[row]
    flat = lambda q: torch.atan2(q[:, 1], q[:, 0])
    side = torch.sin(flat(there) - flat(here)) * here[:, :2].norm(dim=1) / here.norm(dim=1) * there[:, :2].norm(dim=1) / there.norm(dim=1)
    assert torch.allclose(a[:, 6], F.cosine_similarity(here, there), atol=1e-6) and torch.allclose(a[:, 7], side, atol=1e-5) and torch.allclose(a[:, 0].exp(), w)
    c, s, shift = math.cos(1.1), math.sin(1.1), torch.tensor([7., -3., 2.], dtype=torch.float64)
    R = torch.tensor([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=torch.float64)
    move = lambda q: q @ R.T + shift
    b = SP.terms(torch.cat([move(x[:, :3]), x[:, 3:]], 1), w, uv - uv.floor() - .5, move(SP.eye(g[30])).expand(len(x), 3), move(SP.eye(g)[row]))
    assert torch.allclose(a, b, atol=1e-6)
    down = torch.as_tensor(SP.grid(np.array([[3., 4.], [5., 2.]])))
    t = SP.terms(SP.point(down[0]), torch.ones(81), torch.zeros(81, 2), SP.eye(down[1]).expand(81, 3), SP.eye(down[0]).expand(81, 3))
    assert torch.allclose(t[:, 6], torch.ones(81), atol=1e-5) and t[:, 7].abs().max() < 1e-4      # seen from above, every view is the same


def test_projection_returns_each_cell_to_its_centre():
    g = torch.as_tensor(room(20, 3))
    uv, w = SP.project(SP.view(g)[:, None], SP.point(g)[..., :3])
    i = torch.arange(81)
    assert torch.allclose(uv, torch.stack([i % 9 + .5, i // 9 + .5], -1).expand_as(uv), atol=2e-4) and torch.allclose(w, SP.point(g)[..., 3], rtol=1e-4)


def test_streaming_equals_chunked(model):
    data = c, x, memory, noise = stream()
    _, outs, _ = chunked(model, data, 3)
    den = model.denoiser
    ps, cache = M.PlaceStream(den.place, B, torch.device(DEV)), den.new_cache()
    want = tuple(torch.cat(z, 1) for z in zip(*outs))
    for t in range(3 * T):
        f = slice(P + t, P + t + 1)
        pos, fix, pa = c["position"][:, f], c["fixation"][:, f], c["prev_action"][:, f]
        ps.read(pos, c["episode"][:, f])
        code = torch.full((B, 1), M.shortcut_code(7, 3, 8), device=DEV)
        ps.capture = []
        with torch.no_grad():
            o, kv = den.step(tuple(7 / 8 * z[:, f] + 1 / 8 * n[:, f] for z, n in zip(x, noise)), code, pa, tuple(q[:, f] for q in memory), fix, cache, pos, place=ps)
        ps.commit(M.Percept(*(z[:, f] for z in x), fix), pa, pos)
        cache = den.commit(cache, kv)
        for a, b in zip(o, want):
            assert torch.allclose(a, b[:, t:t + 1], atol=4e-3, rtol=4e-3), (t, float((a - b[:, t:t + 1]).abs().max()))


def test_the_predicted_frames_depth_is_never_read(model):
    c, x, memory, noise = stream()
    _, a, _ = chunked(model, (c, x, memory, noise), 1)
    k, hid = P + 15, copy.copy(c)
    hid["position"] = c["position"].clone()
    SP.point(hid["position"])[:, k] = 1e3                                # view() shares storage: the frame's points destroyed
    _, b, _ = chunked(model, (hid, x, memory, noise), 1)
    assert not torch.equal(hid["position"], c["position"])
    for u, v in zip(a[0], b[0]):
        d = (u - v).abs().flatten(2).amax((0, 2))
        assert float(d[:16].max()) == 0 and float(d[16:].max()) > 0      # itself unchanged; the frames that saw it change


def direct(mem, s, x, store, index, key, val):
    src, where, spans, pair = index
    S, m = len(store.slots), int(spans[:, 1].max())
    back = torch.arange(m, device=DEV)[None]
    ok = back < spans[:, 1:]
    at = ((spans[:, :1] + spans[:, 1:] - 1 - back).clamp(min=0) * ok).long()
    off = src.long()[at]
    age = (where.long().repeat_interleave(S)[:, None] - off // S).clamp(1, len(mem.clock_basis) - 1).float()
    q = mem.query(x[:, :, store.slots].flatten(0, 2))
    k = (key.flatten(0, 2)[off] + mem.clock(age.log()[..., None])).unflatten(-1, (mem.H, -1)) + torch.einsum("qmf,fhd->qmhd", pair[at], mem.pair)
    z = (k * q.view(len(q), 1, mem.H, -1)).sum(-1) / mem.hd ** 0.5 + store.quality.flatten()[off // S][..., None]
    z = z.masked_fill(~ok[..., None], -torch.inf)
    soft = torch.cat([mem.miss(q)[:, None, :mem.soft], z[..., :mem.soft]], 1).softmax(1)[:, 1:]
    left = F.pad(-F.softplus(z[..., mem.soft:]).cumsum(1), (0, 0, 1, -1)).exp()
    w = torch.cat([soft, torch.sigmoid(z[..., mem.soft:]) * left], -1)
    y, view = torch.einsum("qmh,qmc->qhc", w, val.flatten(0, 2)[off]), torch.einsum("qmh,qmf->qhf", w, pair[at]) / w.sum(1)[..., None].clamp(min=1e-4)
    y = y + torch.einsum("qhj,jk,qhp,pk->qhk", y, mem.mix[s], view, mem.turn[s])
    return torch.einsum("qhj,hkj->qk", y, mem.output[s]).view(*x.shape[:2], S, mem.c)


def test_read_and_gradients_equal_the_direct_computation(model):
    mem, data = model.denoiser.place, stream()
    c, x, *_ = data
    store, _, _ = chunked(model, data, 2)
    g, a = torch.Generator(DEV).manual_seed(5), 2 * T
    h = torch.randn(B, P + T, 95, 256, generator=g, device=DEV)
    weight = torch.randn(B, P + T, 81, 16, generator=g, device=DEV)
    res = []
    for kernel in (True, False):
        st, hh = store.clone(200), h.clone().requires_grad_()
        cc = {k: v[:, a:a + P + T] for k, v in c.items()}
        mem.zero_grad(set_to_none=True)
        run = mem.run(st, M.Percept(*(z[:, a + P:a + P + T] for z in x), c["fixation"][:, a + P:a + P + T]), cc, P)
        run.scale = torch.rand(B, P + T, generator=torch.Generator(DEV).manual_seed(6), device=DEV) * .9 + .1
        fresh = run.write(0, hh)
        if kernel:
            y = mem.read(0, hh, st, run.index, *fresh)
        else:
            put = lambda full, new: torch.cat([full[:, :st.t].float(), new.float(), full[:, st.t + T:].float()], 1)
            y = direct(mem, 0, hh, st, run.index, put(st.key, fresh[0]), put(st.value[0], fresh[1]))
        (y * weight).sum().backward()
        res.append((y.detach(), hh.grad, {n: p.grad for n, p in mem.named_parameters() if p.grad is not None}))
    (y0, g0, p0), (y1, g1, p1) = res
    near = lambda u, v: float((u - v).abs().max() / v.abs().max().clamp(min=1e-9))
    assert near(y0, y1) < 5e-3 and near(g0, g1) < 5e-3 and p0.keys() == p1.keys() and {"pair", "mix", "turn"} <= p0.keys()
    assert max(near(p0[n], p1[n]) for n in p0) < 5e-3, {n: near(p0[n], p1[n]) for n in p0}
