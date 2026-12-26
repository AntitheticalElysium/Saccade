"""Cheap algebra and seam checks with pilot checkpoint weights. CUDA-only paths have separate tests."""

from base import BASE, DIR, M, MO, torch, MAZE, WORLD
from variants import install, look_from_index
import tile
import torch.nn.functional as F
import sys, json, copy


def rel(a, b):
    assert a.shape == b.shape
    e = a.double() - b.double()
    return dict(
        rel=float(e.norm() / a.double().norm().clamp(min=1.0e-25)), max=float(e.abs().max()), changed=int(torch.count_nonzero(e))
    )


def mode():
    return torch.autocast("cuda", torch.bfloat16, enabled=dev.type == "cuda")


def load():
    ck = torch.load(BASE / "ckpt_02.pt", map_location="cpu", mmap=True, weights_only=False)
    cfg = ck["cfg"]
    w = M.M0(cfg)
    w.load_state_dict(ck["model"])
    w.to(dev)
    f = w.denoiser.place.fields
    mo = MO.Motor(cfg, sum(f.moments.values()))
    mo.load_state_dict(ck["motor"]["motor"])
    mo.to(dev)
    if dev.type == "cpu":
        for r in mo.asks.values():
            r.back.register_forward_pre_hook(lambda m, x: (x[0].float(),))
    return w, mo, f, cfg, ck


def take_ck(ck, w, lanes, cap=None):
    state = {k: (t[lanes] if k != "value" else t[:, lanes]) for k, t in ck["place"].items()}
    source = w.denoiser.place.store(len(lanes), cap or state["world"].shape[1] + 128, dev)
    source.load(state)
    return source


def check_mamba(m, ck):
    mem = m.belief.recollection
    st = take_ck(ck, m, [1, 3])
    b = mem.past(st)
    n = 64
    x = torch.randn(2, n, 256, device=dev, requires_grad=True)
    gone = torch.arange(n, device=dev)[None] >= torch.tensor([150, 20], device=dev)[:, None]
    y = torch.randn_like(x)
    params = (x, b.key, b.what, *mem.parameters())
    result = {}
    for t in ["base", "bmm", "bmm+merge"]:
        with install(t), torch.autocast("cuda", enabled=False):
            z = mem.ask(x, b.key, b.what, b.born, b.now, gone)
            grads = torch.autograd.grad(z, params, y, retain_graph=True)
            g = torch.cat([q.flatten() for q in grads])
            if t == "base":
                baseline = z.detach(), g.detach()
            result[t] = dict(forward=rel(baseline[0], z.detach()), backward=rel(baseline[1], g))
            assert result[t]["backward"]["rel"] < 1e-4
    return result


def position(st, ts):
    if not MAZE:
        return st.pos[:, ts].contiguous()
    eye = st.eye[:, ts]
    ahead = st.ahead[:, ts]
    right = torch.stack([ahead[..., 1], -ahead[..., 0], torch.zeros_like(ahead[..., 0])], -1)
    down = torch.linalg.cross(ahead, right, dim=-1)
    rot = torch.stack([right * 4.5 + ahead * 4.5, down * 4.5 + ahead * 4.5, ahead], -2)
    mat = torch.cat([rot, -(rot * eye[..., None, :]).sum(-1, keepdim=True)], -1)
    return torch.cat([mat.flatten(-2), st.point[:, ts].flatten(-2), eye, eye * 0], -1).contiguous()


def reuse(m, ck):
    st = take_ck(ck, m, [1, 0, 11, 3])
    B, L = 4, 16
    ts = slice(st.t - L, st.t)
    pp = position(st, ts)
    lane = torch.arange(B, device=dev)[:, None].expand(-1, L)
    row = torch.arange(st.t - L, st.t, device=dev)[None].expand(B, -1)
    args = [lane, row, pp, st.world[:, ts], st.life[:, ts]]
    with install("reuse"):
        M.PlaceRun(m.denoiser.place, st, *args, st.t, key=(None, None))
        nrows = 0
        cases = []
        for n in [1, 2]:
            sub = st.lanes(slice(n))
            base = M.PlaceRun(m.denoiser.place, sub, *(v[:n] for v in args), st.t)
            candidate = look_from_index(m.denoiser.place, sub, *(v[:n] for v in args), st.t)

            def grouped(ix):
                src, where, spans, pair = ix
                r = torch.arange(len(spans), device=dev).repeat_interleave(spans[:, 1])
                rng = torch.arange(len(r), device=dev) - (spans[:, 1].long().cumsum(0) - spans[:, 1])[r] + spans[r, 0]
                return where, spans[:, 1], src[rng], pair if pair.ndim == 3 else pair[rng]

            a, b = grouped(base.index), grouped(candidate.index)
            for x, y in zip(a, b):
                assert torch.equal(x, y)
            nrows += len(a[2])
            cases.append(dict(queries=len(a[1]), candidates=len(a[2])))
    return dict(entries=nrows, cases=cases)


def seam(w, mo, f, cfg, ck, n=41, tile_size=13, entries=128):
    lane = 1
    mo.entries = entries
    st = take_ck(ck, w, [lane])
    r = torch.arange(st.t - n, st.t, device=dev)[None]
    ts = slice(st.t - n, st.t)
    codes, there = st.split(f, ts)
    for k in f.NEXT:
        there[k] = torch.zeros_like(there[k])
    d = cfg["denoiser"]
    H = d["heads"]
    size = M.NT + d["memory_tokens"]
    w_ = d["temporal_window"]

    def rand(*s):
        return torch.randn(1, n, *s, device=dev)

    window = torch.ones(1, n, w_ + 1, device=dev, dtype=torch.bool)
    edge = torch.arange(n, device=dev) % 17
    window[:] = edge[None, :, None] >= torch.arange(w_, -1, -1, device=dev)
    window[0, :w_] = True

    def layer(b):
        a = w_ + 1 if b.temporal else 1
        return (rand(H, a * size, 64), rand(H, a * size, 64), window.repeat_interleave(size, -1) if b.temporal else None)

    seen = MO.Seen(
        layers=[layer(b) for b in mo.layers],
        cond=rand(256),
        turn=rand(1, 32),
        turns=rand(w_, 1, 32),
        window=window,
        before=rand(256),
        after=rand(256),
        codes=codes,
        there=there,
        row=r,
        start=r * 0,
        pos=position(st, ts),
        tokens=size,
    )
    labels = torch.randint(cfg["data"]["actions"], r.shape, device=dev)
    skip = cfg["data"]["actions"]
    labels[:, ::5] = skip
    seen.teach = labels
    valid = labels != skip
    total = int(valid.sum())
    params = [*mo.parameters(), *f.view.parameters()]
    history = [tuple(v[lane : lane + 1].to(dev) for v in kv) for kv in ck["motor"]["past"]]
    history = [tuple(torch.randn_like(v) for v in kv) for kv in history]
    rows = []
    with mode():
        dice = torch.Generator(dev).manual_seed(295)
        y, _, last = mo(f, st, seen, history, draw=dice)
        loss = F.cross_entropy(y.view(n, -1), labels.flatten(), ignore_index=skip)
        gs = torch.autograd.grad(loss, params, allow_unused=True)
        ref = [torch.zeros_like(p) if g is None else g for g, p in zip(gs, params)]
        refdice = dice.get_state()

    def collect(m, x, t):
        rows.append(t[0].detach())

    hook = mo.register_forward_hook(collect)
    got = [torch.zeros_like(p) for p in params]
    with mode(), install("tile"):
        dice = torch.Generator(dev).manual_seed(295)
        v, _, count, _, kk = tile.onward(f, mo, st, seen, history, dice, tile_size, skip, total, params, got)
        assert count == total and torch.equal(dice.get_state(), refdice)
    hook.remove()
    q = torch.cat([t[:, -min(tile_size, n - j * tile_size) :] for j, t in enumerate(rows)], 1)
    full = lambda x: torch.cat([p.flatten().detach().float() for p in x])
    kv = lambda l: full([t for pair in l for t in pair])
    params0 = len(list(mo.parameters()))
    stats = dict(
        frames=n,
        tile=tile_size,
        drawn=entries,
        logits=rel(y.detach(), q),
        nll=float(loss.detach()),
        error=float(v / total - loss.detach()),
        gradients=rel(full(ref), full(got)),
        shared=rel(full(ref[params0:]), full(got[params0:])),
        cache=rel(kv(last), kv(kk)),
    )
    print("seam", stats)
    return stats


def stats(w):
    x = copy.deepcopy(w.denoiser.place.fields)
    y = copy.deepcopy(x)
    x.watching = y.watching = True
    for i in range(4):
        for k, n in x.moments.items():
            if i == 0:
                for z in (x, y):
                    getattr(z, "var_" + k).fill_(float("nan"))
            data = torch.randn(4, 14, n, device=dev)
            there = torch.rand(4, 14, device=dev) > [1, 0.5, 0.2, 0][i]
            x.observe(k, data, there)
            with install("stat"):
                y.observe(k, data, there)
    return {k: rel(v, y.state_dict()[k]) for k, v in x.state_dict().items() if k.startswith(("mean_", "var_"))}


if __name__ == "__main__":
    dev = torch.device("cuda" if sys.argv[1] == "gpu" else "cpu")
    torch.set_num_threads(1)
    torch.manual_seed(20261226)
    w, mo, f, cfg, c = load()
    out = dict(stat=stats(w), bmm=check_mamba(w, c), reuse=reuse(w, c))
    print("bmm", out["bmm"], "reuse", out["reuse"])
    out["seams"] = [seam(w, mo, f, cfg, c, 41, 13, 128), seam(w, mo, f, cfg, c, 64, 32, 384)]
    (DIR / f"local_{WORLD}_{dev}.json").write_text(json.dumps(out, indent=1, allow_nan=False) + "\n")
