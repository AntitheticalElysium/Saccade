"""Small-domain logic tests using the Triton interpreter. Hardware checks remain separate."""

import os, sys, json

assert os.environ.get("TRITON_INTERPRET") == "1"
from base import M, torch, TR, DIR
import torch.nn.functional as F
import projection, rotating, packing, visual_focus, test_asking


def packed():
    torch.manual_seed(1)

    def r(*s):
        return torch.randn(*s)

    bf = lambda *s: r(*s).bfloat16()
    fp = lambda *s: bf(*s).float()
    i = torch.randint(21, (3, 17))
    j = torch.randint(53, (3, 17))
    x = (fp(53, 64), fp(21, 128), bf(21, 96), bf(53, 16), bf(53, 64), i, j, bf(3, 17, 54), bf(3, 17, 36))
    a = packing.native(*x)
    b = tuple(torch.full_like(t, float("nan")) for t in a)
    packing._write[(7,)](*x, *b, 54, 17, 8)
    for ra, rb in zip(a, b):
        torch.testing.assert_close(ra, rb, atol=0, rtol=0)
    print("pack OK")
    return int(sum(q.numel() for q in a))


def rotate():
    b, t, h, n, d, w = 2, 5, 2, 7, 64, 4
    k = torch.randn(b, t, h, n, d).requires_grad_()
    own = torch.randn((b, t, n, d // 2))
    past = torch.randn((b, t, w, n, d // 2))
    old = F.pad(k.transpose(1, 2), (0, 0, 0, 0, w, 0)).unfold(2, w, 1)[:, :, :t].movedim(-1, 3)
    exact = torch.cat([M.rope(old, past[:, None]).flatten(3, 4), M.rope(k, own.unsqueeze(-3)).transpose(1, 2)], 3).flatten(0, 1)
    got = rotating.CameraKeys.apply(k, own, past)
    gy = torch.randn_like(got)
    a = torch.autograd.grad(got, k, gy)[0]
    e = torch.autograd.grad(exact, k, gy)[0]
    torch.testing.assert_close(exact, got, rtol=0, atol=0)
    torch.testing.assert_close(a, e)
    print("rotary", float((a - e).abs().max()))
    return dict(elements=k.numel(), err=float((a - e).abs().max()))


def candidates():
    import types
    import inspect

    s = inspect.getsource(projection.fast)
    assert "not row.is_cuda" in s
    d = vars(projection).copy()
    exec(s.replace("not row.is_cuda or ", ""), d)
    ref = M.PlaceStore.candidates
    fn = d["fast"](ref)
    n = 81
    t = 22
    b = 2
    torch.manual_seed(0)
    rows = torch.tensor([0, 4, 6, 7, 2, 9, 13, 15, 17, 20, 21])
    lane = torch.tensor([0, 1, 0, 0, 1, 1, 0, 1, 1, 0, 1])
    world = torch.ones((b, t), dtype=torch.long)
    world[0, :2] = -1
    world[1, :4] = 4
    life = world.clone()
    life[1, 14:] = 43
    points = torch.randn(b, t, n, 4)
    points[..., 3].abs_().add_(0.02)
    points[..., 2].add_(2)
    points[..., :2].mul_(9).add_(8.0)
    st = types.SimpleNamespace(
        world=world,
        life=life,
        point=points,
        eye=torch.randn(b, t, 3),
        scale=torch.tensor(TR.load_cfg()["memory"]["reader"]["pair_scale"]),
        slot=torch.arange(n, dtype=torch.int32),
        slots=torch.arange(n),
        window=4,
    )
    pos = torch.randn(len(rows), 342)
    pos[:6, :12] = torch.eye(3, 4).flatten()
    pos[6:, :12] += (torch.eye(3, 4) * 3).flatten()
    args = (st, lane, rows, pos, world[lane, rows], life[lane, rows], t)
    x = ref(*args)
    y = fn(*args)
    for a, b in zip(x[:3], y[:3]):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    torch.testing.assert_close(x[-1], y[-1], rtol=3.0e-5, atol=3.0e-6)
    print("geometry", len(x[0]), float((x[-1] - y[-1]).abs().max()))
    return dict(candidates=len(x[0]), err=float((x[-1] - y[-1]).abs().max()))


def hard(table):
    test_asking.DEV = "cpu"
    sizes, ask, st, idx, p = test_asking.made(table, seed=63, B=1, NS=6, T=8, new=5, rows=24)
    args = (
        *ask.values(),
        st["key"].flatten(0, 2),
        st["kin"].flatten(0, 1),
        st["val"].flatten(0, 2),
        *idx.values(),
        st["quality"].flatten(),
        4,
        p["T"],
    )
    y, c, r, null, lie, kt, km, val, src, where, spans, pair, quality, _, _ = args
    w = visual_focus.winners(*args)
    got, s = visual_focus.exact(args, w, False)
    p = 6
    met = 0
    for u, (a, v) in enumerate(spans.tolist()):
        if v == 0:
            assert (got[u] == 0).all()
            continue
        indexes = slice(a, a + v)
        k = src[indexes].long()
        rows = k // p
        dots = torch.cat((kt[k], km[rows]), -1) * y[u]
        sums = torch.stack([x.sum(-1) for x in dots.split(sizes, -1)], 1)
        time = (where[u // p] - rows).float().log()
        way = pair[k % p, u % p] if table else pair[indexes]
        z = sums @ c[u].T + way @ lie[u, :, : way.size(-1)].T - (time - time.min())[:, None] * r[u] + quality[rows, None]
        scores = torch.cat([null[u, None], z])
        win = scores.argmax(0)
        expected = torch.cat([torch.zeros(1, 16), val[k]])[win]
        assert torch.equal(got[u], expected)
        torch.testing.assert_close(scores.logsumexp(0), w[2][u])
        met += 4
    print("literal choices", table, met)
    return met


if __name__ == "__main__":
    out = {}
    for label, fn in [
        ("rotate", rotate),
        ("pack", packed),
        ("camera", candidates),
        ("table", lambda: hard(True)),
        ("3d", lambda: hard(False)),
    ]:
        if len(sys.argv) == 1 or label in sys.argv[1:]:
            out[label] = fn()
    assert not torch.cuda.is_initialized()
    (DIR / "emulated.json").write_text(json.dumps(out, indent=1) + "\n")
