"""The one operation, held against its plainest form: made-up stores, no trained network. Run with either world's package first in PYTHONPATH (it needs none of it):

    ./run.sh craftax -m pytest -q -c /dev/null --rootdir . -p no:cacheprovider test_asking.py
"""
import pytest
import torch
import torch.nn.functional as F

import asking as A

DEV = "cuda"
SET = dict(views=2, view_thing=16, view_moment=8, slots=8, rate=.01, floor=.05, late={"came": 100, "surprised": 100, "broken": 100})
THINGS, MOMENTS = {"look": 16, "sharp": 64}, {"light": 8, "moved": 2, "command": 18, "told": 288, "belief": 256, "came": 2, "broken": 8}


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
            out, seen = A.Recall.apply(*q.values(), *(st[k].flatten(0, d) for k, d in (("key", 2), ("kin", 1), ("val", 2))), ix["src"], ix["where"], ix["spans"], ix["pair"],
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


def test_fields():
    torch.manual_seed(0)
    f = A.Fields(THINGS, MOMENTS, SET).to(DEV)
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
    f = A.Fields(THINGS, MOMENTS, SET).to(DEV)
    f.observe("light", torch.randn(100, 8, device=DEV))
    assert f.var_light.isnan().all()                                     # nobody is watching
    f.watching = True
    x = torch.randn(4000, 8, device=DEV) * 3 + 5
    f.observe("light", x)
    torch.testing.assert_close(f.mean_light, x.mean(0)), torch.testing.assert_close(f.var_light, x.var(0, unbiased=False), rtol=1e-3, atol=1e-3)
    for _ in range(800):
        f.observe("light", torch.randn(256, 8, device=DEV) * 2 - 1)
    torch.testing.assert_close(f.mean_light, -torch.ones(8, device=DEV), atol=.1, rtol=0), torch.testing.assert_close(f.var_light, 4 * torch.ones(8, device=DEV), rtol=.1, atol=0)


@pytest.mark.parametrize("one", [True, False])
def test_question(one):
    torch.manual_seed(0)
    f = A.Fields(THINGS, MOMENTS, SET).to(DEV)
    q = A.Question(32, f.sizes(), 4, dict(sharp=(1, 64), fresh=(.3, 30), lean=1.), tokens=3, one=one).to(DEV)
    h, given = torch.randn(5, 3, 32, device=DEV), torch.zeros(5, 3, 192, device=DEV)
    given[..., :16] = A.unit(torch.randn(5, 3, 16, device=DEV))
    y, count, fresh, none = q(h, f.there(), given)
    assert y.shape == ((5, 3, 192) if one else (5, 3, 4, 192)) and count.shape == (5, 3, 4, 20) and fresh.shape == none.shape == (5, 3, 4)
    torch.testing.assert_close(y[..., :16], (given if one else given[..., None, :].expand_as(y))[..., :16], atol=.02, rtol=0)      # it begins as what is given
    assert y[..., 16:].abs().max() == 0                                  # and nothing else
    torch.testing.assert_close(count.sum(-1), q.sharp0.exp().expand(5, 3, 4)), torch.testing.assert_close(count[..., 14:], torch.zeros(5, 3, 4, 6, device=DEV))
    assert len(q.fresh0.exp().flatten().round(decimals=3).unique()) == 12 and abs(float(q.fresh0.exp().max()) - 30) < 1e-3
    (y.sum() + (count * torch.randn_like(count)).sum() + fresh.sum() + none.sum()).backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in q.parameters()) and q.wish.weight.grad.abs().max() > 0       # an empty part can learn to be filled
