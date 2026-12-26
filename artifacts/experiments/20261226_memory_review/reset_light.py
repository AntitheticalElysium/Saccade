"""One-step, pure-noise test of the *predicted* lighting code at a real respawn. CPU only.
The memory is built from the first life. All current sensory codes are replaced by the same draws.
"""

import os, sys
from dataclasses import replace
from pathlib import Path
import numpy as np
import gc
from cpu_mamba import torch, DATA, D, R, E, NEW, NAME, M, note, load, episodes, judge
from light_reduce import reduce
from design import SOURCE
import torch.nn.functional as F

assert E == 2


def addresses(src, spans):
    # The Craftax index is a dictionary shared between query spans. Expand for the analytic reductions.
    base, n = spans.long().T
    start = n.cumsum(0) - n
    cluster = torch.arange(len(base)).repeat_interleave(n)
    idx = base[cluster] + torch.arange(len(cluster)) - start[cluster]
    return src[idx], torch.stack([start, n], 1), cluster


def shared(y, count, recent, none, lie, key, kin, val, src, where, spans, pair, quality, nt, length, *fresh):
    assert not fresh and pair.ndim == 3
    use, at, _ = addresses(src, spans)
    return reduce(y, count, recent, none, lie, key, kin, val, use, where, at, pair, quality, nt, length)


def earlier(q, nodes, empty, key, val, src, where, spans, sim, quality, basis, centre, ages, soft, length, *fresh):
    assert not fresh
    Q, H, width = q.shape
    S = Q // len(where)
    if spans[:, 1].sum() == 0:
        return torch.zeros_like(q)
    off, at, i = addresses(src, spans)
    off = off.long()
    out = torch.zeros(Q, H, width)
    w = torch.empty(len(i), H)
    for a in range(0, len(i), 16384):
        t = slice(a, a + 16384)
        j, c = i[t], off[t]
        lag = (where[j // S].long() - c // S).clamp(1, len(basis) - 1)
        phi = basis[lag].clone()
        phi[:, ages:] *= (sim[c % S, j % S] - centre)[:, None]
        v = (q[j].float() * key[c].float().view(-1, H, width)).sum(-1)
        v += (phi[:, None] * nodes[j]).sum(-1)
        w[t] = v / width**0.5 + quality[c // S, None]
    wm = w[:, :soft]
    mx = empty[:, :soft].clone().float().scatter_reduce_(0, i[:, None].expand_as(wm), wm, "amax")
    ww = (wm - mx[i]).exp()
    weights = torch.empty_like(w)
    weights[:, :soft] = ww / (torch.exp(empty[:, :soft] - mx).index_add_(0, i, ww))[i]
    step = w[:, soft:]
    partial = F.pad(F.softplus(step.double()).cumsum(0), (0, 0, 1, 0))
    weights[:, soft:] = step.sigmoid() * torch.exp(-(partial[at.sum(-1)[i]] - partial[1:]).float())
    for a in range(0, len(i), 24576):
        s = slice(a, a + 24576)
        out.index_add_(0, i[s], weights[s, :, None] * val[off[s], None].float())
    return out


if NEW:
    M.AS.Recall.apply = staticmethod(shared)
else:
    M.FU.Sightings.apply = staticmethod(earlier)

native = M.place_context


def ctx(den, x, act, mem, *a, **kwargs):
    return native(den, x, act, tuple(v.float() for v in mem), *a, **kwargs)


M.place_context = ctx


def check(m):
    A = m.denoiser.place
    if NEW:
        import test_asking as test

        test.DEV = "cpu"
        sizes, h, st, idx, p = test.made(True)
        args = (
            *h.values(),
            st["key"].flatten(0, 2),
            st["kin"].flatten(0, 1),
            st["val"].flatten(0, 2),
            *idx.values(),
            st["quality"].flatten(),
        )
        out = shared(*args, 4, p["T"])
        ref = test.plain(*args, sizes, p["NS"])
        for v, y in zip(out, ref):
            torch.testing.assert_close(v, y, atol=1e-5, rtol=1e-5)
    else:
        S, H, W, N = 7, 4, A.hd, 21
        G = 75
        src = torch.randint(G * S, (2000,)).sort().values
        spans = torch.stack([torch.arange(N) * 47, torch.randint(1, 199, (N,))], 1)
        where = torch.tensor([G - 2, G - 1, G])
        q = torch.randn(N, H, W)
        key = torch.randn(G * S, H * W)
        val = torch.randn(G * S, W)
        empty = torch.randn(N, H)
        sim = torch.rand(S, S)
        quality = torch.randn(G)
        ages = A.ages
        z = torch.einsum("nhd,khd->nhk", q, A.clock_nodes())
        got = earlier(
            q, z, empty, key, val, src, where, spans, sim, quality, A.clock_basis, A.centre, ages, A.soft, 3
        )
        for h, (j, n) in enumerate(spans.tolist()):
            ix = src[j : j + n].flip(0)
            rows = ix // S
            phi = A.clock_basis[(where[h // S] - rows).clamp(min=1)].clone()
            phi[:, ages:] *= (sim[ix % S, h % S] - A.centre)[:, None]
            k = key[ix].view(-1, H, W) + torch.einsum("sk,khd->shd", phi, A.clock_nodes())
            t = (k * q[h]).sum(-1) / W**0.5 + quality[rows, None]
            soft = torch.cat([empty[h, None, :2], t[:, :2]], 0).softmax(0)[1:]
            y = t[:, 2:].sigmoid()
            stick = y * torch.cat([torch.ones_like(y[:1]), (1.0 - y).cumprod(0)[:-1]], 0)
            pred = torch.cat([soft, stick], 1).T @ val[ix]
            torch.testing.assert_close(pred, got[h], atol=1e-5, rtol=1e-5)
    note("numerics OK")


def calibration(m):
    feats = []
    response = []
    for k in (86, 87, 88):
        with np.load(SOURCE / f"batch-{k:06d}.npz") as meta:
            f = DATA.shard("artifacts/craftax_persistent_v1", k)
            lens = meta["ep_T"]
            assert np.array_equal(meta["ep_slot"], np.arange(len(f)))
            assert {x["split"] for x in f} == {"monitor"}
            light = meta["s_light"]
            start = 0
            blocks = []
            for e, n in zip(f, lens):
                z = e["observations"][::67]
                blocks.append(z)
                response.append(light[start : start + n + 1 : 67])
                start += n + 1
            assert start == len(light)
            for z in torch.cat(blocks, 0).split(128):
                feats.append(m.perception.periphery(z)[1].double())
        DATA.shard.cache_clear()
        del z, blocks, e, f
    x = torch.cat(feats)
    a = F.pad(x, (0, 1), value=1.0)
    b = torch.tensor(np.concatenate(response), dtype=torch.float64)
    beta = torch.linalg.solve(a.T @ a + torch.eye(a.shape[1]) * 1.0e-3, a.T @ b)
    note("monitor", len(x), float(1.0 - (a @ beta - b).var() / b.var()))
    return beta


def compute(model, cfg, i, expected):
    eps = episodes(int(i))
    assert eps[0].T + 1 == expected and eps[1].life == 1
    rec = [eps[0], replace(eps[1], T=1)]
    w, st = judge.life(model, cfg, rec, [0, eps[0].shard, eps[0].slot])
    DATA.shard.cache_clear()
    t = expected
    P = 8
    c = w["c"]
    assert w["before"][0, t].abs().max() == 0 and w["record"][0, t].abs().max() == 0
    assert c["first"][0, t] and c["prev_action"][0, t] == -1 and (c["position"][0, t] == 0).all()
    if NEW:
        st.rekey(model.denoiser.place.fields, st.t)
    den = model.denoiser
    k = den.k_max
    assert k == 8
    B = 8
    gen = torch.Generator().manual_seed(77813)
    z = tuple(torch.randn(B, 1, *p.shape[2:], generator=gen) for p in w["P"].parts())

    def dup(x):
        return x[:, t : t + 1].expand(B, 1, *x.shape[2:]).contiguous()

    mem = (model.belief.memory(dup(w["before"])), dup(w["record"].float()))
    pos = dup(c["position"])
    act = dup(c["prev_action"])
    fix = torch.full((B, 1, 2), 4, dtype=torch.long)
    ep = dup(c["episode"])
    valid = dup(c["valid"])
    code = M.shortcut_code(torch.zeros((B, 1), dtype=torch.long), 3, k)

    def query(on):
        r = torch.full((B, 1), P + t, dtype=torch.long)
        life = dup(c["world"]) if on else torch.full_like(r, -1)
        run = M.PlaceRun(den.place, st, torch.zeros_like(r), r, pos, life, ep, P + t)
        if on:
            index = run.index
            supplied, _, _ = addresses(index[0], index[2])
            assert len(supplied) > 0 and int(supplied.max()) // len(st.slots) < P + t
        return den(z, code, act, mem, fix, ep, valid, pos, run)[2][:, 0].float().numpy()

    retained = query(True)
    empty = query(False)
    p = w["P"]

    def reprime(change):
        if NEW:
            f = den.place.fields
            s = list(f.moments).index("light")
            width = f.moments["light"]
            a = sum(list(f.moments.values())[:s])
            new = p.v[:, :t].expand(-1, t, -1).clone()
            if change:
                new = p.v[:, :1].expand_as(new)
            st.codes[:, P : P + t, a : a + width] = new.to(st.codes.dtype)
            st.rekey(f, st.t)
        else:
            obs = M.Percept(*(p0[:, :t] for p0 in (*p.parts(), p.fix)))
            if change:
                obs = obs.replace(obs.p, obs.g, obs.v[:, :1].expand_as(obs.v))
            pos = c["position"][:, :t]
            m = pos - torch.roll(pos, 1, 1)
            m[:, 0] = 0
            st.key[:, P : P + t] = den.place.sight(obs, m, c["prev_action"][:, :t], st.slots).to(st.key.dtype)

    reprime(False)
    same = query(True)
    err = abs(same - retained).max()
    assert err < 3.0e-4, err
    reprime(True)
    varied = query(True)
    return dict(
        i=i,
        t=t,
        truth=p.v[0, t].float().numpy(),
        prior=p.v[0, t - 1].float().numpy(),
        on=retained,
        off=empty,
        early=varied,
        control=err,
    )


@torch.no_grad()
def main():
    model, cfg = load()
    torch.manual_seed(1929)
    check(model)
    beta = calibration(model)
    meta = np.load(D / "craftax_metadata.npz")
    i, j = np.where((meta["step"] == 0) & (meta["life"] == 1) & (meta["clock"] <= 256))
    assert len(i) == 35
    items = []
    for a, b in zip(i, j):
        p = R / f"reset_{NAME}_{a}.npz"
        if not p.exists():
            row = compute(model, cfg, a, int(meta["clock"][a, b]))
            np.savez_compressed(p, **row)
            note("reset", a, row["t"], row["control"])
            gc.collect()
        items.append(dict(np.load(p)))
        if "smoke" in sys.argv:
            break
    if "smoke" not in sys.argv:
        x = {k: np.array([f[k] for f in items]) for k in items[0]}
        assert np.max(abs(x["off"] - x["off"][0])) < 1.0e-4
        np.savez_compressed(D / f"illumination_{NAME}.npz", **x, beta=beta.numpy(), target=meta["light"][i, j])
    assert not torch.cuda.is_initialized()


if __name__ == "__main__":
    main()
