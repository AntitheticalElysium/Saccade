"""Full GPU comparison at checkpoint 2 only. Fixed field projections, decoders, noise tapes and source writes."""

from base import DIR, BASE, AS, TR, D, WORLD, MAZE, torch
import exam as E, judge as J
import numpy as np
import sys, time
from unittest.mock import patch
import triton
import triton.language as tl

P = 8


@triton.jit
def _winner(
    Y,
    C,
    Fresh,
    None_,
    Lie,
    KT,
    KM,
    Src,
    Where,
    Spans,
    Pair,
    Quality,
    Win,
    Best,
    Z,
    NS: tl.constexpr,
    PAIR: tl.constexpr,
    WIDE: tl.constexpr,
    TABLE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # Return the actual winning sighting and mass, independently of whether null beats it.
    i = tl.program_id(0)
    h = tl.arange(0, 4)
    r = tl.arange(0, BLOCK)
    j = tl.arange(0, WIDE)
    now = tl.load(Where + i // NS)
    base = tl.load(Spans + 2 * i)
    count = tl.load(Spans + 2 * i + 1)
    yt = tl.load(Y + i * 192 + tl.arange(0, 64)).to(tl.float32)
    ym = tl.load(Y + i * 192 + 64 + tl.arange(0, 128)).to(tl.float32)
    ct = tl.load(C + (i * 4 + h[:, None]) * 20 + tl.arange(0, 4)[None, :])
    cm = tl.load(C + (i * 4 + h[:, None]) * 20 + 4 + tl.arange(0, 16)[None, :])
    lie = tl.load(Lie + (i * 4 + h[:, None]) * WIDE + j[None, :])
    newest = tl.log(tl.maximum(now - tl.load(Src + base + tl.maximum(1, count) - 1, count > 0, 0) // NS, 1).to(tl.float32))
    fresh = tl.load(Fresh + i * 4 + h)
    empty = tl.load(None_ + i * 4 + h)
    best = tl.full((4,), -float("inf"), tl.float32)
    index = tl.full((4,), -1, tl.int32)
    peak = empty
    denom = tl.full((4,), 1.0, tl.float32)
    for start in range(0, count, BLOCK):
        ok = start + r < count
        at = base + count - 1 - start - r
        off = tl.load(Src + at, ok, 0)
        frame = off // NS
        age = tl.log(tl.maximum(now - frame, 1).to(tl.float32))
        kt = tl.load(KT + off[:, None] * 64 + tl.arange(0, 64)[None, :], ok[:, None], 0.0).to(tl.float32)
        km = tl.load(KM + frame[:, None] * 128 + tl.arange(0, 128)[None, :], ok[:, None], 0.0).to(tl.float32)
        lt = tl.sum(tl.reshape(kt * yt[None, :], (BLOCK, 4, 16)), 2)
        lm = tl.sum(tl.reshape(km * ym[None, :], (BLOCK, 16, 8)), 2)
        if TABLE:
            lay = ((off % NS) * NS + i % NS) * PAIR
        else:
            lay = at * PAIR
        b = tl.load(Pair + lay[:, None] + j[None, :], ok[:, None] & (j[None, :] < PAIR), 0.0)
        score = (
            tl.sum(lt[:, None, :] * ct[None, :, :], 2)
            + tl.sum(lm[:, None, :] * cm[None, :, :], 2)
            + tl.sum(b[:, None, :] * lie[None, :, :], 2)
        )
        score = score - (age - newest)[:, None] * fresh[None, :] + tl.load(Quality + frame, ok, 0.0)[:, None]
        score = tl.where(ok[:, None], score, -float("inf"))
        top, k = tl.max(score, 0, return_indices=True)
        index = tl.where(top > best, base + count - 1 - start - k, index)
        best = tl.maximum(best, top)
        updated = tl.maximum(peak, top)
        denom = denom * tl.exp(peak - updated) + tl.sum(tl.exp(score - updated[None, :]), 0)
        peak = updated
    tl.store(Win + i * 4 + h, index)
    tl.store(Best + i * 4 + h, best)
    tl.store(Z + i * 4 + h, peak + tl.log(denom))


def winners(y, c, fresh, null, lie, kt, km, val, src, where, spans, pair, quality, nt, L, *_):
    Q, H, P0 = c.shape
    S = Q // len(where)
    assert (H, P0, nt, kt.shape[-1], km.shape[-1]) == (4, 20, 4, 64, 128)
    iw = torch.empty_like(null, dtype=torch.int32, memory_format=torch.contiguous_format)
    best = torch.empty_like(iw, dtype=torch.float32)
    lg = torch.empty_like(best)
    if not src.numel():
        return iw.fill_(-1), best.fill_(-torch.inf), null
    _winner[(Q,)](
        *(v.contiguous() for v in (y, c, fresh, null, lie, kt, km, src, where, spans, pair, quality)),
        iw,
        best,
        lg,
        S,
        pair.shape[-1],
        lie.shape[-1],
        pair.ndim == 3,
        16,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return iw, best, lg


def exact(t, win, keep):
    y, c, fresh, null, lie, kt, km, val, src, where, spans, pair, quality, nt, L, *_ = t
    Q, H, _ = c.shape
    S = Q // len(where)
    n = pair.size(-1)
    at, best, z = win
    if not src.numel():
        return y.new_zeros(Q, H, val.size(-1)), torch.zeros_like(lie)
    idx = at.clamp_min(0)
    off = src[idx].long()
    u = torch.arange(Q, device=y.device)[:, None]
    lag = (where[u // S] - off // S).float().clamp_min(1).log()
    way = pair[off % S, u % S] if pair.ndim == 3 else pair[idx]
    weight = (1 - (null - z).exp()).clamp(0, 1) if keep else (best > null).float()
    weight = ((at >= 0) * weight)[..., None]
    said = torch.nn.functional.pad(
        torch.cat([way, torch.ones_like(lag[..., None]), lag[..., None]], -1), (0, lie.size(-1) - n - 2)
    )
    return val[off].float() * weight, said * weight


def distinct(id0, mask):
    ix = id0.masked_fill(~mask, -1).sort(-1).values
    return (((ix[:, 1:] != ix[:, :-1]) & (ix[:, 1:] >= 0)).sum(1) + (ix[:, 0] >= 0)).float()


def count(got, kind, store):
    # Per-focus comparison like anatomy.blend at noise levels 0 and 4.
    S = len(store.slots)
    L = got[0][-1]
    K = kind[store.slots]
    useful = ((K >= 1) & (K <= 4)).nonzero().flatten()
    ix = ((torch.tensor([0, 4], device=useful.device) * L + L - 1)[:, None] * S + useful[None]).flatten()
    w = torch.cat([h[0] for h in got], 1)[ix]
    winner = torch.cat([h[1] for h in got], 1)[ix]
    prob = torch.cat([h[2] for h in got], 1)[ix]
    nk = got[0][-2][ix]
    use = nk > 1
    u = store.slots[(ix % S).long()]
    packed = [
        kind[u].float(),
        (ix // S // L).float(),
        nk.float(),
        distinct(w, w >= 0),
        distinct(w, winner),
        distinct(w, winner & (prob >= 0.1)),
        1.0 - winner.float().mean(-1),
        prob.mean(-1),
    ]
    return torch.stack(packed, 1)[use]


class Observe:
    def __init__(self, place):
        self.place = place
        self.ask = place.ask
        self.recall = AS.Recall.apply
        self.hear = place.hear

    def query(self, x):
        z = self.ask(x)
        j = self.j
        self.j += 1
        if self.cond == "silent":
            self.tape.append(z)
        if self.cond == "unchained" or self.cond == f"blind{j + 1}":
            z = self.tape[j]
        if self.cond == "blind_target":
            k = self.L
            z = tuple(
                torch.where(
                    ((torch.arange(len(v), device=v.device) // self.S) % k == k - 1).reshape(len(v), *([1] * (v.ndim - 1))), a, v
                )
                for a, v in zip(self.tape[j], z)
            )
        if self.cond == "heat50":
            z = (z[0], *(v * 50 for v in z[1:]))
        return z

    def answer(self, *x):
        if self.cond in ("one", "mass1", "normal"):
            r = winners(*x)
            if self.cond != "normal":
                return exact(x, r, self.cond == "mass1")
        y, s = self.recall(*x)
        n = x[11].size(-1)
        if self.cond == "normal":
            ix, b, z = r
            gap = float((1 - (x[3] - z).exp() - s[:, :, n]).abs().max())
            assert gap < 1e-4, gap
            self.gap = max(self.gap, gap)
            self.got.append((ix, b > x[3], (b - z).exp(), x[10][:, 1], len(ix) // self.S // 8))
        if self.cond == "pooled":
            w = s[:, :, n : n + 1]
            y = w * (y.sum(1, keepdim=True) / w.sum(1, keepdim=True).clamp(min=1e-12))
            s = w * (s.sum(1, keepdim=True) / w.sum(1, keepdim=True).clamp(min=1e-12))
        return y, s

    def heard(self, y, s, j):
        v = self.hear(y, s, j)
        return v * 0 if self.cond == "silent" else v

    def draw(self, m, c, w, st, t, kind, reader):
        self.gap = 0.0
        self.S = len(st.slots)
        self.L = min(t, P) + 1
        self.tape = []
        self.got = []
        names = [
            "normal",
            "silent",
            "unchained",
            "blind1",
            "blind2",
            "blind3",
            "blind4",
            "blind_target",
            "one",
            "mass1",
            "pooled",
            "heat50",
        ]
        # The geometry depends only on these positions, rows and world IDs, not the model's requests.
        cached = []
        old = st.candidates

        def same(*args):
            if not cached:
                cached.append(old(*args))
            return cached[0]

        rows = []
        with (
            patch.object(st, "candidates", same),
            patch.object(self.place, "ask", self.query),
            patch.object(self.place, "hear", self.heard),
            patch.object(AS.Recall, "apply", self.answer),
        ):
            for cond in names:
                self.cond = cond
                self.j = 0
                x = J.draw(m, c, w, st, t, none=False)[0]
                assert self.j == 4
                if cond == "normal":
                    control = x
                if cond == "blind1":
                    assert torch.equal(x, control)
                out = reader(x, w["P"].v[0, t].float())
                rows.append((out - J.coarse(w["c"]["frames"][0, t])).square().mean(-1))
        stats = count(self.got, kind, st)
        e = torch.stack(rows, -1)
        return e.mean(0), e[0], stats, names


@torch.no_grad()
def main(few):
    torch.manual_seed(0)
    model, cfg, _ = E.load(BASE / "ckpt_02.pt")
    chk = Observe(model.denoiser.place)
    split = D.load_split(cfg)
    with TR.autocast(J.DEV, cfg):
        reader = J.Reader(model, cfg, [e for e in split["monitor"] if MAZE or e.world])
        panel = J.Panel(split)
        tic = time.time()
        for n in np.linspace(0, len(panel.worlds) - 1, 48).astype(int)[:few]:
            out = DIR / "run" / f"view_{WORLD}_{n}.npz"
            if out.exists():
                continue
            times, kind = panel.frames(n)
            rare = np.argsort(-np.isin(kind, E.FAR[1:]).sum(1), kind="stable")[:4]
            pick = np.sort(np.r_[rare, [j for j in np.argsort(-(kind == 1).sum(1), kind="stable") if j not in rare][:4]])
            eps = panel.worlds[n]
            w, st = J.life(model, cfg, eps, [0, eps[0].shard, eps[0].slot])
            st.rekey(model.denoiser.place.fields, st.t)
            pieces = []
            counts = []
            gaps = []
            for j in pick.astype(int):
                t = int(times[j])
                k = torch.as_tensor(kind[j], device=J.DEV)
                x, y, z, names = chk.draw(model, cfg, w, st, t, k, reader)
                on = k >= 0
                ids = torch.stack([torch.full_like(k, n), torch.full_like(k, t), k], 1).float()
                pieces.append(torch.cat([ids, x, y], 1)[on].cpu().numpy())
                counts.append(z.cpu().numpy())
                gaps.append(chk.gap)
            np.savez_compressed(
                out, rows=np.concatenate(pieces), counts=np.concatenate(counts), names=names, maxerr=max(gaps), proxy=reader.error
            )
            del w, st
            print(n, round(time.time() - tic, 1), flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 48)
