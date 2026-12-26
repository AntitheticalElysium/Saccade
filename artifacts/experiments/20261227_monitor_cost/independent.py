"""Batch separate held-out Craftax games, preserving every original test exposure.

The perception and token statistics are computed on real (un-padded) input.
After that point only the ends of shorter sequences are padded. Every valid
item is scored against the original timestamps and random number streams.
"""

from dataclasses import dataclass
from collections import defaultdict
from common import M, D, TR, torch, np


@dataclass
class Visit:
    i: int
    length: int
    picks: list
    group: list
    name: int


def schedule(eps, m, p, n_windows):
    lengths = np.array([e.T for e in eps])
    picks = np.random.default_rng(m["fixed_noise_seed"]).choice(
        int(lengths.sum()), n_windows or m["windows"], replace=False
    )
    offsets = np.r_[0, np.cumsum(lengths)]
    ep_of = np.searchsorted(offsets, picks, side="right") - 1
    count = 0
    series = []
    for g in D.worlds(eps):
        if not np.isin(g, ep_of).any():
            continue
        prefix = np.cumsum([0, *(eps[i].T + 1 for i in g)])
        pts = []
        for j, i in enumerate(g):
            for t in picks[ep_of == i] - offsets[i] + 1:
                last = int(prefix[j] + t)
                u = max(0, last - p)
                pts.append((count, u, last - u + 1, int(i), int(t)))
                count += 1
        series.append(Visit(len(series), int(prefix[-1]), pts, g, int(g[0])))
    assert len(picks) == count
    return series, count


def padded(seq):
    n = max(z.shape[1] for z in seq)

    def fill(z):
        return z if z.shape[1] == n else torch.cat([z, z[:, -1:].expand(-1, n - z.shape[1], *z.shape[2:])], 1)

    return torch.cat([fill(z) for z in seq])


def encode(model, cfg, eps, g, m, dev):
    rec = [
        (i, 1, t, *D.fixation_prior(np.random.default_rng([m["fixed_fixation_seed"], int(i), t]), ()))
        for i in g
        for t in range(eps[i].T + 1)
    ]
    c = TR.tensors(D.gather(eps, [rec], cfg["memory"]["sensor"]), dev)
    pieces, states, records = [], [], []
    state = model.record.zero(1, dev)
    for a in range(0, len(rec), 256):
        sl = slice(a, a + 256)
        pe = model.perception(c["frames"][:, sl], c["fixation"][:, sl])
        rb, rs = model.record.scan(pe.p, c["first"][:, sl], state)
        pieces.append(pe.parts())
        states.append(model.belief.percept_embed(pe, rs))
        records.append(rb.bfloat16().cpu())
        state = rs[:, -1].clone()
    c.pop("frames")
    return (c, tuple(torch.cat(p, 1) for p in zip(*pieces)), torch.cat(states, 1), torch.cat(records, 1))


def fuse(lanes, device):
    c = {k: padded([row[0][k] for row in lanes]) for k in lanes[0][0]}
    n = torch.tensor([row[0]["valid"].shape[1] for row in lanes], device=device)
    c["valid"] &= torch.arange(c["valid"].shape[1], device=device) < n[:, None]
    # Repeating an endpoint does not turn it into a real observation.
    c["first"] &= c["valid"]
    c["world"] = c["world"].masked_fill(~c["valid"], -1)
    parts = [padded(z) for z in zip(*(r[1] for r in lanes))]
    pe = M.Percept(*parts, c["fixation"])
    embedding = padded([row[2] for row in lanes])
    read = padded([row[3] for row in lanes])
    return c, pe, embedding, read


def context_draw(parts, counts, tau, noise):
    # Each physical life carries its original independent generator.
    # Nothing is drawn for right padding. All frame groups retain the
    # original order in that life, even with a short last tile.
    by_world = []
    for j, (n, gen) in enumerate(zip(counts, noise)):
        if n <= 0:
            by_world.append([v[j : j + 1].float() for v in parts])
        else:
            by_world.append(M.context_noise(tuple(v[j : j + 1, :n].float() for v in parts), tau, gen))
    return tuple(padded(items).to(v.dtype) for items, v in zip(zip(*by_world), parts))


def live(model, cfg, c, pe, emb, read, schedule, noise, block=64):
    place = model.denoiser.place
    p = cfg["data"]["context_prefix"]
    b, n, d = emb.shape
    dev = emb.device
    st = place.store(b, p + n, dev, blank=p)
    carry = model.belief.initial(b, dev)
    last = torch.zeros(b, 1, cfg["belief"]["width"], device=dev)
    k, tc = model.denoiser.k_max, cfg["shortcut"]["context_signal"]
    all_prior = []
    for a in range(0, n, block):
        end = min(a + block, n)
        s = slice(a, end)
        if a:
            now = {
                name: c[name][:, a - 1 : a + 1]
                for name in ("reward", "terminated", "first", "prev_action", "valid")
            }
            surprise = model.outcome.surprise(last[:, 0], now["reward"][:, 1], now["terminated"][:, 1])
            place.settle(st, now, 1, surprise)
        past = model.belief.recollection.past(st, t=st.t)
        toks = model.belief.tokens(emb[:, s], *(c[name][:, s] for name in ("reward", "terminated", "action")))
        first = c["first"][:, s]
        fresh = (torch.arange(a, end, device=dev) == 0)[None].expand(b, -1)
        h, carry = model.belief(
            toks, (*carry[:-1], past), first.long().cumsum(1).repeat_interleave(2, 1), fresh=fresh
        )
        before = torch.cat([last.to(h.dtype), h[:, 1::2][:, :-1]], 1) * (~first)[..., None]
        last = h[:, -1:]
        all_prior.append(before)
        j = torch.arange(a - p, end, device=dev)
        istrue = j[None] >= 0
        j = j.clamp(min=0)
        tape = {name: v[:, j] for name, v in c.items()}
        tape["valid"] &= istrue
        answer = M.Percept(*(v[:, s] for v in (*pe.parts(), pe.fix)))
        surprise = model.outcome.surprise(before, c["reward"][:, s], c["terminated"][:, s])
        run = place.run(st, answer, tape, p, h[:, ::2], surprise, True)
        taken = torch.cat(all_prior[-2:], 1)[:, j - max(0, a - block)]
        counts = [min(p + end - a, p + r.length - a) if a < r.length else 0 for r in schedule]
        z = context_draw([v[:, j] for v in pe.parts()], counts, tc / k, noise)
        assert z[0].shape[:2] == (b, p + end - a)
        code = torch.full(
            (b, p + end - a), M.shortcut_code(tc, k.bit_length() - 1, k), device=dev, dtype=torch.long
        )
        memory = model.belief.memory(taken), read[:, j.cpu()].to(dev)
        model.denoiser(
            z,
            code,
            tape["prev_action"],
            memory,
            tape["fixation"],
            tape["episode"],
            tape["valid"],
            tape["position"],
            run,
        )
        st.t += end - a
    return torch.cat(all_prior, 1), st


def grade(prob, model, cfg, c, pe, read, before, st, ordered, width, dev):
    sc = cfg["shortcut"]
    p = cfg["data"]["context_prefix"]
    m = cfg["p1"]["monitor"]
    levels = torch.arange(sc["k_max"], device=dev)
    k = len(levels)
    # Work items with short prefixes must never see padded history.
    groups = defaultdict(list)
    for j, r in enumerate(ordered):
        for mark in r.picks:
            groups[mark[2]].append((j, *mark))
    for n, records in groups.items():
        for a in range(0, len(records), width):
            batch = records[a : a + width]
            b = len(batch)
            tt = np.asarray(batch, dtype=np.int64)
            lane = torch.from_numpy(tt[:, 0, None].copy())
            idx = torch.from_numpy(tt[:, 2, None].copy()) + torch.arange(n)
            lanes = lane.expand(-1, n).to(dev)
            where = idx.to(dev)

            def repeat(x):
                return x[:, None].expand(b, k, *x.shape[1:]).flatten(0, 1)

            def select(t):
                return repeat(t[lanes, where])

            x0 = tuple(select(z) for z in pe.parts())
            generators = [
                torch.Generator(device=dev).manual_seed(m["fixed_noise_seed"] * 1_000_003 + i * 4099 + t)
                for j, u, o, l, i, t in batch
            ]
            eps = tuple(
                torch.cat([torch.randn(v[:k].shape, device=dev, generator=g) for g in generators], 0) for v in x0
            )
            sg = torch.full((b * k, n), sc["context_signal"], device=dev, dtype=torch.long)
            sg[:, -1] = levels.repeat(b)
            level = sg, torch.full_like(sg, k.bit_length() - 1)
            row = where + p
            run = M.PlaceRun(
                model.denoiser.place,
                st,
                lanes,
                row,
                *(c[name][lanes, where] for name in ("position", "world", "episode")),
                st.t,
            )
            src, clock, spans, pair = run.index
            run.index = (
                src,
                repeat(clock.view(b, n)).flatten(),
                repeat(spans.reshape(b, n, -1, 2)).reshape(-1, 2),
                pair,
            )
            memory = model.belief.memory(select(before)), repeat(read[lane, idx].to(dev))
            score = M.shortcut_loss(
                model.denoiser,
                x0,
                select(c["prev_action"]),
                memory,
                select(c["fixation"]),
                select(c["episode"]),
                select(c["valid"]),
                select(c["position"]),
                sc,
                torch.zeros(b * k, dtype=torch.bool, device=dev),
                False,
                [level] * 2,
                eps,
                run,
            )
            for (_, i, *_), v in zip(batch, score[:, -1].reshape(b, k).float().cpu()):
                assert prob[i] is None
                prob[i] = v


class Histories:
    def __init__(self, batch=4, width=8):
        self.batch = batch
        self.width = width
        self.windows = []

    @torch.no_grad()
    def __call__(self, model, cfg, eps, n_windows):
        m = cfg["p1"]["monitor"]
        dev = next(model.parameters()).device
        p = cfg["data"]["context_prefix"]
        shots, count = schedule(eps, m, p, n_windows)
        scores = [None] * count
        tokens = [None] * len(shots)
        plan = sorted(shots, key=lambda r: r.length)
        with TR.autocast(dev, cfg):
            for a in range(0, len(plan), self.batch):
                bundle = plan[a : a + self.batch]
                inputs = [encode(model, cfg, eps, r.group, m, dev) for r in bundle]
                for x, r in zip(inputs, bundle):
                    v = x[1][0]
                    assert v.shape[1] == r.length
                    tokens[r.i] = v[0, ::8].reshape(-1, v.shape[-1]).float()
                c, pe, emb, read = fuse(inputs, dev)
                del inputs
                noise = [
                    torch.Generator(dev).manual_seed(m["fixed_noise_seed"] * 1_000_003 + r.name * 4099 + 4098)
                    for r in bundle
                ]
                before, st = live(model, cfg, c, pe, emb, read, bundle, noise)
                grade(scores, model, cfg, c, pe, read, before, st, bundle, self.width, dev)
                del c, pe, emb, read, before, st
        all_ = torch.stack(scores)
        self.windows.append(all_.numpy())
        ev = torch.linalg.eigvalsh(torch.cov(torch.cat(tokens).T)).clamp(min=0)
        return dict(
            g1=float(all_.mean()),
            g1_by_level=all_.mean(0).tolist(),
            levels=(torch.arange(len(all_[0])).float() / len(all_[0])).tolist(),
            periphery_effective_rank=float(ev.sum() ** 2 / (ev**2).sum()),
            windows=len(all_),
        )
