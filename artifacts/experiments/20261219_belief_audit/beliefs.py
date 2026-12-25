"""Replicate the belief pass, reuse its lower layers, evaluate alternative reads on strictly legal histories."""

from pathlib import Path
import time
import sys
import numpy as np
import torch
from torch.nn import functional as F
import evaluate as E
from evaluate import MM, M, R, T, DEV
from importlib import import_module

DG = import_module("artifacts.experiments.20261218_memory_in_belief.diagnose")

ROOT = Path(__file__).resolve().parent
RUN = ROOT / "run"
ARMS = ["on", "off", "bias", "prior_off", "rotate", "newest"]
METRICS = [
    "joint",
    "reward",
    "alive",
    "changed_reward",
    "terminal",
    "earlier_joint",
    "same_life_joint",
    "counter_joint",
    "pdeath",
]
BINS = ["newest5", "6-8", "9-32", "33-256", "older", "earlier", "empty"]


def load(step=1800):
    torch.cuda.set_per_process_memory_fraction(0.59)
    return E.models(E.OUT / f"final_{step}.pt")


def temporal(net, x, st, seq, ids):
    state = []
    for i in ids:
        add, c = net.mixers[i](net.norms[i](x), st[i], seq)
        x = x + add
        state.append(c)
    return x, tuple(state)


def values(read, w, s, h):
    v = read.v(s.val_in).float().unflatten(-1, (read.H, read.dv))
    a = torch.einsum("bhse,behd->bshd", w, v).flatten(-2)
    return read.out(a.to(h.dtype)).to(h.dtype)


def rotation(w, s, rng):
    # For each query randomly rotate the legal values by a nonzero amount, never draw a future value.
    # Valid source positions always form a prefix of the valid original transition list.
    mask = s.mask[0]
    size = mask.sum(-1)
    usable = torch.where(mask.any(0))[0]
    ans = torch.zeros_like(w)
    if not len(usable):
        return ans
    n = size[:, None].clamp_min(1)
    shift = 1 + (torch.rand(n.shape, device=DEV, generator=rng) * (n - 1)).floor().long()
    index = torch.arange(len(usable), device=DEV)[None]
    ok = index < size[:, None]
    assert torch.equal(mask[:, usable], ok)
    dest = (index + shift) % n
    assert ((dest != index) | ~ok | (n == 1)).all()
    ix = torch.where(ok, dest, index)
    ans[:, :, :, usable] = w[:, :, :, usable].gather(-1, ix[None, None].expand(1, w.shape[1], -1, -1))
    assert not (ans.masked_select(~s.mask[:, None]) != 0).any()
    return ans


def weights(net, h, x, s, ts, rng):
    read = net.read
    w, _, _ = DG.weights(read, h, x, s)
    age = ts[:, None] - torch.arange(1, w.shape[-1] + 1, device=DEV)[None]
    prior = s.earlier[0].bool()
    bins = [
        (age == 5),
        (age >= 6) & (age <= 8),
        (age >= 9) & (age <= 32),
        (age >= 33) & (age <= 256),
        age > 256,
    ]
    status = torch.stack(
        [(w[0] * (z & ~prior)).sum(2) for z in bins] + [(w[0] * prior).sum(2), 1 - w[0].sum(2)], -1
    )
    normal = values(read, w, s, h)
    arms = {
        "on": normal,
        "off": torch.zeros_like(normal),
        "bias": values(read, w * 0, s, h),
        "rotate": values(read, rotation(w, s, rng), s, h),
    }
    old = s.mask
    s.mask = s.mask & ~s.earlier.bool()
    arms["prior_off"] = values(read, DG.weights(read, h, x, s)[0], s, h)
    s.mask = old
    ix = (s.mask[0].long() * torch.arange(1, w.shape[-1] + 1, device=DEV)).max(-1).values
    simple = torch.zeros_like(w)
    rows = torch.where(ix > 0)[0]
    simple[0, 3, rows, ix[rows] - 1] = 1
    arms["newest"] = values(read, simple, s, h)
    return arms, status


def forecast(m, bp, real, alive):
    hd = m.outcome
    f = hd.features(bp, None)
    reward = hd.reward_logp(f, real).float()
    logit = hd.cont_logit(f, real).float()
    cont = F.logsigmoid(torch.where(alive, logit, -logit))
    return reward, cont, torch.sigmoid(-logit)


@torch.no_grad()
def world(m, w, check):
    x = R.device(R.data(w))
    x.model = m
    z = x.z
    n = x.n
    exp = MM.Experience(x, z)
    cs = E.cases(w)
    inds = torch.tensor([u["t"] + 1 for u in cs], device=DEV, dtype=torch.long)
    src = torch.tensor([u["source"] for u in cs], device=DEV, dtype=torch.long)
    which = torch.zeros(n, device=DEV, dtype=torch.bool)
    which[inds] = True
    rng = torch.Generator(device=DEV).manual_seed(914720 + w)
    bt = m.belief
    net = bt.initial(1, DEV)
    prev = {a: net[3:] for a in ARMS}
    record = m.record.zero(1, DEV)
    header = torch.zeros(len(ARMS), 1, 256, device=DEV)
    bp = []
    status = []
    src_mass = []
    injections = []

    def to(k):
        return torch.tensor(z[k], device=DEV)

    action = to("act").long()
    first = to("first")
    reward = to("reward").float()
    done = to("done")
    for l0 in range(0, n, 256):
        ts = torch.arange(l0, min(l0 + 256, n), device=DEV)
        f = first[ts][None]
        seq = f.long().cumsum(1).repeat_interleave(2, 1)
        P = M.Percept(x.p[ts][None].float(), x.g[ts][None].float(), x.v[ts][None].float(), x.fix[ts][None])
        with T.autocast(DEV, m.cfg):
            _, rs = m.record.scan(P.p, f, record)
            record = rs[:, -1].clone()
            tok = bt.tokens(bt.percept_embed(P, rs), reward[ts][None], done[ts][None], action[ts][None])
            lower, new = temporal(bt, tok, net, seq, range(3))
            s = MM.store_context(bt, [exp], ts[None], torch.ones_like(f))
            res, stats = weights(bt, lower, tok, s, ts, rng)
            status.append(stats)
            injections.append(torch.stack([res[a].float().norm(dim=-1)[0] for a in ARMS]))
            qidx = torch.where(((inds - 1) >= l0) & ((inds - 1) < l0 + len(ts)))[0]
            if len(qidx):
                pos = inds[qidx] - 1 - l0
                earlier = src[qidx]
                assert s.mask[0, pos, earlier].all() and s.earlier[0, pos, earlier].bool().all()
                wt, raw, null = DG.weights(bt.read, lower, tok, s)
                rawat = raw[0, :, pos, earlier].T
                # Use the evaluated rule on eligible sources, forcing a singleton plus its normal null.
                gap = 30 - null[0, :, pos].T
                bound = torch.cat([gap.sigmoid(), torch.full_like(gap, 30.0).sigmoid()], 1)
                src_mass.append(
                    torch.cat([qidx[:, None], wt[0, :, pos, earlier].T, rawat, null[0, :, pos].T, bound], 1)
                )
            data = []
            for a in ARMS:
                v = res[a]
                up = lower + torch.stack([v, torch.zeros_like(v)], 2).flatten(1, 2)
                y, prev[a] = temporal(bt, up, net[:3] + prev[a], seq, range(3, 6))
                data.append(bt.final_norm(y)[:, 1::2].float())
            net = new + prev["on"]
            nxt = torch.cat(data)
            bp.append(torch.cat([header, nxt[:, :-1]], 1) * (~f)[..., None])
            header = nxt[:, -1:].clone()
    bp = torch.cat(bp, 1)
    status = torch.cat(status, 1)
    inj = torch.cat(injections, 1)
    if check:
        for a in ["on", "off"]:
            ref = E.beliefs(m, x, exp, read=a == "on")[0]
            err = (ref - bp[ARMS.index(a)]).abs().max()
            print("check", w, a, float(err))
            assert err < 1.0e-6
    approved = ~first
    y1, y2, death = forecast(m, bp, reward[None].expand(len(bp), -1), ~done[None])
    joint = y1 + y2
    earlier = to("life") > 1
    groups = [approved] * 3 + [
        approved & (reward != 0) & ~done,
        done,
        approved & earlier,
        approved & ~earlier,
        which,
        approved,
    ]
    metric = [joint, y1, y2, y1, y2, joint, joint, joint, death]
    scores = torch.stack([v[:, sel].double().sum(1) for v, sel in zip(metric, groups)])
    den = torch.stack([a.sum() for a in groups])
    rms = (bp - bp[0]).float().square().sum((1, 2)).double()
    focus = status[:, inds - 1, :].sum(1)
    sm = torch.cat(src_mass) if src_mass else torch.zeros(0, 15, device=DEV)
    if len(sm):
        sm = sm[sm[:, 0].argsort()]
        assert torch.equal(sm[:, 0].long(), torch.arange(len(cs), device=DEV))
    assert torch.isfinite(scores).all()
    # Retain beliefs locally to replay the corrected control on paired forecast cases.
    preds = bp.cpu().numpy()
    np.save(RUN / f"bp{w}.npy", preds)
    return dict(
        world=w,
        arms=ARMS,
        n=n,
        nfocus=len(cs),
        bins=BINS,
        metrics=METRICS,
        ages=status.double().sum(1).cpu().numpy(),
        focus=focus.cpu().numpy(),
        source=sm.cpu().numpy(),
        den=den.cpu().numpy(),
        scores=scores.cpu().numpy(),
        rms=rms.cpu().numpy(),
        inj=inj.mean(1).cpu().numpy(),
        count_null=(status[:, :, -1] > 0.99).sum(1).cpu().numpy(),
    )


@torch.no_grad()
def main():
    m, _, _, _, _, k = load()
    assert k == 1800 and MM.C["before_mixer"] == 3
    start = time.monotonic()
    todo = [216, 239] if "--smoke" in sys.argv else range(216, 312)
    for w in todo:
        dest = RUN / f"replay{w}.npz"
        if dest.exists():
            continue
        r = world(m, w, w in [216, 239, 274, 300])
        print(
            w,
            r["n"],
            r["nfocus"],
            round(time.monotonic() - start, 1),
            int(torch.cuda.max_memory_allocated() / 2**20),
            flush=True,
        )
        if "--smoke" not in sys.argv:
            tmp = dest.with_suffix(".tmp.npz")
            np.savez_compressed(tmp, **r)
            tmp.replace(dest)


if __name__ == "__main__":
    main()
