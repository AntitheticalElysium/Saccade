"""Local gradient audit of Phase 3 on natural, earlier-life opportunities. No parameter updates."""

from pathlib import Path
import sys, time
import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent
P = ROOT.parent
RUN = ROOT / "run"
AUD = P / "20261219_belief_audit"
sys.path[:0] = [str(AUD), str(P / "20261218_memory_in_belief"), str(P / "20261219_phase4")]
from fresh import gpu_check
from binding import set_labels
from beliefs import E, M, MM, R, T, DG, DEV, temporal, load
from archive import NATIVE

S = E.S


def fixed(s, e, k):
    if isinstance(s, int) and s == 7 and e == 2 and k == 8:
        e = 3
    return e * (k + 1) + s


M.shortcut_code = fixed


class Read:
    def __init__(self, h):
        self.h = h

    @torch.no_grad()
    def retrieve(self, f, x, j):
        return self.h.retrieve(f, x.detach(), j)


def signals(m, h, x, t, k, bp):
    # Two independent flow corruptions plus the actual reward and continuation forecast.
    g = torch.Generator(device=DEV).manual_seed(340761 + x.world * 60001 + t)
    base = R.memory(x, [t])
    with torch.no_grad():
        ctx = R.context(m, x, base.t, True, 93000 + x.world * 60001 + t)
    ctx["bp"] = bp.reshape(1, 1, -1)
    obs = [z[t : t + 1, None].float() for z in (x.p, x.g, x.v)]
    fix = x.fix[t : t + 1, None]
    den = m.denoiser
    with T.autocast(DEV, m.cfg):
        outcome = m.outcome.features(bp[None], None)
        r = torch.tensor([x.z["reward"][t]], device=DEV)
        term = torch.tensor([x.z["done"][t]], device=DEV)
        lp = m.outcome.reward_logp(outcome, r)
        cont = m.outcome.cont_logit(outcome, r).float()
        reward = -(lp + F.logsigmoid(torch.where(term, -cont, cont))).mean()
        with torch.no_grad():
            h.inputs(base)
        scores = []
        for draw in range(2):
            sig = torch.randint(0, 8, (2,), generator=g, device=DEV)
            tau = [sig[j].float() / 8 for j in [0, 1, 0]]
            noisy = tuple(
                q * d + torch.randn(d.shape, generator=g, device=DEV) * (1 - q) for q, d in zip(tau, obs)
            )
            code = tuple(M.shortcut_code(u[None, None], 3, 8) for u in sig)
            pred = den.step(
                noisy,
                code,
                ctx["cmd"],
                (m.belief.memory(ctx["bp"]), ctx["record"]),
                fix,
                ctx["cache"],
                place=R.Hooks(base, Read(h), fix),
                pos=ctx["pos"],
            )[0]
            err = [(y.float() - a).square() * (0.9 * t + 0.1) for y, a, t in zip(pred, obs, tau)]
            scores.extend([sum(v.sum() for v in err) / 1880, err[0][0, 0, k].mean() / 1880 * 16])
    raw = torch.stack([*scores, reward])
    dirs = torch.stack(
        [torch.autograd.grad(s, bp, retain_graph=i < len(raw) - 1)[0] for i, s in enumerate(raw)]
    )
    assert torch.isfinite(dirs).all()
    return dirs, raw.detach()


def evidence(read, v, raw, w, mask, prior, good, act, grad, j):
    # Work in float64 for the local Jacobian to distinguish mathematical zeros from tiny values.
    width = read.dv
    V = v.double().unflatten(-1, (4, width))
    out = read.out.weight.bfloat16().double()
    scores = torch.einsum("ehv,lhv->lhe", V, (grad.double() @ out).reshape(len(grad), 4, width))
    W = w.double()
    neg = mask & prior & ~good & (act == 5)
    assert good.any() and not (good & ~mask).any()
    if not neg.any():
        neg = mask & ~good & (act == 5)
    if not neg.any():
        neg = mask & ~good
    s = scores[:, 0:2]
    soft = W[None, :2] * (s - (W[None, :2] * s).sum(-1, keepdim=True))
    val = scores[:, 2:] * W[None, 2:]
    ordered = val - raw[None, 2:].double().sigmoid() * val.cumsum(-1)
    derivative = torch.cat([soft, ordered], 1).masked_fill(~mask, 0.0)
    # More negative gradient means increasing this logit would lower loss.
    total = derivative.abs().sum(-1)
    gm = derivative[:, :, good].abs().sum(-1)
    dgood = scores[:, :, good].mean(-1)
    dbad = scores[:, :, neg].mean(-1)
    cost = scores.std(-1).clamp_min(1.0e-30)
    preference = (dbad - dgood) / cost
    rank = (scores[:, :, neg] > dgood[..., None]).double().mean(-1)
    latest = torch.where(mask)[0][-1]
    if j:
        # Verify the analytic derivative against autograd at these same arithmetic weights.
        z = raw.double().detach().requires_grad_()
        # For softmax preserve actual nonempty mass by differentiating a local exponential tilt.
        q = z[:2] - z[:2].detach()
        p = W[:2] * q.exp() / (1 + (W[:2] * (q.exp() - 1)).sum(-1, keepdim=True))
        r = z[2:]
        prob = r.sigmoid().masked_fill(~mask, 0.0)
        tail = F.softplus(r).masked_fill(~mask, 0.0)
        att = prob * (-(tail.flip(-1).cumsum(-1).flip(-1) - tail)).exp()
        test = torch.autograd.grad((torch.cat([p, att], 0) * scores[0]).sum(), z)[0]
        torch.testing.assert_close(test, derivative[0], atol=1e-10, rtol=0.002)
    return dict(
        mass=W[:, good].sum(1),
        n=mask.sum(),
        ng=good.sum(),
        nn=neg.sum(),
        blank=1 - W.sum(-1),
        latest=W[:, latest],
        good_gradient=gm,
        total_gradient=total,
        correct_direction=-derivative[:, :, good].sum(-1),
        preference=preference,
        percentile=rank,
        raw_gain=dbad - dgood,
        conditional=W[:, good].sum(1) / W.sum(-1).clamp_min(1e-300),
    )


def world(m, h, w, smoke):
    cases = E.cases(w)
    x = R.device(R.data(w))
    x.model = m
    x.bp = torch.tensor(np.load(AUD / "run" / f"bp{w}.npy")[0], device=DEV)
    b = m.belief
    seq = b.initial(1, DEV)
    record = m.record.zero(1, DEV)
    exp = MM.Experience(x, x.z)
    flag = set_labels(w, x, cases)
    times = np.array([r["t"] for r in cases])
    if smoke:
        times = times[:2]
    first, act, rew, end = (torch.tensor(x.z[y], device=DEV) for y in ("first", "act", "reward", "done"))
    logs = []
    for start in range(0, int(max(times)) + 1, 256):
        ts = torch.arange(start, min(x.n, start + 256), device=DEV)
        sub = np.where((times >= start) & (times < start + len(ts)))[0]
        f = first[ts][None]
        ids = f.long().cumsum(1).repeat_interleave(2, 1)
        with torch.no_grad(), T.autocast(DEV, m.cfg):
            p = M.Percept(x.p[None, ts].float(), x.g[None, ts].float(), x.v[None, ts].float(), x.fix[None, ts])
            _, rs = m.record.scan(p.p, f, record)
            record = rs[:, -1].clone()
            inp = b.tokens(b.percept_embed(p, rs), rew[None, ts], end[None, ts], act[None, ts].long())
            low, left = temporal(b, inp, seq, ids, range(3))
            s = MM.store_context(b, [exp], ts[None], torch.ones_like(f))
            res = b.read(low, inp, s)
            if len(sub):
                wei, raw, blank = DG.weights(b.read, low, inp, s)
                v = b.read.v(s.val_in)[0].float()
        res = res.detach().requires_grad_(bool(len(sub)))
        with T.autocast(DEV, m.cfg):
            z, right = temporal(b, low + res, seq, ids, range(3, 6))
            post = b.final_norm(z)[0, 1::2].float()
        seq = left + tuple(type(c)(**{name: value.detach() for name, value in vars(c).items()}) for c in right)
        for iq, i in enumerate(sub):
            r = cases[i]
            t = r["t"]
            at = t - start
            var = post[at].detach().clone().requires_grad_()
            rms = (var.detach() - x.bp[t + 1]).square().mean().sqrt()
            assert float(rms) < 0.025
            dirs, loss = signals(m, h, x, t + 1, r["slot"], var)
            ds = []
            for k, vec in enumerate(dirs):
                g = torch.autograd.grad(
                    post[at], res, vec, retain_graph=(iq + 1 < len(sub) or k + 1 < len(dirs))
                )[0]
                assert g[:, 2 * at + 2 :].abs().max() < 0.00001 if g.size(1) > 2 * at + 2 else True
                ds.append(g[0, 2 * at].float())
            ds = torch.stack(ds)
            gradients = torch.stack(
                [
                    (ds[0] + ds[2]) / 2,
                    (ds[1] + ds[3]) / 2,
                    (ds[0] + ds[2] - ds[1] - ds[3]) / 2,
                    ds[4],
                    ds[0],
                    ds[2],
                ]
            )
            mask = s.mask[0, at]
            details = evidence(
                b.read,
                v,
                raw[0, :, at],
                wei[0, :, at],
                mask,
                s.earlier[0, at].bool(),
                flag[i, : len(mask)],
                act[: len(mask)],
                gradients,
                not logs,
            )
            has_conflict = min(9, r["before"] + NATIVE[r["tag"]]) != r["after"]
            row = dict(
                w=w,
                t=t,
                tag=r["tag"],
                conflict=has_conflict,
                loss=loss,
                err=rms,
                norm=gradients.norm(dim=1),
                sim=F.cosine_similarity(gradients[0], gradients[1], dim=0, eps=1e-30),
                drawsim=F.cosine_similarity(ds[0], ds[2], dim=0, eps=1e-30),
                **details,
            )
            logs.append({a: z.detach().cpu().numpy() if torch.is_tensor(z) else z for a, z in row.items()})
    return {k: np.stack([r[k] for r in logs]) for k in logs[0]}


def main():
    gpu_check()
    m, h, *_ = load()
    smoke = "--smoke" in sys.argv
    toc = time.monotonic()
    items = []
    for w in np.unique(np.load(AUD / "counters.npz")["world"]):
        path = RUN / f"gradient{w}.npz"
        if smoke or not path.exists():
            gpu_check()
            now = world(m, h, int(w), smoke)
            print(
                w,
                len(now["w"]),
                float(now["mass"].mean()),
                round(time.monotonic() - toc, 1),
                int(torch.cuda.max_memory_allocated() / 2**20),
                flush=True,
            )
            if smoke:
                break
            np.savez_compressed(path, **now)
        items.append(dict(np.load(path)))
    if not smoke:
        np.savez_compressed(
            ROOT / "pressure.npz", **{k: np.concatenate([b[k] for b in items]) for k in items[0]}
        )


if __name__ == "__main__":
    main()
