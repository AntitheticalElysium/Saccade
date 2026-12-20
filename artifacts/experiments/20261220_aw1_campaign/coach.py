"""The same current-world computation supplies visual, outcome and online decision targets. No gaze labels."""

from net import torch, F, M, GR, C, DEV, gen, tensor, cast, np
from agent import pack, pieces
from types import SimpleNamespace as NS


def flat_first(a, n):
    return a[:, None].expand(-1, n, *a.shape[1:]).flatten(0, 1)


def expand_table(table, n):
    return [
        (flat_first(k, n), flat_first(v, n), None if mask is None else flat_first(mask, n))
        for k, v, mask in table
    ]


def expand_pre(pre, n):
    return NS(raw=[(flat_first(k, n), flat_first(v, n)) for k, v in pre.raw], c=flat_first(pre.c, n))


def reduce_noise(m, px):
    a = M.cell_pixels(px).reshape(-1, 7, 7, 3).permute(0, 3, 1, 2).float()
    z = F.adaptive_avg_pool2d(a, m.perception.acuity).round()
    up = F.interpolate(z, (7, 7), mode="bilinear", align_corners=False).round().byte().permute(0, 2, 3, 1)
    return up.reshape(-1, 3, 3, 7, 7, 3).transpose(2, 3).reshape(-1, 21, 21, 3)


def decode(z):
    return z.prob.float()


def layout(actor, args):
    return 18 + 4 * len(actor.m.belief.mixers)


def start(actor, args):
    size = layout(actor, args)
    if len(args) > size:
        p, v, rst, c, feat, intent, *kv = args[size:]
        prior = args[9] * (~args[4][:, None])
        past = actor.s.prefix(args[10], args[11], args[5])
        pairs = list(zip(kv[::2], kv[1::2]))
        tt = 0
        reads = []
        for block, pair in zip(actor.s.d.blocks, pairs):
            if block.temporal:
                reads.append(actor.s.current(past[tt], *pair))
                tt += 1
            else:
                reads.append((*pair, None))
        pre = NS(c=c, reads=reads, raw=pairs)
        score = actor.eye(feat, reads, c, intent)
        return NS(
            p=p,
            v=v,
            rst=rst,
            prior=prior,
            past=past,
            pre=pre,
            features=feat,
            intent=intent,
            code=torch.full_like(args[7], actor.context),
            z=score,
            prob=actor.eye.dist(score, args[4], actor.share),
        )

    (
        frame,
        reward,
        term,
        act,
        first,
        ep,
        pos,
        prev,
        rec,
        bp,
        hist,
        old,
        place,
        eta,
        light,
        noise,
        u,
        gumbel,
        *cs,
    ) = args
    return actor.start(frame, first, ep, pos, prev, rec, bp, hist, old, place, eta, light)


def current(actor, args, z, windows, degraded=False, read=True):
    args = args[: layout(actor, args)]
    m = actor.m
    (
        frame,
        reward,
        term,
        act,
        first,
        ep,
        pos,
        prev,
        rec,
        bp,
        hist,
        old,
        place,
        eta,
        light,
        noise,
        u,
        gumbel,
        *cs,
    ) = args
    rows, n = windows.shape
    rep = lambda x: flat_first(x, n)
    fix = actor.s.centres[windows.flatten()]
    px = M.crop(rep(frame), fix)
    if degraded:
        px = reduce_noise(m, px)
    g = m.perception.sharp(px)
    actual = M.Percept(rep(z.p), g, rep(z.v), fix)
    carry = GR.reset_carry(pack([rep(x) for x in cs]), rep(first))
    bc, nxt, state = pieces(m.belief, actual, rep(z.rst), rep(reward), rep(term), rep(act), carry)
    pre = expand_pre(z.pre, n)
    post = actor.s.after(
        pre,
        0.875 * g + 0.125 * rep(noise),
        fix,
        rep(pos),
        rep(prev),
        rep(place),
        expand_table(z.past, n),
        rep(z.code),
    )
    policy = {}
    if read:
        # The decision only reads the posterior. The current command is not a conditioning variable.
        for kind, model in actor.bodies.items():
            h = z.intent
            if kind == "prior" and "revise" in actor.bodies:
                h = model.before(z.pre.reads, z.pre.c, z.prior)
            value = model.after(post.reads, post.c, bc, rep(h))
            policy[kind] = model.logits(value).view(rows, n, 8, 17)
    return NS(bc=bc, nxt=nxt, new=post.new, policy=policy, sharp=g, fix=fix)


@torch.no_grad()
def teach(actor, args, future, windows, probe, eps, mode=False):
    with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False, enabled=args[0].is_cuda):
        z = start(actor, args)
        now = current(actor, args, z, windows, read=actor.eye.factor)
        m = actor.m
        r, n = windows.shape
        rep = lambda x: flat_first(x, n)
        frame, reward, dead, act, first, ep, pos, prev, rec, bp, hist, old, place, *tail = args
        nx, ny, nd, npos, ntable = future
        feat = m.outcome.features(now.nxt, None)
        y = rep(ny)
        l = m.outcome.reward_logp(feat, y)
        cont = F.logsigmoid(torch.where(rep(nd), -1.0, 1.0) * m.outcome.cont_logit(feat, y).float())
        truth = rep(M.cell_pixels(M.crop(nx, actor.s.centres[probe])))
        p, v = m.perception.periphery(nx)
        committed = actor.s.next(rep(hist), now.new)
        stored = torch.cat([old[:, 1:], ep[:, None]], 1)
        past = actor.s.prefix(committed, rep(stored), rep(ep))
        cond = rep(z.code)
        pre = actor.s.before(
            rep(0.875 * p + 0.125 * eps[0]),
            rep(0.875 * v + 0.125 * eps[1]),
            rep(z.rst),
            now.nxt,
            rep(npos),
            rep(act),
            rep(ntable),
            past,
            cond,
        )
        zero = torch.full_like(cond, M.shortcut_code(0, 2, 8))
        later = actor.s.after(
            pre, rep(eps[2]), rep(actor.s.centres[probe]), rep(npos), rep(act), rep(ntable), past, zero
        )
        cells = M.window(rep(actor.s.centres[probe]))
        mu, s = m.pixels(m.tsp.reconstruct(later.out, rep(v), cells), rep(v), cells)
        visual = -M.pixel_nll(mu, s, truth).mean((-1, -2))
        scores = [l + cont, visual]
        if actor.eye.factor:
            logits = now.policy["revise"][:, :, 0].reshape(-1, 17)
            scores.append(-F.cross_entropy(logits, rep(act), reduction="none"))
        labels = torch.stack(scores, 1).reshape(r, n, -1).float()
        if mode:
            return labels, z, now
        return labels, z


def random_teacher(n, k, seed, device):
    rg = torch.Generator(device=device).manual_seed(int(seed))
    windows = torch.rand(n, 49, device=device, generator=rg).argsort(1)[:, :k]
    probe = torch.randint(49, (n,), device=device, generator=rg)
    eps = tuple(torch.randn((n,) + shape, device=device, generator=rg) for shape in [(81, 16), (8,), (9, 64)])
    return windows, probe, eps


def merge(batch):
    return tuple(torch.cat([q[i] for q in batch]) for i in range(len(batch[0])))


def credit_loss(eye, results, z, windows, expert):
    eta = results - results.mean(1, keepdim=True)
    target = eta[:, :, :2] / eye.scale
    with torch.autocast("cuda", enabled=results.is_cuda, dtype=torch.bfloat16):
        output = eye(z.features, z.pre.reads, z.pre.c, z.intent)
    chosen = output.gather(1, windows[..., None].expand(-1, -1, output.shape[-1]))
    contrast = chosen - chosen.mean(1, keepdim=True)
    predictive = (contrast[:, :, :2] - target).square().mean()
    reported = {"predict": float(predictive.detach()), "nexpert": int(expert.sum())}
    loss = predictive
    if eye.factor:
        dose = eta[:, :, 2]
        err = (contrast[:, :, 2] - dose / eye.norm_motor.clone()).square().mean(1)
        motor = (err * expert).sum() / expert.sum().clamp_min(1)
        reported.update(motor_mse=float(motor.detach()), actual_scale=float(eye.norm_motor))
        if eye.c2:
            loss = loss + 0.25 * motor
    return loss, reported
