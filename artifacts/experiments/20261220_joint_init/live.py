"""One real prefix, streamed eye and Mamba, then a causal chunk for truncated training."""

from access import M, T, GR, C, torch, nn, F, np, DEV, S, L, H, D, NS, SEED, gen, tensor, MM, encode
from spatial import Spatial
from saccade import gaze_credit as GC
import time


@torch.no_grad()
def acquire(b, start, seed, training=True, n=S, force=None):
    A = b.agent
    m = A.m
    eye = A.eye
    e = eye.ev
    assert b.filled == start
    sl = slice(start, start + n)
    t = b.t[:, sl]
    rows = b.rows
    c0 = b.carry
    before = b.next
    with T.autocast(DEV, m.cfg):
        # Sensor state uses periphery only. Positions later in this block cannot influence earlier reads.
        assert not m.record.fovea
        early, after = m.record.scan(b.p[:, sl], b.first[:, sl], b.record)
        b.record = after[:, -1].clone()
        p, v = M.context_noise((b.p[:, sl], b.v[:, sl]), 0.875, gen(seed))
        code = torch.full_like(t, M.shortcut_code(7, 3, 8))
        base = GR.physical_base(m.denoiser, p, v, early, code, b.cmd[:, sl])
        rr = torch.rand(t.shape, generator=gen(seed + 1), device=DEV, dtype=torch.float64)
        if start:
            b.update(b.t[:, :start])
        logs = []
        for j in range(n):
            i = start + j
            ij = t[:, j : j + 1]
            f = b.first[:, i]
            b.bp[:, i] = before.float() * (~f[:, None])
            b.carry = GR.reset_carry(b.carry, f)
            if j == n - 2:
                snap = b.carry
            angle = m.denoiser.time_angles(torch.zeros((), device=DEV), b.pos[:, i : i + 1]).unsqueeze(-3)
            feat = GR.take_windows(
                GR.current_tokens(
                    m.denoiser,
                    tuple(z[:, j : j + 1] for z in base),
                    m.belief.memory(b.bp[:, i : i + 1]),
                    e.rotary,
                    (angle.cos(), angle.sin()),
                ),
                e.windows,
            )
            if i == 0:
                # A dummy entry masked before attention. No first-state question or historical answer.
                b.update(ij)
                b.filled = 1
            ce = b.context(eye.read, rows, ij, True, j == n - 2)
            logits = eye(feat, ce)
            prob = (logits.float().sum(-1) / e.temperature).softmax(-1)
            if training:
                prob = 0.8 * prob + 0.2 / 49
            prob = torch.where(f[:, None], torch.full_like(prob, 1 / 49), prob)
            idx = (prob.double().cumsum(-1) < rr[:, j : j + 1]).sum(-1).clamp_max(48)
            if force is not None:
                idx = force[:, j]
            fix = e.centres[idx]
            b.fix[:, i] = fix
            b.look[:, i].scatter_(1, M.window(fix), 1.0)
            b.g[:, i] = m.perception.sharp(M.crop(b.frames[:, i], fix))
            ob = M.Percept(b.p[:, i], b.g[:, i], b.v[:, i], fix)
            b.sensor[:, i] = MM.sensory(m.belief, ob)
            b.obs[:, i] = torch.cat([ob.p.flatten(1), ob.g.flatten(1), F.one_hot(idx, 49), ob.v], -1)
            emb = b.sensor[:, i] + m.belief.record_in(after[:, j])
            tok = m.belief.tokens(
                emb[:, None], b.reward[:, i : i + 1], b.done[:, i : i + 1], b.act[:, i : i + 1]
            )
            bc = b.context(m.belief.read, rows, ij, True, j == n - 2)
            m.belief.store = bc
            y, b.carry = m.belief(tok, b.carry, backend="contiguous")
            m.belief.store = None
            before = y[:, 1]
            b.post[:, i] = y[:, 0]
            b.update(ij)
            b.filled = i + 1
            logs.append((idx, prob, before))
            if j == n - 2:
                shot = NS(feat=feat, carry=snap, eye=ce.weights, bread=bc.weights)
        b.next = before.clone()
        vals = []
        for ix in torch.arange(b.b * n, device=DEV).split(128):
            a, k = ix // n, start + ix % n
            val, _ = encode.project(
                m, b.p[a, k], b.g[a, k], b.v[a, k], b.fix[a, k], gen(seed + 39 + int(ix[0]))
            )
            vals.append(val)
        b.val[:, sl] = torch.cat(vals).unflatten(0, (b.b, n)).transpose(2, 3)
    look, prob, out = (torch.stack(z, 1) for z in zip(*logs))
    return NS(shot=shot, early=early, after=after, start=start, n=n, carry=c0, look=look, prob=prob, prior=out)


def chunk(b, n, start, ids):
    t = torch.arange(start - 8, start + n, device=DEV)[None].expand(len(ids), -1)
    ok = t >= 0
    ix = ids[:, None]
    q = t.clamp_min(0)
    z = dict(
        frames=b.frames[ix, q],
        action=b.act[ix, q],
        reward=b.reward[ix, q],
        terminated=b.done[ix, q],
        first=b.first[ix, q],
        fixation=b.fix[ix, q],
        prev_action=b.cmd[ix, q],
        position=b.pos[ix, q],
        ts=b.clock[ix, q],
        episode=b.life[ix, q],
        valid=ok,
    )
    for k, x in z.items():
        if k != "valid":
            fill = 1 if k == "fixation" else -1 if k == "prev_action" else 0
            z[k] = x.masked_fill((~ok).reshape(*t.shape, *([1] * (x.ndim - 2))), fill)
    return z, t


def branch(b, live, idx, record, seed, train):
    a = b.agent
    m = a.m
    s, n = live.start, live.n
    c, t = chunk(b, n, s, idx)
    prior = b.bp[idx[:, None], t[:, :9].clamp_min(0)].clone()
    prior.masked_fill_(~c["valid"][:, :9, None], 0)
    carry = M.carry_rows(live.carry, idx)
    with T.autocast(DEV, m.cfg):
        state = b.context(m.belief.read, idx, t[:, 8:], False, True)
        place = Spatial(b, idx, t.cpu().numpy(), c["fixation"])
    m.belief.store = state
    m.denoiser.place.run = lambda *args, **kw: place
    # Paired corruption even when the policies diverge.
    torch.manual_seed(seed)
    boot = np.zeros(len(idx), bool)
    if train and len(idx) >= 3:
        boot[seed % len(idx)] = True
    ticks = []

    def record_belief(module, args, y):
        if not ticks:
            ticks.append(y[0][:, 1::2].detach().float())

    hook = m.belief.register_forward_hook(record_belief)
    capture = []

    def output(module, args, y):
        if not capture:
            capture.append(tuple(z[:, 8:].detach().float() for z in y))

    h2 = m.denoiser.register_forward_hook(output)
    try:
        result = T.p1_losses(
            m, c, carry, prior, None, m.cfg, boot, 15625 + seed % 123, None, record, None, {}, None
        )
    finally:
        hook.remove()
        h2.remove()
        del m.denoiser.place.run
        m.belief.store = None
    errors = (ticks[0] - live.prior[idx].float()).square().mean().sqrt()
    with torch.no_grad(), T.autocast(DEV, m.cfg):
        x = ticks[0][:, :-1]
        feat = m.outcome.features(x, None)
        r = c["reward"][:, 9:]
        joint = m.outcome.reward_logp(feat, r) + F.logsigmoid(
            torch.where(c["terminated"][:, 9:], -1.0, 1.0) * m.outcome.cont_logit(feat, r).float()
        )
        q = t[:, 8:]
        tgt = b.p[idx[:, None], q]
        mse = (capture[0][0] - tgt).square().mean(-1)
        fine = (capture[0][1] - b.g[idx[:, None], q]).square().mean((-1, -2))
        w = state.weights
        allowed = state.mask

        def measure(u):
            return (w * u[..., None]).sum(2).mean((1, 2))

        snap = NS(
            rms=errors,
            coarse=mse,
            fine=fine,
            joint=joint,
            older=measure(state.elapsed > 8),
            newest=measure(state.elapsed == 5),
            mass=measure(allowed),
            correct=ticks[0],
            before=prior,
            reads=place.reads,
        )
    return result[0], snap, result[3]


def chosen(rows, times, x):
    return x[rows[:, None], times]


@torch.no_grad()
def teach(b, live, rows, seed, alternatives=4, flip=False, test_windows=None):
    """Counterfactual crops. The branch redoes belief, then the spatial request for its *own* updated prior."""
    a = b.agent
    m = a.m
    den = m.denoiser
    e = a.eye.ev
    t = live.start + live.n - 2
    assert t >= 8
    times = torch.arange(t - 8, t + 2, device=DEV).expand(len(rows), -1)
    data = lambda v: chosen(rows, times, v)
    ep = data(b.life)
    assert (ep == ep[:, :1]).all()
    fix = data(b.fix)
    pos = data(b.pos)
    cmd = data(b.cmd)
    sel = times[:, :8]
    raw = tuple(data(v) for v in [b.p, b.g, b.v])
    early = live.early[rows, -10:]
    now = live.after[rows, -2]
    stream = M.carry_rows(live.shot.carry, rows)
    with T.autocast(DEV, m.cfg):
        rng = gen(seed + 1)
        past = M.context_noise(tuple(v[:, :8] for v in raw), 0.875, rng)
        h = Spatial(b, rows, sel.cpu().numpy(), fix[:, :8])
        code = torch.full_like(cmd[:, :8], M.shortcut_code(7, 3, 8))
        cache = GC.prefix_cache(
            den,
            past,
            code,
            cmd[:, :8],
            (m.belief.memory(data(b.bp)[:, :8]), early[:, :8]),
            fix[:, :8],
            h,
            pos[:, :8],
        )
        windows = torch.rand((len(rows), 49), generator=rng, device=DEV).argsort(-1)[:, :alternatives]
        if test_windows is not None:
            assert windows.shape == test_windows.shape
            windows = test_windows
        if flip:
            windows = windows.flip(1)
        probe = e.centres[torch.randint(49, (len(rows),), generator=rng, device=DEV)]
        n = alternatives
        ii = rows.repeat_interleave(n)
        rep = lambda y: y.repeat_interleave(n, 0)
        f = e.centres[windows.flatten()]
        g = m.perception.sharp(M.crop(b.frames[ii, t], f))
        ob = M.Percept(b.p[ii, t], g, b.v[ii, t], f)
        em = m.belief.percept_embed(ob, rep(now))
        tok = m.belief.tokens(em[:, None], *(x[ii, t : t + 1] for x in (b.reward, b.done, b.act)))
        # Completed entries are independent of all proposed patches. Recompute the Mamba request using each patch.
        m.belief.store = b.context(m.belief.read, ii, times[:, 8:9].repeat_interleave(n, 0))
        y, _ = m.belief(tok, M.carry_rows(stream, torch.arange(len(ii), device=DEV) // n), backend="contiguous")
        m.belief.store = None
        bp = y[:, 1:2]
        feat = m.outcome.features(bp[:, 0], None)
        r = b.reward[ii, t + 1]
        joint = m.outcome.reward_logp(feat, r) + F.logsigmoid(
            torch.where(b.done[ii, t + 1], -1.0, 1.0) * m.outcome.cont_logit(feat, r).float()
        )
        noise = M.context_noise(tuple(v[:, 8:9] for v in raw), 0.875, rng)
        nowg = rep(noise[1] - 0.875 * raw[1][:, 8:9]) + 0.875 * g[:, None]
        prior = m.belief.memory(b.bp[ii, t : t + 1])
        pc = f[:, None]
        lvl = torch.full_like(prior[:, :, 0, 0], M.shortcut_code(7, 3, 8), dtype=torch.long)
        current = Spatial(b, ii, np.full((len(ii), 1), t), pc)
        cache = GC.subset_cache(cache, torch.arange(len(rows), device=DEV), rep)
        _, kv = den.step(
            (rep(noise[0]), nowg, rep(noise[2])),
            lvl,
            b.cmd[ii, t : t + 1],
            (prior, rep(early[:, 8:9])),
            pc,
            cache,
            place=current,
            pos=b.pos[ii, t : t + 1],
        )
        cache = den.commit(cache, kv)
        newfix = rep(probe)[:, None]
        next_mem = Spatial(b, ii, np.full((len(ii), 1), t + 1), newfix, bp)
        future = (
            rep(0.875 * raw[0][:, 9:] + 0.125 * torch.randn(raw[0][:, 9:].shape, generator=rng, device=DEV)),
            rep(torch.randn(raw[1][:, 9:].shape, generator=rng, device=DEV)),
            rep(0.875 * raw[2][:, 9:] + 0.125 * torch.randn(raw[2][:, 9:].shape, generator=rng, device=DEV)),
        )
        y = den.step(
            future,
            (lvl, torch.full_like(lvl, M.shortcut_code(0, 2, 8))),
            b.cmd[ii, t + 1 : t + 2],
            (m.belief.memory(bp), rep(early[:, 9:])),
            newfix,
            cache,
            place=next_mem,
            pos=b.pos[ii, t + 1 : t + 2],
        )[0][1]
        v = b.v[ii, t + 1]
        cells = M.window(newfix[:, 0])
        mean, scale = m.pixels(m.tsp.reconstruct(y[:, 0], v, cells), v, cells)
        goal = M.cell_pixels(M.crop(b.frames[ii, t + 1], newfix[:, 0]))
        visual = -M.pixel_nll(mean, scale, goal).mean((-1, -2))
    target = torch.stack([joint, visual], 1).view(-1, n, 2).float()
    return windows, target
