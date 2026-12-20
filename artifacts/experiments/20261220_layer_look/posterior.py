"""CPU branching at the observation token. Algebraic Mamba-3 SISO expansion, checked against sequential recurrence."""

import math, time, sys
from tape import torch, F, np, M, C, raw, sites, world, guard, RUN, D, CK, save
from mamba_ssm.modules.mamba3 import heavy_tail_activation


def pieces(c, inp):
    z, x, k, q, ddt, da, trap, rate = c.in_proj(inp).split(
        [
            c.d_inner,
            c.d_inner,
            c.d_state * c.num_bc_heads,
            c.d_state * c.num_bc_heads,
            c.nheads,
            c.nheads,
            c.nheads,
            c.num_rope_angles,
        ],
        dim=-1,
    )

    def norm(a, n, bias):
        a = a.unflatten(-1, (c.num_bc_heads, c.d_state)).float()
        a = a * torch.rsqrt(a.square().mean(-1, keepdim=True) + n.eps) * n.weight.float()
        return a.bfloat16().float().repeat_interleave(c.nheads // c.num_bc_heads, dim=2) + bias.squeeze(1)

    q, k = norm(q, c.C_norm, c.C_bias), norm(k, c.B_norm, c.B_bias)
    x = x.unflatten(-1, (c.nheads, c.headdim)).bfloat16().float()
    d = F.softplus(ddt.float() + c.dt_bias.float())
    decay = torch.clamp(-heavy_tail_activation(da.float()), max=-c.A_floor) * d
    mix = trap.bfloat16().float().sigmoid()
    rates = rate.bfloat16().float().tanh() * math.pi
    angle = rates.unsqueeze(2) * d[..., None]
    return z, x, k, q, d * mix, d * (1 - mix), decay, angle


def rotary(a, angle):
    n = 2 * angle.shape[-1]
    return torch.cat([M.rope(a[..., :n], angle), a[..., n:]], -1)


def project(c, ans, z, x):
    y = (ans + c.D[None, None, :, None] * x).flatten(-2)
    if c.is_outproj_norm:
        zg = y * F.silu(z.float())
        y = zg * torch.rsqrt(zg.square().mean(-1, keepdim=True) + c.norm.eps) * c.norm.weight.float()
    else:
        y = y * F.silu(z.float())
    return c.out_proj(y)


def alternative(c, main, branch, i, t):
    # t is the token that would have been consumed, so history ends at t-1.
    z, x, k, q, g, h, d, s = pieces(c, main)
    zz, xx, kk, qq, gg, hh, dd, ss = pieces(c, branch)
    ang = s.cumsum(1)
    aa = ang.remainder(2 * math.pi)
    alt = (ang[i, t - 1][:, None] + ss).remainder(2 * math.pi)
    q, k = rotary(q, aa), rotary(k, aa)
    qq, kk = rotary(qq, alt), rotary(kk, alt)
    # For key i the coefficient is g[i] + h[i+1] strictly after that key, g[i] on the diagonal.
    pref = d.cumsum(1)
    v = torch.arange(x.size(1))
    pair = pref.transpose(1, 2).unsqueeze(-1) - pref.transpose(1, 2).unsqueeze(-2)
    pair.masked_fill_(v[:, None] < v[None, :], -torch.inf)
    pair.exp_()
    shift = F.pad(h[:, 1:], (0, 0, 0, 1))
    den = g + shift
    tmp = pair.mul_(den.transpose(1, 2)[:, :, None])
    tmp.diagonal(dim1=-2, dim2=-1).copy_(g.transpose(1, 2))
    sim = q.transpose(1, 2) @ k.permute(0, 2, 3, 1)
    y = (sim.mul_(tmp) @ x.transpose(1, 2)).transpose(1, 2)
    del tmp, sim, pair
    # Decay up through the token preceding t. Split off the immediate predecessor's h coefficient.
    coeff = (
        (pref[i, t - 1][:, None] - pref[i])
        .masked_fill(v[None, :, None] >= t[:, None, None], -torch.inf)
        .exp()
    )
    weight = coeff * den[i]
    weight[torch.arange(len(i)), t - 1] = g[i, t - 1]
    corr = qq.transpose(1, 2) @ k[i].permute(0, 2, 3, 1)
    y2 = ((corr * weight.transpose(1, 2)[:, :, None]) @ x[i].transpose(1, 2)).transpose(1, 2)
    extra = hh * (qq * k[i, t - 1][:, None]).sum(-1)
    y2 = (y2 + x[i, t - 1][:, None] * extra[..., None]) * dd.exp()[..., None] + xx * (gg * (qq * kk).sum(-1))[
        ..., None
    ]
    return project(c, y, z, x), project(c, y2, zz, xx)


def recurrent(b, tok, cand, i, t):
    x, u = tok, cand
    for norm, mix in zip(b.norms, b.mixers):
        y, z = alternative(mix.core, norm(x), norm(u), i, t)
        x = x + y
        u = u + z
    return b.final_norm(x), b.final_norm(u)


def verify(b, tok, cand, i, t):
    from importlib import import_module

    step = import_module("artifacts.experiments.20261119_increment_localization.localize").mamba3_cpu
    # Check one randomly changed percept, both a long and a short prefix, including all layers.
    errs = []
    for n in (18, tok.shape[1] - 2):
        cur = tok[:2, : n + 1]
        change = cand[:2, :3]
        ids = torch.arange(2)
        when = torch.full((2,), n)
        repeated = torch.cat((cur[:, None, :n].expand(-1, 3, -1, -1), change[:, :, None]), 2).flatten(0, 1)
        x = repeated
        for norm, mix in zip(b.norms, b.mixers):
            y, _ = step(mix, norm(x), mix.initial(len(x), "cpu"))
            x = x + y
        truth = b.final_norm(x)[:, -1].view(2, 3, -1)
        _, out = recurrent(b, cur, change, ids, when)
        err = float((truth - out).square().mean().sqrt())
        print("cpu reference", n, err, flush=True)
        assert err < 0.005
        errs.append(err)
        corrupt = cur.clone()
        corrupt[:, n:] = torch.randn_like(cur[:, n:])
        _, ref = recurrent(b, corrupt, change, ids, when)
        torch.testing.assert_close(ref, out, atol=0, rtol=0)
    return errs


@torch.no_grad()
def collect(smoke, degraded=False):
    torch.set_num_threads(1)
    m, _ = world()
    b = m.belief
    eps = D.load_split(m.cfg)["dev"]
    off = D.frame_offsets(eps)
    tape = np.load(CK.parent / "s1/results.samples.npz")["gaze_history"]
    rows = sites("dev")
    fix = raw("dev", "fix")
    prior = raw("dev", "pre")
    post = raw("dev", "post")
    tag = ""
    if degraded:
        mask = rows[:, 2] & 1 != 0
        rows, prior, post, fix = rows[mask], prior[mask], post[mask], fix[mask]
        assert len(rows) == 1009
        tag = "blur_"
    episodes = sorted(np.unique(rows[:, 0]), key=lambda e: rows[rows[:, 0] == e, 1].max())
    n = len(rows)
    records = [(np.flatnonzero(rows[:, 0] == e), int(rows[rows[:, 0] == e, 1].max())) for e in episodes]
    if smoke:
        groups = [0, len(episodes) - 5]
    else:
        groups = range(0, len(episodes), 5)
    err = []
    when = time.monotonic()
    if not smoke:
        data = np.lib.format.open_memmap(
            RUN / (tag + "corrected.npy"), mode="w+", shape=(n, 49, 256), dtype="f2"
        )
        detail = np.lib.format.open_memmap(
            RUN / (tag + "sharp.npy"), mode="w+", shape=(n, 49, 9, 64), dtype="f2"
        )
    for lo in groups:
        if lo % 50 == 0 or smoke:
            guard()
        ids = episodes[lo : lo + 5]
        pack = records[lo : lo + 5]
        width = max(v[1] for v in pack) + 1
        rec = [
            [(e, i + 1, t, *tape[off[e] + t]) if t <= eps[e].T else None for t in range(width)]
            for i, e in enumerate(ids)
        ]
        d = D.gather(eps, rec)
        ids0 = torch.tensor(np.concatenate([r for r, t in pack]))
        i = torch.tensor(np.concatenate([np.full(len(r), i) for i, (r, t) in enumerate(pack)])).long()
        t = torch.tensor(rows[ids0.numpy(), 1])
        current = C.CENTRES
        inp = torch.tensor(d["frames"])
        f = torch.tensor(d["fixation"])
        assert np.array_equal(f[i, t].numpy(), fix[ids0.numpy()])
        obs = m.perception(inp, f)
        s = m.record.zero(len(ids))
        rec = []
        for j in range(0, width, 16):
            sl = slice(j, j + 16)
            _, after = m.record.scan(obs.p[:, sl], torch.tensor(d["first"][:, sl]), s)
            rec.append(b.record_in(after))
            s = after[:, -1].clone()
            del after
        record = torch.cat(rec, 1)

        def sensory(o):
            loc = M.window(o.fix)
            fused = b.spatial_fusion(o, loc)
            canvas = fused.new_zeros(*fused.shape[:-2], 81, fused.shape[-1]).scatter(
                -2, loc[..., None].expand_as(fused), fused
            )
            mask = o.g.new_zeros(*o.g.shape[:-2], 81).scatter(-1, loc, 1.0)
            return b.percept_in(torch.cat([o.p.flatten(-2), canvas.flatten(-2), mask, o.v], -1))

        tok = b.tokens(
            sensory(obs) + record, *[torch.from_numpy(d[k]) for k in ("reward", "terminated", "action")]
        )
        cells = current[None].expand(len(i), -1, -1)
        expand = lambda x: x[i, t][:, None].expand(-1, 49, *x.shape[2:])
        raw_rgb = M.crop(expand(inp).flatten(0, 1), cells.flatten(0, 1))
        if degraded:
            # Identical degradation to the Dec 17 active-recollection control.
            cells0 = M.cell_pixels(raw_rgb).reshape(-1, 7, 7, 3).permute(0, 3, 1, 2).float()
            low = F.adaptive_avg_pool2d(cells0, m.perception.acuity).round()
            up = (
                F.interpolate(low, (7, 7), mode="bilinear", align_corners=False)
                .round()
                .byte()
                .permute(0, 2, 3, 1)
            )
            raw_rgb = up.reshape(-1, 3, 3, 7, 7, 3).transpose(2, 3).reshape(-1, 21, 21, 3)
        sharp = m.perception.sharp(raw_rgb).reshape(len(i), 49, 9, 64)
        z = sensory(M.Percept(expand(obs.p), sharp, expand(obs.v), cells)) + record[i, t][:, None]
        cand = b.tokens(
            z,
            expand(torch.tensor(d["reward"])),
            expand(torch.tensor(d["terminated"])),
            torch.zeros((len(i), 49), dtype=torch.long),
        )[:, ::2]
        if smoke:
            verify(b, tok, cand, i, t)
        h, p = recurrent(b, tok, cand, i, 2 * t)
        ix = (f[i, t, 0] - 1) * 7 + f[i, t, 1] - 1
        back = p[torch.arange(len(i)), ix]
        delta = torch.stack(
            [
                back - h[i, 2 * t],
                back - torch.tensor(post[ids0.numpy()]),
                h[i, 2 * t - 1] - torch.tensor(prior[ids0.numpy()]),
            ]
        )
        errors = delta.square().mean(-1).sqrt().T
        err.append(errors.numpy())
        if not smoke:
            data[ids0.numpy()] = p.half().numpy()
            detail[ids0.numpy()] = sharp.half().numpy()
        if lo % 50 == 0 or smoke:
            print(
                "replayed", lo, len(ids), width, errors.mean(0), round(time.monotonic() - when, 2), flush=True
            )
    values = np.concatenate(err)
    print("errors", np.mean(values, 0), np.max(values, 0), flush=True)
    if not smoke:
        assert len(values) == n and np.isfinite(values).all()
        data.flush()
        detail.flush()
        save(
            tag + "posterior",
            dict(
                n=n,
                rms=np.mean(values, 0).tolist(),
                maxima=values.max(0).tolist(),
                q99=np.quantile(values, 0.99, axis=0).tolist(),
                seconds=time.monotonic() - when,
            ),
        )


if __name__ == "__main__":
    collect("smoke" in sys.argv, "degraded" in sys.argv)
