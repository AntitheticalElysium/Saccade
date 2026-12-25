"""Final on-policy evaluation with secondary fixed-tape perturbations. Evaluation-only diagnostics."""

from access import Agent, Bank, S, DEV, RUN, torch, np, gen, gpu_check, M, F, T
from pilot import clock, prepare
from live import acquire, branch, teach
import sys, gc


def rotate(s):
    # Move only the added score among the eligible old entries of each request.
    n = s.mask.size(-1)
    ok = s.mask & (s.elapsed > 8)
    idx = torch.arange(n, device=DEV).expand_as(ok)
    order = (idx + n * (~ok).long()).argsort(-1)
    count = ok.sum(-1, keepdim=True).clamp_min(1)
    moved = order.gather(-1, (ok.long().cumsum(-1) - 1 + count // 2) % count)
    perm = torch.where(ok, moved, idx)
    assert torch.equal(ok, ok.gather(-1, perm))
    return s.cue.gather(2, perm[..., None].expand_as(s.cue))


def stats(b, ctx, t):
    # Actual attention weights including null mass. Each request is measured before and after cue ablation.
    command = b.cmd.gather(1, t)
    active = (command >= 0) & ctx.mask.any(2)
    matched = b.cmd[:, None, : ctx.mask.shape[-1]] == command[:, :, None]
    old = ctx.elapsed > 8
    other = b.life[:, None, : ctx.mask.shape[-1]] < b.life.gather(1, t)[:, :, None]
    select = lambda x: (ctx.weights * x[..., None]).sum(2)
    fields = [select(x) for x in (ctx.mask, matched, old, other)]
    chance = (matched & ctx.mask).sum(2) / ctx.mask.sum(2).clamp_min(1)
    fields.append(chance[..., None].expand_as(fields[0]))
    return torch.stack(fields, -1).masked_fill(~active[..., None, None], 0.0).sum(1), active.sum(1)


def likelihood(m, y, r, d):
    feat = m.outcome.features(y, None)
    return m.outcome.reward_logp(feat, r) + F.logsigmoid(
        torch.where(d, -1.0, 1.0) * m.outcome.cont_logit(feat, r).float()
    )


def replay_read(b, l):
    agent = b.agent
    sl = slice(l.start, l.start + l.n)
    t = b.t[:, sl]
    m = agent.m
    net = m.belief
    r = b.rows
    with T.autocast(DEV, m.cfg):
        ctx = b.context(net.read, r, t, False, True)
        obs = M.Percept(b.p[:, sl], b.g[:, sl], b.v[:, sl], b.fix[:, sl])
        x = net.tokens(net.percept_embed(obs, l.after), b.reward[:, sl], b.done[:, sl], b.act[:, sl])
        seq = b.first[:, sl].long().cumsum(1).repeat_interleave(2, 1)
        ans = []
        rep = []
        original = ctx.cue
        att = []
        for i, z in enumerate((original, original * 0, rotate(ctx), original * 0)):
            if i == 3:
                ctx.mask = torch.zeros_like(ctx.mask)
            ctx.cue = z
            net.store = ctx
            yy, _ = net(x, l.carry, seq)
            att.append(stats(b, ctx, t))
            rep.append(yy[:, 1::2].float())
            ans.append(likelihood(m, yy[:, 1:-1:2], b.reward[:, sl][:, 1:], b.done[:, sl][:, 1:]))
        net.store = None
        if agent.arm == "absent":
            assert torch.equal(rep[0], rep[1]) and torch.equal(rep[0], rep[2])
        return (
            torch.stack(ans, 2),
            torch.stack([(rep[0] - v).square().mean(-1) for v in rep[1:]], -1),
            torch.stack([a for a, _ in att], 1),
            att[0][1],
        )


def eye_test(b, l, seed, probe, original=None):
    a = b.agent
    net = a.eye
    m = a.m
    e = net.ev
    t = l.start + l.n - 2
    now = b.t[:, t : t + 1]
    with T.autocast(DEV, m.cfg):
        ctx = original if original is not None else b.context(net.read, b.rows, now, False, True)
        output = []
        att = []
        for z in (ctx.cue, ctx.cue * 0, rotate(ctx)):
            ctx.cue = z
            raw = net(l.shot.feat, ctx)
            att.append(stats(b, ctx, now))
            output.append((raw.float().sum(-1) / e.temperature).softmax(-1))
        output.append(GR_plain(e, l.shot.feat))
    # Same random number used for the actual decision in acquire.
    u = torch.rand((b.b, l.n), device=DEV, generator=gen(seed + 1), dtype=torch.float64)[:, -2:-1]
    active = l.prob[:, -2]
    active = torch.where(b.first[:, t, None], output[0], active)
    u0 = (output[0] - active).abs().amax(1)
    choices = [(z.double().cumsum(-1) < u).sum(1).clamp_max(48) for z in [active, *output[1:]]]
    result = {
        "eye_att": torch.stack([a for a, _ in att], 1),
        "eye_valid": att[0][1],
        "eye_tv": torch.stack([0.5 * (output[0] - q).abs().sum(-1) for q in output[1:]], 1),
        "eye_top": torch.stack([output[0].argmax(-1) != q.argmax(-1) for q in output[1:]], 1),
        "eye_error": u0,
    }
    if a.arm == "absent":
        assert torch.equal(output[0], output[1]) and torch.equal(output[0], output[2])
    if not probe:
        return result
    alt = torch.cat([torch.stack(choices[:3], 1), torch.floor(49 * u).long()], 1)
    ok = b.life[:, t - 8] == b.life[:, t + 1]
    rows = b.rows[ok]
    assert torch.equal(alt[rows, 0], l.look[rows, -2])
    credit = torch.full((b.b, 4, 2), torch.nan, device=DEV)
    for j in rows.split(4):
        if len(j):
            win, values = teach(b, l, j, seed + 3000, 4, test_windows=alt[j])
            assert torch.isfinite(values).all()
            credit[j] = values
    result.update(credit=credit, choices=alt)
    return result


def GR_plain(e, feat):
    with torch.autocast("cuda", enabled=False):
        raw = e.head((feat.half().float() - e.mean) / e.std)
        return (raw.sum(-1) / e.temperature).softmax(-1)


@torch.no_grad()
def score(a, ws, stepseed, steps, smoke):
    b = Bank(a, list(map(int, ws)), steps * S)
    m = a.m
    prev = m.record.zero(b.b, DEV)
    result = []
    physical_checks = []
    eyes = []
    labels = []
    for j in range(steps):
        seed = stepseed + j * 500
        l = acquire(b, j * S, seed, training=False)
        probe = j % 4 == 3 or (smoke and j == steps - 1)
        per_frame = []
        original = M.shortcut_loss

        def record_flow(*args, **kwargs):
            assert not args[8].any()
            loss = original(*args, **kwargs)
            per_frame.append(loss[:, 8:].clone())
            return loss

        M.shortcut_loss = record_flow
        try:
            on, base, updated = branch(b, l, b.rows, prev, seed + 100, False)
        finally:
            M.shortcut_loss = original
        assert len(per_frame) == 1
        torch.testing.assert_close(per_frame[0].mean(), on["g1"])
        # Compare the same sampled scene and noise, replaying the history with the selected spatial switch.
        if probe:
            chunks = [base.coarse]
            for name in ["physical", "rotate"]:
                a.disable = {name}
                _, z, _ = branch(b, l, b.rows, prev, seed + 100, False)
                chunks.append(z.coarse)
            a.disable = set()
            if a.arm == "absent":
                assert all(torch.equal(chunks[0], v) for v in chunks[1:])
            physical_checks.append(torch.stack(chunks, 2))
        prev = updated
        with T.autocast(DEV, m.cfg):
            y = likelihood(
                m,
                b.bp[:, j * S : (j + 1) * S],
                b.reward[:, j * S : (j + 1) * S],
                b.done[:, j * S : (j + 1) * S],
            )
        read, rel, batt, bvalid = replay_read(b, l)
        tests = eye_test(b, l, seed, probe)
        if probe:
            labels.append((tests.pop("credit"), tests.pop("choices")))
        eyes.append(tests)
        result.append(
            dict(
                flow=per_frame[0],
                coarse=base.coarse,
                fine=base.fine,
                joint=y,
                belief=read,
                belief_drift=rel,
                belief_att=batt[:, None],
                belief_valid=bvalid[:, None],
                choice=l.look,
                prob=l.prob,
                drift=base.rms.expand(b.b, 1),
                mass=base.mass[:, None],
                older=base.older[:, None],
                latest=base.newest[:, None],
            )
        )
        assert float(base.rms) < 0.06
        if j % 8 == 7:
            gpu_check()
    pack = {k: torch.cat([v[k] for v in result], 1).cpu().numpy() for k in result[0]}
    pack.update({k: torch.stack([v[k] for v in eyes], 1).cpu().numpy() for k in eyes[0]})
    pack.update(
        physical=torch.cat(physical_checks, 1).cpu().numpy(),
        credit=torch.stack([v[0] for v in labels], 1).cpu().numpy(),
        options=torch.stack([v[1] for v in labels], 1).cpu().numpy(),
        worlds=np.array(ws),
    )
    n = steps * S
    for k, v in [("first", b.first), ("reward", b.reward), ("done", b.done), ("life", b.life)]:
        pack[k] = v.cpu().numpy()
    r = np.stack([(x.d["gap"][:n] > 8) & x.d["archived"][:n] & x.z["anchor"][:n, None] for x in b.x])
    pack["returns"] = r
    pack["changes"] = np.stack([x.truth["witness"][:n] for x in b.x]) & r
    pack["onset"] = np.stack([(x.z["sleeping"][:n] & ~np.r_[False, x.z["sleeping"][: n - 1]]) for x in b.x])
    return pack


def run(name, smoke):
    prepare()
    a = Agent(name)
    ck = torch.load(RUN / f"fit_{name}.pt", map_location="cpu", weights_only=False, mmap=True)
    assert ck["next"] == 9
    a.restore(ck, False)
    a.check = smoke
    a.m.eval()
    a.h.eval()
    a.eye.eval()
    t0 = clock()
    rows = []
    for j, ws in enumerate(np.arange(576, 672).reshape(-1, 8)):
        gpu_check()
        path = RUN / f"{name}_test{j}.npz"
        if smoke or not path.exists():
            v = score(a, ws, 81449 + j * 50000, 2 if smoke else 16, smoke)
            print(
                name,
                j,
                round(clock() - t0, 2),
                round(torch.cuda.max_memory_allocated() / 2**30, 3),
                "eye",
                v["eye_error"].max(),
                "repeat",
                v["drift"].max(),
                flush=True,
            )
            if smoke:
                return
            temp = path.with_suffix(".part.npz")
            np.savez_compressed(temp, **v)
            temp.replace(path)
        rows.append(path)
    print("done", name, round(clock() - t0, 2), len(rows), flush=True)


if __name__ == "__main__":
    for arm in sys.argv[1:]:
        run("copy" if arm == "smoke" else arm, arm == "smoke")
        gc.collect()
        torch.cuda.empty_cache()
