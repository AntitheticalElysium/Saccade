"""Generate factual AP1 prefixes, stream-compatible physical features, and full-choice counterfactual labels."""

from .core import (
    M,
    T,
    GC,
    GR,
    DEV,
    LAST,
    R,
    W,
    C,
    torch,
    D,
    np,
    log,
    guard,
    save,
    cat,
    exists,
    coeff,
    mod,
    load,
    world,
    peak,
    sys,
    time,
)
import torch.nn.functional as F

actor = mod(LAST + "motor")
capture = mod(LAST + "capture")


def frame_batch(src, games, length):
    eps, off, tape, st, exo = src
    rec = [
        [(e, i + 1, t, *tape[off[e] + t]) if t <= eps[e].T else None for t in range(length)]
        for i, e in enumerate(games)
    ]
    return T.tensors(D.gather(eps, rec, sensor=frame_batch.sensor), DEV)


def prepare(m, cfg, d, seed, paired_noise=False, degrade=None, grouped=1):
    den = m.denoiser
    b = m.belief
    mem = den.place
    n, L = d["ts"].shape
    obs = m.perception(d["frames"], d["fixation"])
    if degrade is not None:
        i, t = degrade
        obs.g[i, t] = m.perception.sharp(
            blur(M.crop(d["frames"][i, t], d["fixation"][i, t]), m.perception.acuity)
        )
    if paired_noise:
        # Full lifetimes in the hidden-rule study. Stream the record calculation, preserving exact state.
        st_rec = m.record.zero(n, DEV)
        ri = torch.empty((n, L, *st_rec.shape[1:]), device=DEV)
        embeddings = []
        for q in range(0, L, 64):
            piece = slice(q, q + 64)
            rr, rs = m.record.scan(obs.p[:, piece], d["first"][:, piece], st_rec)
            ri[:, piece] = rr
            small = M.Percept(*(v[:, piece] for v in obs.parts()), obs.fix[:, piece])
            embeddings.append(b.percept_embed(small, rs))
            st_rec = rs[:, -1].clone()
            del rs, rr
        embed = torch.cat(embeddings, 1)
        rs = None
    else:
        ri, rs = m.record.scan(obs.p, d["first"], m.record.zero(n, DEV))
        embed = b.percept_embed(obs, rs)
    tokens = b.tokens(embed, *(d[k] for k in ("reward", "terminated", "action")))
    y, _ = b(tokens, b.initial(n, DEV))
    prev = torch.cat([torch.zeros_like(y[:, :1]), y[:, 1::2][:, :-1]], 1)
    bm = b.memory(prev)
    tc = cfg["edm"]["shortcut"]["context_signal"]
    gen = torch.Generator(device=DEV).manual_seed(seed)
    rate = tc / den.k_max
    eps = tuple(
        (1 - rate)
        * torch.randn((grouped, *z.shape[1:]) if paired_noise else z.shape, device=DEV, generator=gen).repeat(
            (n // grouped if paired_noise else 1), *([1] * (z.ndim - 1))
        )
        for z in obs.parts()
    )
    noise = tuple(a + rate * v for a, v in zip(eps, obs.parts()))
    code = torch.full_like(d["ts"], M.shortcut_code(tc, den.k_max.bit_length() - 1, den.k_max))
    st = mem.empty(n, 8, DEV)
    keep = []
    for left in range(0, L, 64):
        ix = torch.arange(left - 8, min(left + 64, L), device=DEV)
        it = ix.clamp_min(0)
        fix, uid, ok, pos, clock, act = [
            d[k][:, it] for k in ("fixation", "episode", "valid", "position", "ts", "prev_action")
        ]
        ok = ok & (ix >= 0)[None]
        run = mem.run(st, pos, clock, fix, uid, ok, 8)
        z = tuple(v[:, it] for v in noise)
        den(z, code[:, it], act, (bm[:, it], ri[:, it]), fix, uid, ok, run, pos=pos)
        keep.append([run.reads[j][:, 8:].clone() for j in range(4)])
        st = run.next_state()
        del run
    reads = {j: torch.cat(v, 1) for j, v in enumerate(zip(*keep))}
    return obs, ri, rs, tokens, y, prev, bm, code, noise, eps, reads


def before(model, tokens, ix, t):
    b = model.belief
    L = tokens.size(1)
    col = torch.arange(L, device=DEV)[None] + (t * 2 - L)[:, None]
    x = tokens[ix[:, None], col.clamp_min(0)]
    seq = (col >= 0).long()
    out, state = b(x, b.initial(len(t), DEV), seq)
    return out[:, -1], state


def blur(px, dim):
    a = M.cell_pixels(px).reshape(-1, 7, 7, 3).permute(0, 3, 1, 2).float()
    coarse = F.adaptive_avg_pool2d(a, dim).round()
    x = F.interpolate(coarse, (7, 7), mode="bilinear", align_corners=False).round().byte().permute(0, 2, 3, 1)
    return x.reshape(-1, 3, 3, 7, 7, 3).transpose(2, 3).reshape(-1, 21, 21, 3)


def eval_motor(heads, y, p, g, v, fix, rec, past, a):
    z = dict(b=y.half(), p=p.half(), g=g.half(), v=v.half(), fix=fix.half(), rec=rec.half(), past=past)
    take = torch.arange(len(y), device=DEV)
    logp = torch.stack([net(z, take)[0][:, 0].log_softmax(-1) for net in heads])
    lu = logp.logsumexp(0) - np.log(len(heads))
    return lu.gather(1, a[:, None])[:, 0], lu.argmax(1), lu


def likelihood(model, y, r, term):
    f = model.outcome.features(y, None)
    o = model.outcome.reward_logp(f, r)
    c = model.outcome.cont_logit(f, r).float()
    return o, F.logsigmoid(torch.where(term, -c, c))


def phys(den, noise, code, act, mem, cache, place, pos, fix):
    h = []
    hooks = []
    for blk in den.blocks[1::2]:
        hooks.append(blk.register_forward_hook(lambda m, x, v: h.append(v[0][:, 0, : M.N])))
    try:
        den.step(noise, code, act, mem, fix, cache, place=place, pos=pos)
    finally:
        for x in hooks:
            x.remove()
    assert len(h) == 4
    return torch.stack([den.final_norm(x) for x in h], 1)


def eye_inputs(m, eye, c, d, i, t, check):
    obs, ri, rs, tokens, y, prev, bm, code, noise, eps, reads = c
    den = m.denoiser
    past = t[:, None] + torch.arange(-8, 0, device=DEV)[None]

    def past_view(x):
        return x[i[:, None], past]

    def now(x):
        return x[i, t, None]

    def current_bank(fix):
        return GC.take_reads(den.place, reads, i, t, lambda v: v, fix)

    len(t)
    ctx = GC.prefix_cache(
        den,
        tuple(past_view(v) for v in noise),
        past_view(code),
        past_view(d["prev_action"]),
        (past_view(bm), past_view(ri)),
        past_view(obs.fix),
        M.PlaceReads(den.place, {s: past_view(v) for s, v in reads.items()}),
        past_view(d["position"]),
    )
    pos = now(d["position"])
    z = (now(noise[0]), now(eps[1]), now(noise[2]))
    act = now(d["prev_action"])
    m0 = (now(bm), now(ri))
    ts = now(code)
    adj = den.time_angles(pos.new_zeros((), dtype=torch.float), pos).unsqueeze(-3)
    original = GR.current_tokens(
        den, GR.physical_base(den, z[0], z[2], m0[1], ts, act), m0[0], eye.rotary, (adj.cos(), adj.sin())
    )
    f0 = torch.ones_like(pos)
    phase = den.place.location.phase(pos)
    null = M.PlaceReads(
        den.place,
        {
            s: den.place.tokens(den.place.feature(s, phase) @ store.W2_0.T, f0)
            for s, store in enumerate(den.place.stores)
        },
    )
    local = phys(den, z, ts, act, m0, ctx, null, pos, f0)
    full = phys(den, z, ts, act, m0, ctx, current_bank(f0), pos, f0)
    if check:
        f1 = now(obs.fix)
        changed = phys(den, (z[0], now(noise[1]), z[2]), ts, act, m0, ctx, current_bank(f1), pos, f1)
        torch.testing.assert_close(changed, full, atol=0, rtol=0)
        comp = phys(den, z, ts, act, m0, den.new_cache(), None, pos, f0)
        torch.testing.assert_close(comp[:, -1], original, rtol=0.001, atol=0.00012)
    return original, local, full, ctx, z, m0


def branch(m, cfg, c, d, heads, ix, t, carry, look, sharp=True, delayed=True):
    obs, ri, rs, tokens, y, prev, bm, code, noise, eps, reads = c
    width = look.shape[1]
    i = ix.repeat_interleave(width)
    j = t.repeat_interleave(width)
    fix = C.CENTRES.to(DEV)[look.flatten()]
    raw = M.crop(d["frames"][i, j], fix)
    if not sharp:
        raw = blur(raw, m.perception.acuity)
    g = m.perception.sharp(raw)
    ob = M.Percept(obs.p[i, j], g, obs.v[i, j], fix)
    b = m.belief
    tok = b.tokens(
        b.percept_embed(ob, rs[i, j])[:, None],
        *(d[k][i, j, None] for k in ("reward", "terminated", "action")),
    )
    who = torch.arange(len(t), device=DEV).repeat_interleave(width)
    state = M.carry_rows(carry, who)
    h, carry_after = b(tok, state)
    if delayed:
        future = j[:, None] * 2 + torch.arange(2, 16 * 2, device=DEV)[None]
        tail, _ = b(tokens[i[:, None], future.clamp_max(tokens.shape[1] - 1)], carry_after)
        h = torch.cat([h, tail], 1)
    r = j[:, None] + torch.arange(h.size(1) // 2, device=DEV)[None] + 1
    now, died = (d[k][i[:, None], r.clamp_max(obs.p.size(1) - 1)] for k in ("reward", "terminated"))
    pay, cont = likelihood(m, h[:, 1::2], now, died)
    pay0, cont0 = likelihood(m, h[:, 1], now[:, 0], died[:, 0])
    pay[:, 0] = pay0
    cont[:, 0] = cont0
    good = (r < obs.p.size(1)) & d["valid"][i[:, None], r.clamp_max(obs.p.size(1) - 1)]
    both = torch.where(good, pay + cont, torch.nan)
    motor = eval_motor(
        heads,
        h[:, 0],
        ob.p,
        g,
        ob.v,
        fix,
        b.record_in[0](rs[i, j]),
        d["prev_action"][i[:, None], j[:, None] - torch.arange(7, -1, -1, device=DEV)],
        d["action"][i, j],
    )
    out = dict(
        outcome=pay[:, 0],
        continuation=cont[:, 0],
        multi=both,
        motor=motor[0],
        chosen=motor[1].to(torch.int8),
        prob=motor[2],
        corr=h[:, 0].half(),
    )
    if sharp and delayed and hasattr(branch, "other"):
        audit = eval_motor(
            branch.other,
            h[:, 0],
            ob.p,
            g,
            ob.v,
            fix,
            b.record_in[0](rs[i, j]),
            d["prev_action"][i[:, None], j[:, None] - torch.arange(7, -1, -1, device=DEV)],
            d["action"][i, j],
        )
        out["judge"] = audit[0]
        out["judge_mode"] = audit[1].to(torch.int8)
        for jump in (1, 4, 8):
            next_j = j + jump
            a = d["action"][i, next_j]
            later = eval_motor(
                heads,
                h[:, 2 * jump],
                obs.p[i, next_j],
                obs.g[i, next_j],
                obs.v[i, next_j],
                obs.fix[i, next_j],
                b.record_in[0](rs[i, next_j]),
                d["prev_action"][i[:, None], next_j[:, None] - torch.arange(7, -1, -1, device=DEV)],
                a,
            )
            out["delay" + str(jump)] = torch.where(d["valid"][i, next_j + 1], later[0], torch.nan)
    return {k: v.reshape(len(ix), width, *v.shape[1:]) for k, v in out.items()}


def visual(m, cfg, c, d, i, t, carry, look, ctx, z, mem, probe, seed):
    obs, ri, rs, *_ = c
    reads = c[-1]

    def spread(v):
        return v.repeat_interleave(look.shape[1], 0)

    def bank(t):
        return lambda w: GC.take_reads(m.denoiser.place, reads, i, t, spread, w)

    # The carry and cache were already indexed by site; repeated episode lanes
    # at different times must remain distinct throughout the native scorer.
    def cut(x):
        return x[i[:, None], t[:, None] + torch.arange(2, device=DEV)]

    site = torch.arange(len(t), device=DEV)
    short = M.Percept(*(cut(v) for v in obs.parts()), cut(obs.fix))
    side = {k: cut(v) for k, v in d.items()}
    return GC.scores(
        m,
        cfg,
        short,
        side,
        cut(ri),
        cut(rs),
        site,
        site * 0,
        look,
        probe,
        seed,
        z,
        mem,
        ctx,
        carry,
        bank(t),
        bank(t + 1),
    )


def examples(m, cfg, eye, heads, c, d, ix, t, seed, verify, evaluation):
    obs, ri, rs, tokens, y, pred, bm, code, noise, eps, reads = c
    prev, state = before(m, tokens, ix, t)
    err = (prev - pred[ix, t]).abs().max().item()
    perr = (prev - pred[ix, t]).square().mean(-1).sqrt()
    assert perr.max() < 0.03, (err, perr.max())
    single, context, full, ctx, z, mem = eye_inputs(m, eye, c, d, ix, t, verify)
    q = GR.take_windows(single, eye.windows)
    probs = GR.probabilities(eye.head, q, eye.mean, eye.std, eye.temperature, 1.0)
    output = dict(
        current=single.half(),
        history=context.half(),
        full=full.half(),
        published=probs,
        pre=prev.half(),
        post=y[ix, 2 * t].half(),
        fix=obs.fix[ix, t].short(),
    )
    n = len(ix)
    order = torch.arange(49, device=DEV)[None].expand(n, -1)
    target = torch.randint(49, (2, n), device=DEV, generator=torch.Generator(device=DEV).manual_seed(seed))
    vals = []
    for w in order.split(8, 1):
        v = branch(m, cfg, c, d, heads, ix, t, state, w)
        label = visual(m, cfg, c, d, ix, t, state, w, ctx, z, mem, target[0], seed + 1)
        diff = ((v["outcome"] + v["continuation"]) - label[:, :, 0]).abs().max().item()
        assert diff < 0.0002, diff
        v["visual"] = label[:, :, 1]
        if evaluation:
            v["second"] = visual(m, cfg, c, d, ix, t, state, w, ctx, z, mem, target[1], seed + 2)[:, :, 1]
            bl = branch(m, cfg, c, d, heads, ix, t, state, w, False, False)
            for k in ("motor", "outcome", "continuation", "chosen"):
                v["blur_" + k] = bl[k]
        if verify:
            rev = visual(m, cfg, c, d, ix, t, state, w.flip(1), ctx, z, mem, target[0], seed + 1)
            torch.testing.assert_close(label, rev.flip(1), atol=0.003, rtol=0.001)
        vals.append(v)
    output.update({k: torch.cat([v[k] for v in vals], 1) for k in vals[0]})
    current = (obs.fix[ix, t, 0] - 1) * 7 + obs.fix[ix, t, 1] - 1
    actual = output.pop("corr")[torch.arange(n), current]
    realized = (actual.float() - y[ix, 2 * t]).abs().max().item()
    ferr = (actual.float() - y[ix, 2 * t]).square().mean(-1).sqrt()
    if ferr.max() >= 0.015 or perr.max() >= 0.015 or verify:
        # Check the strength of the discrepancies using the actual crop, exact prefix state
        # under the same segmentation and the consumer probabilities against the full scan.
        sel = torch.arange(n, device=DEV)
        ftok = tokens[ix[:, None], t[:, None] * 2 + torch.arange(2, device=DEV)]
        ref, _ = m.belief(ftok, state)
        rms = (ref[:, 0] - actual.float()).square().mean(1).sqrt()
        base = eval_motor(
            heads,
            y[ix, t * 2],
            obs.p[ix, t],
            obs.g[ix, t],
            obs.v[ix, t],
            obs.fix[ix, t],
            m.belief.record_in[0](rs[ix, t]),
            d["prev_action"][ix[:, None], t[:, None] - torch.arange(7, -1, -1, device=DEV)],
            d["action"][ix, t],
        )
        tv = (base[2].exp() - output["prob"][sel, current].exp()).abs().sum(1) / 2
        log("sensitivity", seed, float(perr.max()), float(ferr.max()), float(rms.max()), float(tv.max()))
        # Re-encode the factual crop exactly as the intervention does, including the
        # grouping of 8 and the singleton last group. Reusing precomputed tokens
        # changes the numerical batch and is a separate sensitivity measurement.
        factual = []
        for w in order.split(8, 1):
            direct = branch(m, cfg, c, d, heads, ix, t, state, current[:, None].expand_as(w), True, False)
            factual.append(direct["corr"])
        rep = torch.cat(factual, 1)[sel, current]
        rms_replay = (rep.float() - actual.float()).square().mean(-1).sqrt()
        log("grouped replay", seed, float(rms_replay.max()))
        assert rms_replay.max() < 0.003 and tv.max() < 0.02
    assert ferr.max() < 0.03, (realized, ferr.max())
    output["errs"] = torch.stack([perr, ferr], 1)
    output["probe"] = target.T
    audit = dict(prefix=err, factual=realized)
    return {k: v.cpu().numpy() for k, v in output.items()}, audit


@torch.no_grad()
def main(role, smoke=False):
    torch.cuda.set_per_process_memory_fraction(0.48 if smoke else 0.81)
    m, cfg, s = world()
    frame_batch.sensor = cfg["memory"]["sensor"]
    R.install(m, coeff()).requires_grad_(False)
    b = mod("saccade.eval.ap1")
    ck = torch.load(W / "ckpt_10.pt", map_location="cpu", weights_only=False, mmap=True)
    eye = b.Evaluation(ck, RUN_VIEW(), True, DEV).rollout(m)
    seeds = actor.SEEDS
    heads = [actor.rebuild("sight:goal", j, DEV) for j in seeds]
    if role == "dev":
        branch.other = [actor.rebuild("sight:aux", j, DEV) for j in seeds]
    src = capture.source(role, s)
    rows = load("sites_" + role)["rows"]
    e, ts = rows[:, :2].T
    by = {i: np.where(e == i)[0] for i in np.unique(e)}
    order = sorted(by, key=lambda k: int(ts[by[k]].max()))
    if smoke:
        order = order[-4:]
    tic = time.monotonic()
    size = 4
    for lo in range(0, len(order), size):
        name = f"eye_{role}_{lo:04d}"
        if exists(name) and not smoke:
            continue
        guard()
        games = order[lo : lo + size]
        ids = np.concatenate([by[k] for k in games])
        lane = np.repeat(np.arange(len(games)), [len(by[k]) for k in games])
        L = (int(ts[ids].max()) + 17 + 15) // 16 * 16
        d = frame_batch(src, games, L)
        seed = dict(valid=914701, train=914702, dev=914703)[role] * 1000 + lo
        c = prepare(m, cfg, d, seed)
        out = []
        notes = []
        for batch in np.split(np.arange(len(ids)), np.arange(16, len(ids), 16)):
            ix = torch.tensor(lane[batch], device=DEV)
            time_now = torch.tensor(ts[ids[batch]], device=DEV)
            v, note = examples(
                m,
                cfg,
                eye,
                heads,
                c,
                d,
                ix,
                time_now,
                seed + 1 + int(batch[0]),
                smoke,
                role == "dev" or smoke,
            )
            out.append(v)
            notes.append(note)
        out = cat(out)
        assert np.array_equal(rows[ids, 5], d["action"][lane, ts[ids]].cpu().numpy())
        assert np.array_equal(rows[ids, 6], d["terminated"][lane, ts[ids] + 1].cpu().numpy())
        if not smoke:
            save(name, idx=ids, **out)
        if smoke or lo % 40 == 0:
            log(role, lo, len(order), len(ids), L, round(time.monotonic() - tic, 1), peak(), notes[0])
        del c, out, d


def RUN_VIEW():
    from .core import RUN

    return RUN / "eval"


if __name__ == "__main__":
    for role in [v for v in sys.argv[1:] if not v.startswith("--")]:
        main(role, "--test" in sys.argv)
