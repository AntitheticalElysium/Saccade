"""Held world. Score the pilot's actual 49 counterfactual crops for diagnostic readouts.

Only the original assigned instruction supplies a training example. Both goals
on a held-out probe use the exact same earlier game and camera observations.
"""

from context import M, TR, MO, E, D, HERE, torch, BASE, np, F
from saccade import gaze_credit as GC, gaze_rollout as GR
from unittest.mock import patch
import sys, time

dev = torch.device("cuda")


def slice_seen(seen, u):
    return MO.Seen(**MO.each(seen.__dict__, lambda x: x[:, u]))


def observation(m, cfg, episode, number, trials):
    idx = [v[1] for v in trials]
    states = []
    record = {}
    off = 0
    before = m.belief.percept_embed

    def remember(p, rs):
        nonlocal off
        for t in idx:
            if off <= t < off + rs.size(1):
                record[t] = rs[0, t - off].clone()
        off += rs.size(1)
        return before(p, rs)

    h = m.belief.register_forward_pre_hook(lambda a, v, k: states.append((v, k)), with_kwargs=True)
    try:
        with patch.object(m.belief, "percept_embed", remember):
            obs, st = E.lived(m, cfg, [episode], number)
    finally:
        h.remove()
    st.rekey(m.denoiser.place.fields, st.t)
    return obs, st, states, record


def scheduled(e, number):
    s = TR.WA.Lessons([e], 1, 0, number, None)
    v = s.visits[s.cur[0][1]]
    goal = np.asarray(v["goal"])[:-1]
    reward = np.asarray(v["reward"])
    f = TR.WA.facts()[e.key]
    t = np.arange(1000)
    ok = (t >= 8) & (f["teach"].numpy()[t, goal] < 6)
    known = f["noticed"].numpy()[t, goal].astype(bool)
    visible = f["shown"].numpy()[t, goal].astype(bool)
    switch = reward[:-1] > 0
    random = np.random.default_rng([126, number])
    cases = []
    for j, cond in enumerate([switch & known, visible, known & ~visible, known, ok, ok, ok, ok]):
        valid = np.flatnonzero(ok & cond)
        if len(valid):
            a = int(random.choice(valid))
            ok[a] = False
            cases.append((j, a, int(goal[a])))
        if len(cases) == 4:
            break
    return cases


def before(m, cfg, recorded, window, t, a):
    obs, st, states, rs = recorded
    c = obs["c"]
    p = obs["P"]
    (x, carry, seq), kw = states[t // 64]
    j = t % 64
    if j:
        _, carry = m.belief(x[:, : 2 * j], carry, seq[:, : 2 * j], fresh=kw["fresh"][:, :j])
    den = m.denoiser
    u = t - a + 8
    gen = torch.Generator(dev).manual_seed(a)
    tau = 7 / 8
    noise = [(1 - tau) * torch.randn((1, 72, *k.shape[2:]), device=dev, generator=gen)[:, u : u + 1] for k in p.parts()]
    source = tau * p.p[:, t : t + 1] + noise[0], noise[1], tau * p.v[:, t : t + 1] + noise[2]
    code = torch.full((1, 1), M.shortcut_code(7, 3, 8), dtype=torch.long, device=dev)
    denmem = m.belief.memory(obs["before"][:, t : t + 1]), obs["record"][:, t : t + 1].to(dev)
    base = GR.physical_base(den, source[0], source[2], denmem[1], code, c["prev_action"][:, t : t + 1])
    i = torch.arange(M.N, device=dev)
    angle = torch.cat([(i % 9)[:, None] * den.f_space, (i // 9)[:, None] * den.f_space], -1)
    ang = torch.cat([angle, angle.new_zeros(1 + den.K, angle.shape[-1])])[None, None, None]
    spat = den.time_angles(torch.zeros((), device=dev), c["position"][:, t : t + 1]).unsqueeze(-3)
    coarse = GR.current_tokens(den, base, denmem[0], (ang.cos(), ang.sin()), (spat.cos(), spat.sin()))
    feat = GR.take_windows(coarse, M.WINDOWS.to(dev))[0]
    return feat, denmem, source, carry


def current_layers(m, seen, focus, fine, g0, tpos):
    den = m.denoiser
    ix = M.window(focus)
    g = den.inp[1](fine * 0.875 + g0[0]) + den.pos[ix] + den.kind[1]
    space = torch.cat([(ix % 9)[..., None] * den.f_space, (ix // 9)[..., None] * den.f_space], -1)
    ang = den.time_angles(torch.tensor([tpos], device=dev), seen.pos.expand(len(g), -1, -1), focus[:, None], glimpse=True)[:, 0]
    cond = F.silu(seen.cond[:, 0])
    layers = []
    for blk, (wk, wv, ok) in zip(den.blocks, seen.layers, strict=True):
        a, b, c, d, e, f = blk.mod(cond).unsqueeze(1).chunk(6, -1)
        h = blk.n1(g) * (1 + b) + a
        q, k, v = blk.attn.project(h, ang if blk.temporal else space)
        start = wk.size(3) - seen.tokens + M.N

        def put(t, z):
            r = t[:, 0].expand(len(g), -1, -1, -1).clone()
            r[:, :, start : start + M.G] = z
            return r

        key, val = put(wk, k), put(wv, v)
        g = g + c * blk.attn.attend(q, key, val, None if ok is None else ok[:, 0, None, None, :])
        g = g + f * blk.mlp(blk.n2(g) * (1 + e) + d)
        layers.append((key[:, None], val[:, None], None if ok is None else ok.expand(len(g), -1, -1)))
    return layers


def targets(m, cfg, obs, rs, carry, src, dm, t, reads, colours, outcome, seed):
    # Same computation as the eye teacher. Noise/crop are shared between assignments.
    sl = slice(t - 8, t + 2)
    c = obs["c"]
    d = m.denoiser
    mem = d.place
    data = {k: z[:, sl] for k, z in c.items()}
    per = M.Percept(*(q[:, sl] for q in obs["P"].parts()), c["fixation"][:, sl])
    raw = obs["record"][:, sl].to(dev)
    prefix = m.belief.memory(obs["before"][:, sl])
    past_reads = M.PlaceReads(mem, {s: x[:, :8] for s, x in reads.items()})
    code = torch.full_like(data["prev_action"][:, :8], M.shortcut_code(7, 3, 8))
    gen = torch.Generator(dev).manual_seed(seed + 11)
    noised = M.context_noise(tuple(q[:, :8].float() for q in per.parts()), 0.875, gen)
    cache = GC.prefix_cache(
        d,
        noised,
        code,
        data["prev_action"][:, :8],
        (prefix[:, :8], raw[:, :8]),
        per.fix[:, :8],
        data["position"][:, :8],
        past_reads,
    )
    keep = torch.arange(1, device=dev)
    point = torch.tensor([8], device=dev)
    fixed = torch.randint(49, (1,), generator=gen, device=dev)
    windows = torch.arange(49, device=dev)[None]
    now, after = (GC.take_reads(mem, reads, keep, u, lambda z: z.expand(49, *z.shape[1:])) for u in [point, point + 1])
    y = []
    for j in range(len(colours)):
        dd = dict(data, felt=data["felt"].clone(), reward=data["reward"].clone())
        dd["felt"][0, 8, -3:] = colours[j]
        dd["reward"][0, 9] = float(outcome[j])
        y.append(
            GC.scores(
                m,
                cfg,
                per,
                dd,
                raw,
                rs[None, None].expand(1, 10, -1, -1),
                keep,
                point,
                windows,
                fixed,
                seed + 49,
                src,
                dm,
                cache,
                carry,
                now,
                after,
            )[0]
        )
    return torch.stack(y)


def site(m, cfg, w, episode, obs_st, i, event, verify=False):
    family, t, *requested = event
    obs, st, states, rec = obs_st
    assert obs["goal"][t] == requested[0]
    facts = TR.WA.facts()[episode.key]
    goal = facts["colours"][requested].to(dev)
    best = facts["teach"][t, requested].to(dev).long()
    observed = [(int(facts["touched"][t]) >> k) & 1 for k in requested]
    assert all(v < 6 for v in best.tolist())
    c = obs["c"]
    a = min(max(t - 13, 0), 937)
    j = t - a
    # Capture contextual place responses for the existing gaze credit.
    old = M.place_context
    reads = {}

    def remember(*args, **kw):
        now = old(*args, **kw)
        reads.update({s: z[:, j : j + 10].clone() for s, z in now.reads.items()})
        return now

    with patch.object(M, "place_context", remember):
        win = E.Window(m, cfg, obs, st, 0, a)
    mo = w.motor
    (k, v, bulk), _ = win.memories(w, 0, False)
    with patch.object(mo, "remember", lambda *args, **kw: (k, v, bulk)):
        full = mo(w.fields, st, win.seen)
    with patch.object(mo, "remember", lambda *args, **kw: (k[:j], v[:j], bulk[:j])):
        pc = mo(w.fields, st, slice_seen(win.seen, slice(0, j)))[2]
    k, v, bulk = [x[j : j + 1].clone() for x in (k, v, bulk)]
    s = slice_seen(win.seen, slice(j, j + 1))
    feat, dm, src, carry = before(m, cfg, obs_st, win, t, a)
    fix = M.CENTRES.to(dev)
    sharp = m.perception.sharp(M.crop(c["frames"][:, t].expand(49, -1, -1, -1), fix))
    p = obs["P"]
    pe = M.Percept(p.p[0, t].expand(49, -1, -1), sharp, p.v[0, t].expand(49, -1), fix)
    embed = m.belief.percept_embed(pe, rec[t].expand(49, -1, -1))
    layers = current_layers(m, s, fix, sharp, src[1], j + 8)
    sel = c["fixation"][0, t]
    chosen = int((sel[0] - 1) * 7 + sel[1] - 1)
    err = 0.0
    for (ka, va, _), (kb, vb, _) in zip(layers, s.layers):
        for x, y in ((ka, kb), (va, vb)):
            err = max(err, float((x[chosen].float() - y[0].float()).square().mean().sqrt()))
    taught = targets(m, cfg, obs, rec[t], carry, src, dm, t, reads, goal, observed, 12739 * i + t)
    seen = MO.Seen(**MO.each(s.__dict__, lambda z: z.expand(49, *z.shape[1:])))
    seen.layers = layers
    last = [tuple(z.expand(49, *z.shape[1:]) for z in kv) for kv in pc]
    memories = tuple(z.expand(49, *z.shape[1:]) for z in [k, v, bulk])
    ref = mo.think
    prior = []
    post = []
    action = []

    def states_of(*args, **kw):
        z = ref(*args, **kw)
        prior.append(z[0][:, 0, 0].clone())
        post.append(z[0][:, 0, 1, 0].clone())
        return z

    for g in goal:
        felt = c["felt"][:, t : t + 1].clone()
        felt[:, :, -3:] = g
        x = m.belief.tokens(
            embed[:, None],
            *(c[n][:, t : t + 1].expand(49, -1) for n in ("reward", "terminated", "action")),
            felt.expand(49, -1, -1),
        )
        y, _ = m.belief(x, M.carry_rows(carry, torch.zeros(49, device=dev, dtype=torch.long)))
        seen.codes["told"] = g.to(seen.codes["told"].dtype).expand(49, 1, -1)
        seen.after = y[:, :1].float()
        with patch.object(mo, "remember", lambda *args, **kw: memories), patch.object(mo, "think", states_of):
            out, early, _ = mo(w.fields, st, seen, last)
        action.append(out[:, 0].float())
        assert torch.equal(prior[-1], prior[-1][:1].expand_as(prior[-1]))
    u = torch.stack(action)
    plan = torch.stack([v[0] for v in prior])
    h = mo.out(mo.norm(plan[:, 0])).float()
    ix = torch.arange(len(best), device=dev)
    skill = u.log_softmax(-1)[ix, :, best]
    cost = float(abs(full[0][0, j] - u[0, chosen]).max())
    pre_cost = float(abs(full[1][0, j] - h[0]).max())
    checks = torch.tensor([err, cost, pre_cost, float(full[0][0, j].argmax() == u[0, chosen].argmax())])
    if verify:
        assert err < 0.02 and pre_cost < 0.15 and cost < 0.2, checks
    return {
        k: v.float().cpu().numpy()
        for k, v in dict(
            requested=torch.tensor(requested),
            features=feat.half(),
            posterior=dm[0].flatten(),
            belief=s.before.flatten(),
            goal=goal,
            plan=plan,
            logits=h,
            target=taught,
            score=skill,
            actions=best,
            current=u.argmax(-1),
            id=torch.tensor([i, t, family]),
            checks=checks,
        ).items()
    }


def make(n):
    rng = np.random.default_rng(12261)
    maps = []
    for block, entry in enumerate(D.manifest("artifacts/maze_v2")["shards"]):
        if entry["split"] != "train":
            continue
        for j in range(entry["episodes"]):
            key = f"maze-v2:{block}:{j}"
            if len(TR.WA.facts()[key]["colours"]) == 6:
                maps.append((block, j, key))
    for index in rng.permutation(len(maps))[:n]:
        g, j, key = maps[index]
        yield int(index) + 22000, D.Episode("artifacts/maze_v2", g, j, 1000, key)


@torch.no_grad()
def main(part, n):
    from choose import choose
    TR.pin_kernels()
    m, cfg, w = E.load(BASE / "ckpt_02.pt")
    top = HERE / "run" / ("rank_" + part)
    top.mkdir(exist_ok=True)
    if part == "fit":
        cases = make(n)
    else:
        source = np.load(HERE.parent / "20261226_memory_review/maze_metadata.npz")
        cases = [
            (i, D.Episode("artifacts/maze_v2", int(g), int(j), 1000, f"maze-v2:{g}:{j}"))
            for i, (g, j) in enumerate(zip(source["g"], source["j"]))
        ][:n]
    tick = time.monotonic()
    with TR.autocast(dev, cfg):
        for k, (i, episode) in enumerate(cases):
            path = top / f"{i}.npz"
            if path.exists():
                continue
            trials = scheduled(episode, i) if part == "fit" else choose(i)
            if not trials:
                continue
            obs = observation(m, cfg, episode, i, trials)
            items = [site(m, cfg, w, episode, obs, i, t, k < 4) for t in trials]
            vals = {f: np.stack([a[f] for a in items]) for f in items[0]}
            vals["source"] = np.array([episode.shard, episode.slot])
            for name in ("features", "plan", "posterior", "belief"):
                vals[name] = vals[name].astype("f2")
            np.savez_compressed(path, **vals)
            del obs
            if k < 4 or k % 20 == 0:
                print(part, k, len(trials), vals["checks"].max(0), round(time.monotonic() - tick, 1))
    print("done", part, round(time.monotonic() - tick, 1))


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
