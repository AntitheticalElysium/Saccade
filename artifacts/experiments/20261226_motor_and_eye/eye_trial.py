"""Change only the current instruction and crop. No training or GPU access."""

from pathlib import Path
import sys, gc

D = Path(__file__).resolve().parent
PREV = D.parent / "20261226_memory_review"
sys.path.insert(0, str(PREV))
from maze_cpu import M, MO, F, EX, note, net, prep, np, torch, ROOT
from saccade import gaze_rollout as GR
from unittest.mock import patch
from choose import choose


def materialize(model, cfg, w, i, events):
    captures = []
    rec = {}
    offset = 0

    def state(m, args, kwargs):
        captures.append((args, kwargs))

    def after(m, args):
        nonlocal offset
        if args[1].ndim != 4:
            return
        for _, t, *_ in events:
            if offset <= t < offset + args[1].size(1):
                rec[t] = args[1][0, t - offset].clone()
        offset += args[1].size(1)

    handle = model.belief.register_forward_pre_hook(state, with_kwargs=True)
    fn = model.belief.percept_embed

    def tap(*args, **kw):
        after(None, args)
        return fn(*args, **kw)

    try:
        with patch.object(model.belief, "percept_embed", tap):
            obs, store, ep = prep(i, model, cfg)
    finally:
        handle.remove()
    assert len(captures) == 16 and len(rec) == len(set(t for _, t, *_ in events))
    return obs, store, ep, captures, rec


def cut(seen, t):
    return MO.Seen(**MO.each(seen.__dict__, lambda q: q[:, t]))


def grow(seen, n):
    return MO.Seen(**MO.each(seen.__dict__, lambda q: q.expand(n, *q.shape[1:])))


def take(model, obs, store, w, a, t):
    win = EX.Window(model, w.cfg, obs, store, 0, a)
    j = t - a
    assert 8 <= j < 64
    mem, _ = win.memories(w, 0, True)

    def native(*x, **kw):
        return mem

    def prev(*x, **kw):
        return tuple(u[:j] for u in mem)

    mo = w.motor
    with patch.object(mo, "remember", native):
        full = mo(w.fields, store, win.seen)
    with patch.object(mo, "remember", prev):
        pc = mo(w.fields, store, cut(win.seen, slice(0, j)))[2]
    now = cut(win.seen, slice(j, j + 1))
    sel = tuple(x[j : j + 1] for x in mem)

    def fixed(*x, **kw):
        return sel

    with patch.object(mo, "remember", fixed):
        single = mo(w.fields, store, now, pc)
    for k in range(2):
        torch.testing.assert_close(single[k][0, 0], full[k][0, j], rtol=0, atol=0.004)
    return now, sel, pc, full[0][0, j], full[1][0, j]


def blur(crops):
    c = crops.shape[-1]
    x = crops.reshape(-1, 3, 7, 3, 7, c).permute(0, 1, 3, 5, 2, 4).reshape(-1, c, 7, 7).float()
    y = F.adaptive_avg_pool2d(x, 3).round()
    return (
        F.interpolate(y, size=(7, 7), mode="bilinear", align_corners=False)
        .reshape(-1, 3, 3, c, 7, 7)
        .permute(0, 1, 4, 2, 5, 3)
        .reshape_as(crops)
        .round()
        .to(crops.dtype)
    )


def branches(m, obs, t, captures, rs, goals):
    # Before the actual observation. Prefix inputs and incoming carries remain factual.
    b = m.belief
    (x, carry, seq), kw = captures[t // 64]
    j = t % 64
    if j:
        _, carry = b(x[:, : 2 * j], carry, seq[:, : 2 * j], fresh=kw["fresh"][:, :j])
    c = obs["c"]
    assert not c["first"][0, t]
    fix = M.CENTRES.repeat(2, 1)
    img = c["frames"][0, t]
    crop = M.crop(img[None].expand(49, -1, -1, -1), M.CENTRES)
    fine = m.perception.sharp(torch.cat([crop, blur(crop)]))
    p = obs["P"]
    pe = M.Percept(p.p[0, t].expand(98, -1, -1), fine, p.v[0, t].expand(98, -1), fix)
    embed = b.percept_embed(pe, rs.expand(98, -1, -1))
    post = []
    future = []
    for goal in goals:
        felt = c["felt"][:, t : t + 1].clone()
        felt[:, :, -3:] = goal
        pre = b.tokens(
            embed[:, None],
            *(c[k][:, t : t + 1].expand(98, -1) for k in ("reward", "terminated", "action")),
            felt.expand(98, -1, -1),
        )
        # The action token comes after the percept. It cannot change its corrected state.
        y, _ = b(pre, M.carry_rows(carry, torch.zeros(98, dtype=torch.long)))
        post.append(y[:, 0])
        future.append(y[:, 1])
    return fix, fine, torch.stack(post), torch.stack(future)


def update_world(m, obs, t, a, seen, fix, fine):
    den = m.denoiser
    c = obs["c"]
    j = t - a
    u = j + 8
    n = len(fix)
    idx = torch.arange(a - 8, a + 64).clamp(min=0)
    # Use the exact measured operating noise, including the order of the three draws.
    gen = torch.Generator().manual_seed(a)
    noise = [torch.randn((1, len(idx), *v.shape[2:]), generator=gen)[0, u] for v in obs["P"].parts()]
    zg = fine * 0.875 + 0.125 * noise[1]
    ix = M.window(fix)
    token = den.inp[1](zg) + den.pos[ix] + den.kind[1]
    qpos = c["position"][:, t : t + 1]
    space = torch.cat([(ix % 9)[..., None] * den.f_space, (ix // 9)[..., None] * den.f_space], -1)
    angle = den.time_angles(torch.tensor([u]), qpos.expand(n, -1, -1), fix[:, None], glimpse=True)[:, 0]
    cond = F.silu(seen.cond[:, 0])
    layers = []
    for blk, (ks, vs, allow) in zip(den.blocks, seen.layers, strict=True):
        bias, scale, gate, shift, b2, g2 = blk.mod(cond).unsqueeze(1).chunk(6, -1)
        h = blk.n1(token) * (1 + scale) + bias
        q, k, v = blk.attn.project(h, angle if blk.temporal else space)
        beg = ks.size(3) - seen.tokens + M.N

        def put(z, val):
            full = z[:, 0].expand(n, -1, -1, -1).clone()
            full[:, :, beg : beg + 9] = val
            return full

        kw, vw = put(ks, k), put(vs, v)
        mask = None if allow is None else allow[:, 0, None, None, :]
        token = token + gate * blk.attn.attend(q, kw, vw, mask)
        token = token + g2 * blk.mlp(blk.n2(token) * (1 + b2) + shift)
        layers.append((kw[:, None], vw[:, None], None if allow is None else allow.expand(n, -1, -1)))
    # Public visual input at the actual camera. No current command, goal, reward or fine input.
    phys = obs["P"].p[:, t : t + 1] * 0.875 + 0.125 * noise[0]
    light = obs["P"].v[:, t : t + 1] * 0.875 + 0.125 * noise[2]
    prev = c["prev_action"][:, t : t + 1]
    code = torch.full_like(prev, M.shortcut_code(7, 3, 8))
    base = GR.physical_base(den, phys, light, obs["record"][:, t : t + 1].float(), code, prev)
    physical = torch.arange(81)
    rot = torch.cat([(physical % 9)[:, None] * den.f_space, (physical // 9)[:, None] * den.f_space], -1)
    ang = torch.cat([rot, torch.zeros(1 + den.K, rot.shape[1])])[None, None, None]
    spat = den.time_angles(torch.zeros(()), qpos).unsqueeze(-3)
    cue = GR.take_windows(
        GR.current_tokens(den, base, m.belief.memory(seen.before), (ang.cos(), ang.sin()), (spat.cos(), spat.sin())), M.WINDOWS
    )
    return layers, cue[0]


def score(m, w, eye, bundle, i, event):
    kind, t, g, h = event
    obs, store, ep, captures, rec = bundle
    actual = obs["c"]["fixation"][0, t]
    chosen = int((actual[0] - 1) * 7 + actual[1] - 1)
    a = min(max(0, t - 13), 937)
    s, mem, past, base, guess = take(m, obs, store, w, a, t)
    fact = EX.WA.facts()[ep.key]
    assert g == obs["goal"][t]
    goals = fact["colours"][[g, h]]
    assert torch.equal(goals[0].to(s.codes["told"].dtype), s.codes["told"][0, 0])
    fix, fine, post, future = branches(m, obs, t, captures, rec[t], goals)
    assert torch.equal(fix[chosen], actual)
    layers, cue = update_world(m, obs, t, a, s, fix, fine)
    err = []
    for (k, v, _), (kb, vb, _) in zip(layers, s.layers):
        err += [float((xx[chosen] - yy[0]).abs().max()) for xx, yy in [(k, kb), (v, vb)]]
    assert max(err) < 0.0002, err
    core = w.motor
    ctx = tuple(z.expand(len(fix), *z.shape[1:]) for z in mem)
    old = [tuple(x.expand(len(fix), *x.shape[1:]) for x in kv) for kv in past]
    pr = []
    action = []
    prelog = []
    last = []
    rawn = []
    for j, goal in enumerate(goals):
        now = grow(s, len(fix))
        now.after = post[j, :, None]
        now.codes["told"] = goal.to(s.codes["told"].dtype).expand(len(fix), 1, -1)
        now.layers = layers
        saved = []
        raw_think = core.think

        def aux(*args, **kw):
            ans = raw_think(*args, **kw)
            saved.append(ans[0][:, 0, :, 0].float())
            return ans

        with patch.object(core, "remember", lambda *a, **kw: ctx), patch.object(core, "think", aux):
            u, l, _ = core(w.fields, store, now, old)
        first, second = saved[0].unbind(1)
        torch.testing.assert_close(first, first[:1].expand_as(first), rtol=0, atol=1e-4)
        pr.append(first[0])
        action.append(u[:, 0])
        prelog.append(l[0, 0])
        last.append(second)
        achieved = (int(fact["touched"][t]) >> int((g, h)[j])) & 1
        r = torch.full((len(fix),), float(achieved))
        hh = m.outcome.features(future[j], None)
        lp = m.outcome.reward_logp(hh, r)
        live = F.logsigmoid(m.outcome.cont_logit(hh, r).float() * (-1 if obs["c"]["terminated"][0, t + 1] else 1))
        rawn.append(torch.stack([lp, live], -1))
    pre, posttoken = torch.stack(pr), torch.stack(last)
    corrected = core.correct(posttoken)
    grid = core.out(core.norm(pre[:, None, None, :] + corrected[None]))
    now = torch.stack(action)
    torch.testing.assert_close(grid[torch.arange(2), torch.arange(2)], now, rtol=1e-5, atol=5e-5)
    mismatch = float((now[0, chosen] - base).abs().max())
    before_diff = float((torch.stack(prelog)[0] - guess).abs().max())
    state_diff = float((post[0, chosen] - s.after[0, 0]).norm() / s.after[0, 0].norm())
    assert mismatch < 0.04 and before_diff < 0.015 and state_diff < 0.01, (mismatch, before_diff, state_diff)
    head, feats = eye
    scores = head((cue.half().float() - feats["mean"]) / feats["std"])
    prob = (scores.sum(-1) / w.cfg["fixation"]["predictive_eye"]["temperature"]).softmax(-1)
    return dict(
        id=np.array([i, *event, chosen]),
        teach=fact["teach"][t, [g, h]].numpy(),
        goal=goals.numpy(),
        initial=pre.numpy(),
        guess=torch.stack(prelog).numpy(),
        command=grid.numpy(),
        reward=torch.stack(rawn).numpy(),
        features=cue.half().numpy(),
        gaze=prob.numpy(),
        state_error=state_diff,
        logit_error=mismatch,
        initial_error=before_diff,
        fine_error=max(err),
    )


@torch.no_grad()
def main():
    m, cfg, w = net(2)
    w.cfg = cfg
    path = ROOT / "artifacts/saccade_asking_maze/p1_world1/ckpt_02.pt"
    state = torch.load(path, map_location="cpu", weights_only=False, mmap=True)["fixation_controller"]
    head = GR.LookHead(512, cfg["fixation"]["predictive_eye"]["hidden"])
    head.load_state_dict(state["candidate"])
    maps = [i for i in range(120) if choose(i)]
    maps.sort(key=lambda i: (not any(k == 0 for k, *_ in choose(i)), i))
    lo, step = int(sys.argv[1]), int(sys.argv[2])
    for i in maps[lo::step]:
        cases = choose(i)
        pending = [e for e in cases if not (D / "run" / f"eye_{i}_{e[0]}_{e[1]}.npz").exists()]
        if not pending:
            continue
        bundle = materialize(m, cfg, w, i, cases)
        for e in pending:
            name = D / "run" / f"eye_{i}_{e[0]}_{e[1]}.npz"
            vals = score(m, w, (head, state), bundle, i, e)
            np.savez_compressed(name, **vals)
            note(i, e, "checked", vals["logit_error"], vals["fine_error"])
        del bundle
        gc.collect()
    assert not torch.cuda.is_initialized()


if __name__ == "__main__":
    main()
