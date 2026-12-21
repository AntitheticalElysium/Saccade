"""Locked test sets. Use existing Phase 2 cases and draw seeds, without loading earlier predictions into the agent."""

from joint import *
import score as judge
from collections import Counter

HIST = Path.home() / ".cache/saccade_runs/20261218_request_context/data"
WINDOWS = np.sort(np.random.default_rng(83240).choice(np.arange(64, 4928, 64), 5, replace=False))


def cases():
    earlier = ROOT.parent / "20261218_request_context/predictions.npz"
    events = np.load(ROOT.parent / "20261218_request_audit/events.npz")
    aim = ROOT / "cases.npz"
    rows = []
    with np.load(earlier) as f:
        for w in range(216, 312):
            k = f"{w}/p_"
            t, c, tag, cls = [f[k + q] for q in ["t", "c", "tag", "cls"]]
            for a, b, n, v in zip(t, c, tag, cls):
                if n in ["ordinary", "change", "occluded", "stable"]:
                    rows.append((w, a, b, n, v))
            for ti in events["t"][(events["world"] == w) & (events["tag"] == "on")]:
                rows.append((w, ti, -1, "sleep", 0))
    out = dict(zip(["world", "t", "cell", "kind", "truth"], [np.array(a) for a in zip(*rows)]))
    counts = Counter(out["kind"])
    assert counts["change"] == 576 and counts["sleep"] == 380
    for g in range(9, 13):
        a = dict(np.load(HIST / f"meta{g}.npz"))
        ids = out["world"] // 24 == g
        j = out["world"][ids] % 24
        t = out["t"][ids]
        c = out["cell"][ids]
        assert (a["valid"][j, t]).all() and not a["first"][j[:, None], t[:, None] - np.arange(8)].any()
        p = c >= 0
        np.testing.assert_array_equal(a["packed"][j[p], t[p], c[p]], out["truth"][ids][p])
    print(counts)
    np.savez_compressed(aim, **out)


def getarm(arm):
    if arm == "parent":
        m, _ = load("joint", training=False)
    else:
        ck = torch.load(RUN / arm / "final.pt", map_location="cpu", mmap=True, weights_only=False)
        assert ck["arm"] == arm and ck["k"] == 411
        m, _ = load(arm, resume=ck, training=False)
    m.requires_grad_(False).eval()
    return m


def data(xs, t, l):
    # Evaluation only, padding past a world's last observation remains invalid. No target for the new body.
    ids = np.arange(t, t + l)

    def array(fetch):
        return gpu(np.stack([fetch(x)[ids.clip(max=x.n - 1)] for x in xs]))

    def get(k):
        return array(lambda x: x.z[k])

    c = dict(
        first=get("first"),
        episode=get("life").long(),
        reward=get("reward").float(),
        terminated=get("done"),
        action=get("act").long(),
        position=get("position").long(),
        prev_action=array(lambda x: x.prev).long(),
        motion=get("delta").long(),
        fixation=array(lambda x: x.a_fix).long(),
        valid=gpu(np.array([ids < x.n for x in xs])),
    )
    per = M.Percept(
        *(array(lambda x: getattr(x, "a_" + name)).float() for name in ("p", "g", "v")), c["fixation"]
    )
    return c, per


@torch.no_grad()
def history(m, xs, mode="on", visual=False, L=128, limit=None):
    b = len(xs)
    end = limit or max(x.n for x in xs)
    st = newstate(m, [x.g * 24 + x.j for x in xs])
    prev = torch.zeros(b, 1, 256, device=dev)
    scores = []
    prior = []
    truth = []
    posts = []
    for t in range(0, end, L):
        l = min(L, end - t)
        c, per = data(xs, t, l)
        ctx = connect(m, c, per, st.db, 0, mode)
        if visual:
            spatial(m, per, c, ctx, xs, 0)
        with T.autocast(dev, m.cfg):
            first = c["first"]
            _, rs = m.record.scan(m.record.input(per.p, per.g, per.fix), first, st.record)
            st.record = rs[:, -1].clone()
            inp = m.belief.tokens(m.belief.percept_embed(per, rs), c["reward"], c["terminated"], c["action"])
            seq = first.long().cumsum(1).repeat_interleave(2, 1)
            z, st.carry = m.belief(inp, st.carry, seq)
            h = torch.cat([prev, z[:, 1::2].float()], 1)
            prev = h[:, -1:].clone()
            h = h[:, :-1] * (~first[..., None])
            r = c["reward"]
            feat = m.outcome.features(h, None)
            a = m.outcome.reward_logp(feat, r).float()
            d = F.logsigmoid(m.outcome.cont_logit(feat, r).float() * torch.where(c["terminated"], -1.0, 1.0))
            scores.append(torch.stack([a, d], 2))
            truth.append(c["valid"] & ~first)
            prior.append(h)
            posts.append(z[:, ::2].clone())
        release(m, st)
        del rs, ctx
    return NS(
        db=st.db,
        forecast=torch.cat(scores, 1),
        valid=torch.cat(truth, 1),
        bp=torch.cat(prior, 1),
        post=torch.cat(posts, 1),
    )


@torch.no_grad()
def forecast(m, arm, small=False):
    span = 4
    start = time.monotonic()
    keys = ["on", "deny", "wrong", "cut"] if arm != "space" else ["on"]
    dst = RUN / arm
    dst.mkdir(exist_ok=True)
    for g in range(1 if small else 4):
        file = dst / (("smoke_" if small else "") + f"forecast{g}.npz")
        if file.exists() and not small:
            continue
        acc = {k: [] for k in keys}
        for i in range(0, span if small else 24, span):
            guard()
            xs = [lane(g, i + r) for r in range(span)]
            for k in keys:
                o = history(m, xs, k)
                assert (o.valid.sum(1) == 2000).all()
                sample = o.forecast[o.valid].reshape(span, 2000, 2)
                assert torch.isfinite(sample).all()
                if k == "on":
                    base = sample.clone()
                if k in ("cut", "wrong"):
                    first = gpu(np.array([x.z["life"][~x.z["first"]] == 1 for x in xs]))
                    assert torch.equal(base[first], sample[first]), (
                        arm,
                        k,
                        float((base[first] - sample[first]).abs().max()),
                    )
                acc[k].append(sample.cpu().numpy())
                del o
        np.savez_compressed(file, **{k: np.concatenate(v) for k, v in acc.items()})
        print(
            arm,
            "forecast",
            g,
            round(time.monotonic() - start, 2),
            round(torch.cuda.max_memory_allocated() / 2**30, 2),
            flush=True,
        )
    return


def roll(m, ctx, noise, hooks):
    p, v = noise
    g = p.new_zeros(len(p), 1, M.G, 64)
    levels, level, dt = M.shortcut_ladder(m.cfg)
    mem = m.belief.memory(ctx["bp"]), ctx["record"]
    for i, (k, tau) in enumerate(levels):
        if hooks is not None:
            hooks.reads = {}
        code = torch.full((len(p), 1), M.shortcut_code(k, level, m.denoiser.k_max), device=dev)
        yp, _, yv = m.denoiser.step(
            (p, g, v), code, ctx["cmd"], mem, ctx["fix"], ctx["cache"], place=hooks, pos=ctx["pos"]
        )[0]
        yp = yp.float().clamp(-3, 3)
        yv = yv.float().clamp(-3, 3)
        if i == 3:
            return yp[:, 0], yv[:, 0]
        p = p + (yp - p) / (1 - tau) * dt
        v = v + (yv - v) / (1 - tau) * dt
    raise AssertionError()


def sample(m, x, o, case, reader, modes):
    # Preserve Phase 2's context protocol and its original (7,2,8) code in this particular panel.
    w = x.g * 24 + x.j
    rows = case["world"] == w
    t = case["t"][rows]
    c = case["cell"][rows].clip(0)
    cls = case["truth"][rows]
    hist = NS(
        n=x.n,
        p=o.db.rows["p"][0],
        g=o.db.rows["g"][0],
        v=o.db.rows["v"][0],
        fix=o.db.rows["fix"][0],
        pos=o.db.rows["pos"][0],
        first=gpu(x.ix.first),
        prev=gpu(x.prev).long(),
        bp=o.bp[0],
    )
    target = gpu(t)
    ctx = R.context(m, hist, target, True, 1120000 + w * 50)
    eps = judge.randoms(t, w, 4)
    noise = [z for z in eps]
    multi = judge.multiply(ctx, 4)
    ids = gpu(np.tile(c, 4))
    labels = gpu(np.tile(cls, 4))
    current = hist.p[target].float()
    sel = torch.arange(4 * len(t), device=dev)
    ref = judge.probe(current, hist.v[target].float(), reader).argmax(-1)
    answers = {"reference": (ref[sel[: len(t)], ids[: len(t)]] == labels[: len(t)]).cpu().numpy()}
    for mode in modes:
        rd = None if mode == "deny" else SpatialRun(m, o.db, [x], np.tile(t, 4)[None], multi["fix"], mode)
        with T.autocast(dev, m.cfg):
            p, v = roll(m, multi, noise, rd)
        prediction = judge.probe(p, v, reader)[sel, ids]
        delta = (p - current.repeat(4, 1, 1)).square().mean(-1)
        numbers = torch.stack(
            [
                (prediction.argmax(-1) == labels).float(),
                delta[sel, ids],
                delta.mean(-1),
                prediction.log_softmax(1)[sel, labels.clip(0, 16)],
            ],
            1,
        )
        answers[mode] = numbers.view(4, len(t), 4).mean(0).cpu().numpy()
    return answers


def safety(m, x, o, mode):
    # AP1's scored flow, five 64-step windows and two common corruption tapes per world.
    out = []
    mem = m.record.zero(1, dev)
    cursor = 0
    world = 24 * x.g + x.j
    for j, u in enumerate(WINDOWS):
        begin = u - P
        c, per = data([x], begin, 64 + P)
        for off in range(cursor, begin, 128):
            sl = slice(off, min(begin, off + 128))
            mem = m.record.scan(o.db.rows["p"][:, sl].float(), o.db.rows["first"][:, sl], mem)[1][
                :, -1
            ].clone()
        cursor = begin
        rin, _ = m.record.scan(per.p, c["first"], mem)
        ts = np.arange(begin, u + 64)[None]
        bs = torch.zeros(1, dtype=torch.bool, device=dev)
        score = []
        for draw in range(2):
            torch.manual_seed(618743 + world * 100 + j * 2 + draw)
            run = None if mode == "deny" else SpatialRun(m, o.db, [x], ts, per.fix, "on")
            with T.autocast(dev, m.cfg):
                memory = m.belief.memory(o.bp[:, begin : u + 64]), rin
                parts = per.parts()
                k = 8
                lv = [M.shortcut_levels((1, 72), k, bs, dev) for _ in range(2)]
                noise = tuple(torch.randn_like(y) for y in parts)
                tau = [s.float() / k for s in M._parts(tuple(a[0] for a in lv))]
                inputs = tuple(
                    (1 - M._bcast(t, y)) * n + M._bcast(t, y) * y for t, y, n in zip(tau, parts, noise)
                )
                code = tuple(M.shortcut_code(a, b, k) for a, b in zip(*zip(*lv)))
                pred = m.denoiser(
                    inputs,
                    code,
                    c["prev_action"],
                    memory,
                    per.fix,
                    c["episode"],
                    c["valid"],
                    place=run,
                    pos=c["position"],
                )
                good = ~c["first"][:, P:]
                score.append(
                    torch.stack(
                        [
                            ((0.9 * t + 0.1) * ((z.float() - y).square().flatten(2).mean(2)))[:, P:][
                                good
                            ].mean()
                            for t, z, y in zip(tau, pred, parts)
                        ]
                    )
                )
        out.append(torch.stack(score).mean(0))
    return torch.stack(out).cpu().numpy()
