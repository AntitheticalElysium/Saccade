"""Mix the actual one-life TRAIN corpus with the persistent simulation. Expired lives of
originals are separate memory worlds. Only relative sensed motion enters place matching."""

from common import *
import table as mem
import bench
import inspect


def reset_scan(z, k, v, first, independent):
    base, pending, prev = z
    b, t = k.shape[:2]
    key = torch.cat([prev[:, None, :], k[:, :-1]], 1)
    seq = torch.cat(
        [pending, (key[:, :, :, None] * v[:, :, None, :]).masked_fill(first[:, :, None, None], 0)], 1
    )
    j = torch.arange(t, device=k.device)[None]
    last = torch.where(first, j + 5, 0).cummax(1).values
    valid = torch.maximum(j + 1, last)
    # Use double precision for prefix differences after a world change.
    subtotal = F.pad(seq.cumsum(1, dtype=torch.float64), (0, 0, 0, 0, 1, 0))
    off = torch.where(independent[:, None], last, 0)
    ix = torch.arange(b, device=k.device)[:, None]
    a = (subtotal[ix, valid] - subtotal[ix, off]).float() + base[:, None] * (off == 0)[:, :, None, None]
    tail = seq[:, -5:].masked_fill(
        (torch.arange(t, t + 5, device=k.device)[None, :] < valid[:, -1:])[:, :, None, None], 0.0
    )
    return a, (a[:, -1].detach().clone(), tail.detach().clone(), k[:, -1].detach().clone())


def install(ctx, seed, setting):
    data = dict(np.load(cache / f"orig_{seed}.npz"))
    rgb = np.load(cache / f"orig_{seed}.npy", mmap_mode="r")
    assert len(ctx.xs) == 16
    mask = []
    for i, x in enumerate(ctx.xs):
        private = setting == "old" or (setting == "mixed" and i % 2 == 0)
        mask.append(private)
        if private:
            n = x.n
            take = lambda k: data[k][i, :n]
            life = take("first").cumsum(0)
            pos = take("position")
            motion = np.diff(pos, axis=0, prepend=pos[:1])
            motion[take("first")] = 0
            x.z = dict(
                first=take("first"),
                position=pos,
                delta=motion,
                anchor=np.zeros(n, bool),
                done=take("terminated"),
                life=life,
                act=take("action"),
                reward=take("reward"),
                valid=take("valid"),
            )
            x.prev = take("prev_action")
            x.ix = index(x.z)
            x.rgb = rgb[i, :n]
            ctx.fix[i] = take("fixation")
    private = gpu(np.array(mask))
    step0 = mem.step

    def step(z, k, v, first):
        s, u, last = step0(z, k, v, first)
        return s.masked_fill((first & private)[:, None, None], 0.0), u, last

    mem.step = step

    # Reset only the rows belonging to independent episodes in this microbatch.
    for st in ctx.parts:
        st.db.private = private[st.rows]

    def current(z, k, v, first):
        return reset_scan(z, k, v, first, ctx.part.db.private)

    mem.scan = current
    ctx.population = setting
    ctx.counts = np.stack([x.ix.count.sum(-1) for x in ctx.xs])


def run(name, seed, setting, length, flags, early, shadow, micro, episodes):
    start()
    import optimize

    optimize.install(flags)
    import tempfile

    config = NS(
        seed=seed,
        mode="ramp",
        l=length,
        b=16,
        micro=micro,
        flags=flags,
        early=early,
        shadow=shadow,
        n=episodes,
        population=setting,
    )
    with tempfile.TemporaryDirectory(dir=cache) as wd:
        ctx = bench.make(Path(wd), 16, config)
        ids = list(np.random.default_rng(seed).permutation(np.arange(28 * 24, 37 * 24))[:16])
        bench.prepare(ctx, ids, micro, episodes * length)
        if setting != "persistent":
            install(ctx, seed, setting)
        else:
            ctx.counts = np.stack([x.ix.count.sum(-1) for x in ctx.xs])
        if shadow:
            ctx.ctrl.served_version = 0
            ctx.ctrl.mixture.zero_()
        info = []
        for k in range(episodes):
            guard()
            row = bench.train(ctx, length, k, config.mode, early, k == 0)
            row["candidates"] = float(ctx.counts[:, k * length : (k + 1) * length].mean() / N)
            if not shadow or row["labels"]:
                q = torch.cat([s.totals[0] for s in ctx.parts])
                row["roll_table_rel"] = float((q - ctx.live[0]).norm() / q.norm())
                assert row["roll_table_rel"] < 0.05
            info.append(row)
            save(name, dict(params=vars(config), history=info, ids=ids))
            print(
                name,
                k,
                round(row["total"], 4),
                round(row["peak"], 3),
                round(row["candidates"], 2),
                flush=True,
            )


def verify():
    torch.manual_seed(222)
    first = torch.rand((5, 277)) < 0.09
    first[:, 0] = True
    priv = torch.tensor([True, False, False, True, True])
    keys = torch.randn(5, 277, 8).softmax(-1)
    values = torch.randn(5, 277, 256).softmax(-1)
    state = mem.blank(5, "cpu")
    s = []
    for i in range(277):
        a, u, v = mem.step(state, keys[:, i], values[:, i], first[:, i])
        state = (a.masked_fill((priv & first[:, i])[:, None, None], 0.0), u, v)
        s.append(state[0])
    state = mem.blank(5, "cpu")
    outputs = []
    for i, j in [(0, 3), (3, 67), (67, 77), (77, 260), (260, 277)]:
        y, state = reset_scan(state, keys[:, i:j], values[:, i:j], first[:, i:j], priv)
        outputs.append(y)
    g = torch.cat(outputs, 1)
    assert g[priv][first[priv]].abs().max() == 0
    torch.testing.assert_close(g, torch.stack(s, 1), rtol=3.0e-6, atol=3.0e-7)
    print("verified", float((g - torch.stack(s, 1)).abs().max()))


if __name__ == "__main__":
    if "check" in sys.argv:
        verify()
    else:
        name, seed, setting, length, flags, regime, micro, episodes = sys.argv[1:]
        run(
            name,
            int(seed),
            setting,
            int(length),
            flags,
            regime == "shadow",
            regime == "shadow",
            int(micro),
            int(episodes),
        )
