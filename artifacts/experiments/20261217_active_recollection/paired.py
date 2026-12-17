"""G1 from genuinely different episodes. Identical noise, independent memory carries."""

from .core import (
    M,
    D,
    T,
    DEV,
    REC,
    R,
    world,
    coeff,
    np,
    W,
    log,
    torch,
    save,
    cat,
    write,
    RUN,
    exists,
    guard,
    time,
    peak,
    sys,
)


def modes():
    a, b = coeff()
    return dict(native=None, even=(0.0, 0.0), learned=(a, b), time=(0.0, b), last=(0.0, -1.0e6))


def set_mode(m, key):
    v = modes()[key]
    if v is None:
        REC.canonical()
    else:
        w = R.install(m, v)
        w.copy_(torch.tensor(v, device=DEV))


@torch.no_grad()
def compute(test=False):
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.cuda.set_per_process_memory_fraction(0.74)
    m, cfg, parts = world()
    eps = parts["dev"]
    tape = np.load(W / "s1/results.samples.npz")["gaze_history"]
    st = D.frame_offsets(eps)
    order = sorted(range(len(eps)), key=lambda i: eps[i].T)
    if test:
        order = order[-4:]
    B = 4
    tic = time.monotonic()
    for lo in range(0, len(order), B):
        if exists(f"paired{lo:04}") and not test:
            continue
        guard()
        ids = order[lo : lo + B]
        lens = np.asarray([eps[i].T + 1 for i in ids])
        n = len(ids)
        P = 8

        def start():
            return (
                m.belief.initial(n, DEV),
                torch.zeros(n, P + 1, 256, device=DEV),
                m.record.zero(n, DEV),
                m.denoiser.place.empty(n, P, DEV),
            )

        state = {k: start() for k in modes()}
        values = []
        for left in range(0, min(lens.max(), 128) if test else lens.max(), 64):
            ticks = left + np.arange(-8, 64)
            rec = [
                [(e, i + 1, int(t), *tape[st[e] + t]) if 0 <= t < lens[i] else None for t in ticks]
                for i, e in enumerate(ids)
            ]
            src = D.gather(eps, rec, sensor=cfg["memory"]["sensor"])
            mask = src["valid"][:, P:]
            order_arms = list(modes())
            seed = 7007010 + lo * 100 + left // 64
            gen = np.random.default_rng(seed)
            gen.shuffle(order_arms)
            bootstrap = np.arange(n) == gen.integers(4)
            fw = gen.integers(49, size=(n, 64))
            logs = dict(
                ep=np.asarray(ids)[:, None].repeat(64, 1)[mask],
                t=src["ts"][:, P:][mask],
                boot=bootstrap[:, None].repeat(64, 1)[mask],
            )
            before = state["learned"]
            for arm in order_arms + (["learned"] if test else []):
                set_mode(m, arm)
                initial = state[arm] if not (test and arm == "learned" and "learned" in logs) else before
                carry, cache, record, place = initial
                torch.manual_seed(seed)
                torch.cuda.manual_seed(seed)
                original = M.shortcut_loss
                capture = []

                def grab(*args, **kwargs):
                    v = original(*args, **kwargs)
                    capture.append(v[:, P:].float().cpu().numpy())
                    return v

                M.shortcut_loss = grab
                try:
                    out = T.p1_losses(
                        m,
                        src,
                        carry,
                        cache,
                        None,
                        cfg,
                        bootstrap,
                        15625 + left // 64,
                        fw,
                        record,
                        None,
                        place,
                    )
                finally:
                    M.shortcut_loss = original
                assert len(capture) == 1
                assert np.isfinite(capture[0][mask]).all()
                if arm in logs:
                    np.testing.assert_allclose(logs[arm], capture[0][mask], atol=5.0e-7, rtol=1.0e-4)
                state[arm] = (out[1], out[2], out[3], out[-1])
                logs[arm] = capture[0][mask]
                del out
            values.append(logs)
        v = cat(values)
        if not test:
            save(f"paired{lo:04}", **v)
        if test or lo % 40 == 0:
            log(
                lo,
                len(order),
                len(v["t"]),
                round(time.monotonic() - tic, 1),
                peak(),
                {k: float(v[k].mean()) for k in modes()},
            )
        del state


def report():
    x = cat([dict(np.load(f)) for f in sorted(RUN.glob("paired????.npz"))])
    e = x["ep"]
    assert len(np.unique(e)) == 1009 and len(e) == 304898 + 1009
    assert len(np.unique(np.c_[e, x["t"]], axis=0)) == len(e)
    out = {}
    for label, b in dict(
        all=np.ones(len(e), bool), bootstrap=x["boot"], flow=~x["boot"], later=x["t"] >= 64
    ).items():
        stats = dict(n=int(b.sum()), g1={k: float(x[k][b].mean()) for k in modes()})
        for left, right in [
            ("learned", "native"),
            ("even", "native"),
            ("learned", "even"),
            ("learned", "time"),
            ("learned", "last"),
            ("last", "native"),
        ]:
            a, c = [np.bincount(e[b], weights=x[k][b], minlength=1009) for k in (left, right)]
            j = np.random.default_rng(1702).integers(1009, size=(4000, 1009))
            r = a[j].sum(1) / c[j].sum(1) - 1
            stats[left + "_vs_" + right] = dict(
                delta=a.sum() / c.sum() - 1,
                ci95=np.quantile(r, [0.025, 0.975]),
                episode_relative=float(np.mean(a[c > 0] / c[c > 0] - 1)),
                wins=int((a < c).sum()),
            )
        out[label] = stats
        log(label, stats["learned_vs_native"], stats["learned_vs_last"])
    write("independent_g1", out)
    save("g1totals", **{k: np.bincount(e, weights=x[k]) for k in modes()})


if __name__ == "__main__":
    if "--report" not in sys.argv:
        compute("--test" in sys.argv)
    if "--test" not in sys.argv:
        report()
