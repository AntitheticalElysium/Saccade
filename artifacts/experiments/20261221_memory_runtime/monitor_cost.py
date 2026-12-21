"""Budget a full-history 128 × 2,500 monitor with 2,000 eight-level flow windows.
This times the proposed monitor on a proxy, not an evaluation of a new corpus.
"""

from bench import *
import qa

native = M.shortcut_loss


@torch.no_grad()
def run(flags, roots=128):
    assert roots in (64, 128)
    samples = 2000 * 16 // roots
    start()
    import optimize

    optimize.install(flags)
    with tempfile.TemporaryDirectory(dir=cache) as d:
        ctx = make(Path(d), 16, NS())
        m = ctx.model.eval()
        m.requires_grad_(False)
        step = qa.build()
        ctx.act = False
        # Evaluate 1/8 the proposed number of trajectories and use all their histories.
        ids = list(np.random.default_rng(55193).permutation(np.arange(28 * 24, 37 * 24))[:16])
        prepare(ctx, ids, 8, 2560)
        length = 2560
        episodes = [np.flatnonzero(~x.z["first"])[:2500] for x in ctx.xs]
        assert min(map(len, episodes)) == 2500
        choices = np.random.default_rng(0).choice(16 * 2500, samples, replace=False)
        cases = {x: [] for x in ids}
        for index in choices:
            i, t = divmod(index, 2500)
            cases[ids[i]].append(episodes[i][t])
        results = []

        def loss(
            den,
            x0,
            prev_action,
            memory,
            fix,
            episode,
            valid,
            sc,
            bootstrap,
            start,
            levels=None,
            noise=None,
            place=None,
            pos=None,
            hidden=None,
        ):
            # The same registered 7/8 writes and prefix. Only current-layer factual reads are reused by the probe.
            k = 8
            signal = torch.full_like(prev_action, 7)
            delta = torch.full_like(signal, 3)
            zeros = torch.zeros(len(valid), device=dev, dtype=torch.bool)
            rng = torch.Generator(device=dev).manual_seed(int(ctx.part.db.ids[0] * 811 + ctx.part.db.t))

            def noise(at):
                return tuple(torch.randn(a.shape, device=dev, generator=rng) for a in at)

            v = native(
                den,
                x0,
                prev_action,
                memory,
                fix,
                episode,
                valid,
                sc,
                zeros,
                False,
                [(signal, delta)] * 2,
                noise(x0),
                place=place,
                pos=pos,
                hidden=hidden,
            )
            ctx.components = dict(peripheral=v.mean(), fine=v.mean())
            end = ctx.part.db.t
            t0 = end - valid.size(1) + P
            for r, uid in enumerate(ctx.part.db.ids):
                for i in cases[uid]:
                    if not t0 <= i < end:
                        continue
                    t = i - t0 + P

                    def rep(a):
                        x = a[r : r + 1, t - P : t + 1]
                        return x.expand(k, *x.shape[1:])

                    y = tuple(rep(a) for a in x0)
                    sg = torch.full((k, P + 1), 7, device=dev, dtype=torch.long)
                    sg[:, -1] = torch.arange(k, device=dev)
                    levels = [(sg, torch.full_like(sg, 3))] * 2
                    query = M.PlaceReads(den.place, {s: rep(a) for s, a in place.reads.items()})
                    now = native(
                        den,
                        y,
                        rep(prev_action),
                        tuple(rep(a) for a in memory),
                        rep(fix),
                        rep(episode),
                        rep(valid),
                        sc,
                        torch.zeros(k, dtype=torch.bool, device=dev),
                        False,
                        levels,
                        noise(y),
                        place=query,
                        pos=rep(pos),
                    )
                    results.append(now[:, -1].float().cpu().numpy())
            return v

        M.shortcut_loss = loss
        begin = timer()
        times = []
        for i in range(20):
            t = timer()
            step(ctx, 128, i, "ramp")
            times.append(timer() - t)
            if i % 3 == 0:
                print(i, len(results), times[-1], flush=True)
        assert len(results) == samples and np.isfinite(results).all()
        save(
            "monitor_proxy" if roots == 128 else "monitor64",
            dict(
                ids=ids,
                windows=len(results),
                elapsed=timer() - begin,
                seconds=times,
                mean_flow=float(np.mean(results)),
                peak=torch.cuda.max_memory_allocated() / 2**30,
            ),
        )


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 128)
