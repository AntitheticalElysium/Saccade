"""All 49 possible current looks, with an identical future probe and noise. Match the release and training paths."""

from .common import CPU, Data, GC, M, OUT, make, np, save, time, torch
from .decision import choices


@torch.no_grad()
def main():
    data = Data()
    pairs = choices(data)
    m, cfg, ctl = make()
    den = m.denoiser
    tc = cfg["edm"]["shortcut"]["context_signal"]
    tau = tc / den.k_max
    qcode = M.shortcut_code(tc, den.k_max.bit_length() - 1, den.k_max)
    test = np.load(OUT / "decision.npz")
    observed = test["actual"]
    start = time.monotonic()
    # 128 natural interior roots, plus 32 ending windows. The ending diagnostic is outside the visual gate.
    for j in range(256, 416, 4):
        name = f"visual{j:03d}"
        if (OUT / (name + ".npz")).exists():
            continue
        part = pairs[j : j + 4]
        n = len(part)
        t = 32
        c = data.gather([(i, z - t) for i, z in part], t + 2, seed=141617)
        obs = m.perception(c["frames"], c["fixation"])
        ri, rs = m.record.scan(obs.p, c["first"], m.record.zero(n, CPU))
        b = m.belief
        h = b.percept_embed(obs, rs)
        tokens = b.tokens(h, c["reward"], c["terminated"], c["action"])
        y, carry = b(tokens[:, : 2 * t], b.initial(n, CPU))
        y2, _ = b(tokens[:, 2 * t : 2 * t + 2], carry)
        bp = torch.cat((torch.zeros_like(y[:, :1]), y[:, 1::2], y2[:, 1:2]), 1)
        bm = b.memory(bp)

        # Fixed context weights. Targets t and t+1 cannot already read a write from t.
        def pad(x):
            return torch.cat([x[:, :1].expand(-1, 8, *x.shape[2:]), x], 1)

        valid = pad(c["valid"])
        valid[:, :8] = False
        mem = den.place
        run = mem.run(
            mem.empty(n, 8, CPU), pad(c["position"]), pad(c["ts"]), pad(obs.fix), pad(c["episode"]), valid, 8
        )
        M.place_context(
            den,
            tuple(pad(z) for z in obs.parts()),
            pad(c["prev_action"]),
            (pad(bm), pad(ri)),
            pad(obs.fix),
            pad(c["episode"]),
            valid,
            run,
            cfg,
            torch.Generator().manual_seed(285421 + j),
            pos=pad(c["position"]),
        )
        reads = {i: x[:, 8:] for i, x in run.reads.items()}
        gen = torch.Generator().manual_seed(617209 + j)
        pc, vc = M.context_noise((obs.p, obs.v), tau, gen)
        ng = (1 - tau) * torch.randn(obs.g.shape, generator=gen)
        probe = torch.randint(49, (n,), generator=gen)
        px = (pc, ng + tau * obs.g, vc)
        past = slice(t - 8, t)
        ids = torch.arange(n)
        ts = torch.full((n,), t)
        results = {}
        for include in [False, True]:
            pr = M.PlaceReads(mem, {i: z[:, past] for i, z in reads.items()}) if include else None
            cache = GC.prefix_cache(
                den,
                tuple(v[:, past] for v in px),
                torch.full((n, 8), qcode),
                c["prev_action"][:, past],
                (bm[:, past], ri[:, past]),
                obs.fix[:, past],
                pr,
                c["position"][:, past],
            )
            work = []
            for windows in torch.arange(49).split(7):

                def spread(z):
                    return z.repeat_interleave(len(windows), 0)

                def now(fix):
                    return GC.take_reads(mem, reads, ids, ts, spread, fix)

                def then(fix):
                    return GC.take_reads(mem, reads, ids, ts + 1, spread, fix)

                y = GC.scores(
                    m,
                    cfg,
                    obs,
                    c,
                    ri,
                    rs,
                    ids,
                    ts,
                    windows.expand(n, -1),
                    probe,
                    915140 + j,
                    (pc[:, t : t + 1], ng[:, t : t + 1], vc[:, t : t + 1]),
                    (bm[:, t : t + 1], ri[:, t : t + 1]),
                    cache,
                    carry,
                    now if include else None,
                    then if include else None,
                )
                work.append(y)
            credit = torch.cat(work, 1).numpy()
            np.testing.assert_allclose(credit[:, :, 0], observed[j : j + n].sum(2), atol=0.002, rtol=0.002)
            results["with_store" if include else "without_store"] = credit
        np.testing.assert_array_equal(results["with_store"][:, :, 0], results["without_store"][:, :, 0])
        save(name, **results, probe=probe, idx=np.arange(j, j + n))
        if (j - 256) % 8 == 0:
            print(j + n - 256, round(time.monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    main()
