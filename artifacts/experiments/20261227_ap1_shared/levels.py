"""Does the first monitor gap arise through reading places or even without reading?

An independent CPU sample restricted to the first 64 observations of
one-life monitor episodes. Actual learned percept targets. Same map, time,
inputs, fixation, and noise per pair. It is a narrower diagnostic, not a
reproduction of the 4,000 original monitor windows.
"""

import sys, dataclasses, time, json
import numpy as np
from spatial_read import context
from forecast import R, D, REVIEW


def measure(role, age, n):
    torch, data, TR, J, m, cfg = context("cpu", role, age)
    import saccade.model as M

    episodes = [e for e in data.load_split(cfg)["monitor"] if not e.world and e.T >= 64]
    ix = np.random.default_rng(73111).permutation(len(episodes))[:n]
    assert len(ix) == n
    k = cfg["shortcut"]["k_max"]
    levels = torch.arange(k)
    signal_size = k.bit_length() - 1
    dest = R / f"levels_{role}_{age}"
    dest.mkdir(exist_ok=True)
    pieces = tuple(["p", "g", "v"])
    t0 = time.monotonic()
    with torch.no_grad():
        for h, j in enumerate(ix):
            path = dest / f"{h:03d}.npz"
            if path.exists():
                continue
            ep = dataclasses.replace(episodes[j], T=63)
            torch.manual_seed(20261227 + h)
            life, st = J.life(m, cfg, [ep], [114, int(j), h])
            c, pe = life["c"], life["P"]
            assert c["first"].sum() == 1
            hits = []
            for t in [19, 38, 62]:
                sl = slice(t - 8, t + 1)
                nT = t - sl.start + 1
                rep = lambda x: x[:, sl].expand(k, *x[:, sl].shape[1:])
                gen = torch.Generator().manual_seed(911 * int(j) + t)
                x = tuple(rep(a).contiguous() for a in pe.parts())
                eps = tuple(torch.randn(a.shape, generator=gen) for a in x)
                sg = torch.full((k, nT), cfg["shortcut"]["context_signal"], dtype=torch.long)
                sg[:, -1] = levels
                row = torch.arange(sl.start, sl.stop).expand(k, -1)
                memory = (m.belief.memory(rep(life["before"])), rep(life["record"]).float())
                raw = []
                for mode in ("own", "none"):
                    actual = rep(c["world"])
                    world = actual if mode == "own" else torch.full_like(actual, -1)
                    run = M.PlaceRun(
                        m.denoiser.place,
                        st,
                        torch.zeros_like(row),
                        row + 8,
                        rep(c["position"]),
                        world,
                        rep(c["episode"]),
                        st.t,
                    )
                    seen = []
                    hook = m.denoiser.register_forward_hook(lambda mod, in_, out: seen.append(out))
                    try:
                        oracle = M.shortcut_loss(
                            m.denoiser,
                            x,
                            rep(c["prev_action"]),
                            memory,
                            rep(c["fixation"]),
                            rep(c["episode"]),
                            rep(c["valid"]),
                            rep(c["position"]),
                            cfg["shortcut"],
                            torch.zeros(k, dtype=torch.bool),
                            False,
                            [(sg, torch.full_like(sg, signal_size))] * 2,
                            eps,
                            run,
                        )
                    finally:
                        hook.remove()
                    assert len(seen) == 1
                    ramp = 0.1 + 0.9 * levels.float() / k
                    # The denominator is the full target for every component.
                    width = sum(o[0, -1].numel() for o in x)
                    shares = torch.stack(
                        [
                            ramp * (o[:, -1].float() - y[:, -1]).square().flatten(1).sum(-1) / width
                            for y, o in zip(x, seen[0])
                        ],
                        1,
                    )
                    torch.testing.assert_close(shares.sum(1), oracle[:, -1], rtol=1.0e-5, atol=1.0e-7)
                    raw.append(shares.numpy())
                hits.append(np.asarray(raw))
            with path.with_suffix(".tmp").open("wb") as g:
                np.savez_compressed(g, episode=ep.key, score=hits, xy=c["fixation"].numpy(), parts=pieces)
            path.with_suffix(".tmp").replace(path)
            data.shard.cache_clear()
            print(role, age, h + 1, n, round(time.monotonic() - t0, 2), flush=True)
    assert not torch.cuda.is_initialized()


def gather(role, age, n):
    src = R / f"levels_{role}_{age}"
    values = []
    subjects = []
    for i in range(n):
        with np.load(src / f"{i:03d}.npz") as f:
            values.append(f["score"])
            subjects.append([str(f["episode"]), f["xy"].tolist()])
    z = np.asarray(values, dtype=float)
    assert z.shape == (n, 3, 2, 8, 3) and np.isfinite(z).all()
    return z, subjects


def summary(a, b, age, n):
    sys.path.insert(0, str(REVIEW))
    from paired import estimate

    x, ids = gather(a, age, n)
    y, ids0 = gather(b, age, n)
    assert ids == ids0
    subgroups = {"all": slice(None), "lowest": slice(0, 1), "middle": slice(1, 6), "highest": slice(6, 8)}
    out = dict(new=a, reference=b, age=age, n=n, steps=[19, 38, 62])
    for name, t in subgroups.items():
        tab = out[name] = {}
        for k, z in [("periphery", 0), ("fine", 1), ("lighting", 2), ("total", None)]:
            u, v = [(w[:, :, :, t, z] if z is not None else w[:, :, :, t].sum(-1)).mean((1, 3)) for w in (x, y)]
            row = [
                u[:, 0],
                v[:, 0],
                u[:, 0] - v[:, 0],
                u[:, 1],
                v[:, 1],
                u[:, 1] - v[:, 1],
                u[:, 0] - v[:, 0] - (u[:, 1] - v[:, 1]),
            ]
            labels = ("own", "base", "difference", "off", "off_base", "difference_off", "difference_of_differences")
            val = tab[k] = dict(zip(labels, estimate(row, np.arange(n))))
            if name == "all":
                print(
                    a,
                    b,
                    age,
                    n,
                    k,
                    "gap",
                    np.round(val["difference"], 7),
                    "off",
                    np.round(val["difference_off"], 7),
                )
    (D / f"levels_{a}_{b}_{age}_{n}.json").write_text(
        json.dumps(out, indent=1, default=lambda v: v.tolist()) + "\n"
    )


if __name__ == "__main__":
    if sys.argv[1] == "report":
        summary(sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]))
    else:
        measure(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
