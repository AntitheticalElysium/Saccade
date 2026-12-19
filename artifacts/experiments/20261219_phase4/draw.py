"""Do the natural-tape effects survive sampling the whole scene and then four conditional glimpse steps?"""

import canonical  # noqa: F401
from replay import R, S, M, E, MM, T, DEV, RUN, ROOT, SEED, gpu_check, data, torch, np, gen, todev, C
from grade import estimates
import json, time


@torch.no_grad()
def batch(m, h, x, rows, seed):
    t = rows["t"].astype(int)
    f = R.memory(x, t)
    if f.evt.numel() > 44000 and len(t) > 1:
        return np.concatenate([batch(m, h, x, c, seed + 17 + j) for j, c in enumerate(np.array_split(rows, 2))])
    n = len(t)
    ctx = R.context(m, x, f.t, True, seed + 1)
    den = m.denoiser
    ladder, e, d = M.shortcut_ladder(m.cfg)
    assert len(ladder) == 4
    with T.autocast(DEV, m.cfg):
        item = S.expand(f, 2)
        h.inputs(item)
        p, v = R.predict(m, S.multiply(ctx, 2), item, h, R.random_noise(2 * n, seed + 7), steps=4)
        a = S.expand(f, 4)
        h.inputs(a)
        ctx = S.multiply(ctx, 4)
        ctr = m.belief.memory(ctx["bp"]), ctx["record"]
        rng = gen(seed + 38)

        def both(z):
            return z.repeat(2, *([1] * (z.ndim - 1)))

        pc, vc = (both(z) for z in M.context_noise((p[:, None], v[:, None]), 0.875, rng))
        g = both(torch.randn(2 * n, 1, 9, 64, device=DEV, generator=rng))
        q = C.CENTRES.to(DEV)[todev(rows["q"]).long()].repeat(4, 1)
        truth = M.crop(x.rgb[a.t], q)
        latent = m.perception.sharp(truth).float()
        image = M.cell_pixels(truth)
        std = den.place.inject

        def selective(i, z, r):
            r = r.clone()
            r[2 * n :, :, 81:90] = 0
            return std(i, z, r)

        den.place.inject = selective
        try:
            for s, tau in ladder:
                code = (
                    torch.full_like(ctx["cmd"], M.shortcut_code(7, 3, 8)),
                    torch.full_like(ctx["cmd"], M.shortcut_code(s, e, 8)),
                )
                out = den.step(
                    (pc, g, vc),
                    code,
                    ctx["cmd"],
                    ctr,
                    q[:, None],
                    ctx["cache"],
                    place=R.Hooks(a, h, q[:, None]),
                    pos=ctx["pos"],
                )[0]
                assert torch.equal(out[0][: 2 * n], out[0][2 * n :]) and torch.equal(
                    out[2][: 2 * n], out[2][2 * n :]
                )
                g = g + (out[1].float().clamp(-3, 3) - g) / (1 - tau) * d
        finally:
            del den.place.inject
        light = both(v)
        cells = M.window(q)
        mean, logs = m.pixels(m.tsp.reconstruct(g[:, 0].to(latent.dtype), light, cells), light, cells)
        mse = (mean.float() - image.float() / 127.5 + 1).square().mean((1, 2))
        err = (g[:, 0] - latent).square().mean((1, 2))
        nll = M.pixel_nll(mean, logs, image).float().mean((1, 2))

        def spread(z):
            y = z.float().unflatten(0, (2, 2, n))
            return (y - y.flip(1)).flatten(0, 2).square().flatten(1).mean(1)

        # Paired Euclidean energy score with two samples (finite-sample, unbiased cross term).
        def energy(z, target):
            return (z.float() - target.float()).flatten(1).square().mean(1).sqrt() - 0.5 * spread(z).sqrt()

        result = torch.stack(
            [
                mse,
                err,
                nll,
                spread(mean),
                spread(g[:, 0]),
                energy(mean, image.float() / 127.5 - 1),
                energy(g[:, 0], latent),
            ],
            -1,
        )
        assert torch.isfinite(result).all()
        return result.view(2, 2, n, 7).permute(2, 1, 0, 3).cpu().numpy()


def summarize():
    z = np.load(ROOT / "draw.npz")
    s = z["sites"]
    err = z["errors"].astype(float).mean(1)
    out = {}
    for label, tags in [
        ("ordinary", ["4", "8", "32", "64", "128"]),
        ("returns", ["return", "cross"]),
        ("change", ["change"]),
        ("later", ["later"]),
    ]:
        mask = np.isin(s["tag"], tags)
        data = {}
        for j, key in enumerate(["pixel", "latent", "nll", "rgb_spread", "g_spread", "rgb_energy", "g_energy"]):
            y = err[mask, :, j]
            data[key] = y[:, 0]
            data[key + "_reduction"] = y[:, 0] - y[:, 1]
        out[label] = estimates(s["w"][mask], data)
        print(
            label,
            out[label]["pixel_reduction"],
            out[label]["latent_reduction"],
            out[label]["rgb_energy_reduction"],
        )
    (ROOT / "draw.json").write_text(json.dumps(out, indent=1) + "\n")


@torch.no_grad()
def run():
    gpu_check()
    torch.cuda.set_per_process_memory_fraction(0.44)
    rows = np.load(ROOT / "sites.npz")["sites"]
    m, h, *_ = E.models(E.OUT / "final_1800.pt")
    res = []
    start = time.monotonic()
    for w in np.unique(rows["w"]):
        if w % 6 == 0:
            gpu_check()
        path = RUN / f"draw{w}.npy"
        if not path.exists():
            x = data(int(w), m)
            x.bp = E.beliefs(m, x, MM.Experience(x, x.z))[0]
            arr = batch(m, h, x, rows[rows["w"] == w], SEED + 800000 + int(w) * 733)
            np.save(path, arr)
        res.append(np.load(path))
        if w % 12 == 0:
            print(
                w,
                round(time.monotonic() - start, 2),
                int(torch.cuda.max_memory_allocated() / 2**20),
                flush=True,
            )
    np.savez_compressed(ROOT / "draw.npz", errors=np.concatenate(res), sites=rows)
    summarize()


if __name__ == "__main__":
    run()
