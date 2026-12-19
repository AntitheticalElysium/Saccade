"""Does blocking only the direct place injection to the fine tokens help on natural, unmodified tapes?"""

import canonical  # noqa: F401 - select AP1 context timing and separate artifacts
from replay import R, S, M, E, MM, T, DEV, RUN, ROOT, torch, np, SEED, gpu_check, C, todev, gen, data
from grade import estimates
import json, time


@torch.no_grad()
def batch(m, x, h, rows, seed):
    ts = rows["t"].astype(int)
    f = R.memory(x, ts)
    if f.evt.numel() > 38000 and len(ts) > 1:
        return np.concatenate(
            [batch(m, x, h, w, seed + 13 * (j + 1)) for j, w in enumerate(np.array_split(rows, 2))]
        )
    n = len(ts)
    g = S.expand(f, 6)
    ctx = S.multiply(R.context(m, x, f.t, True, seed + 1), 6)
    arms = torch.arange(3, device=DEV).repeat_interleave(n * 2)
    std = m.denoiser.place.inject

    def switched(i, z, r):
        coarse = (arms != 2)[:, None, None, None]
        fine = (arms == 0)[:, None, None, None]
        return std(i, z, torch.cat([r[:, :, :81] * coarse, r[:, :, 81:90] * fine, r[:, :, 90:] * coarse], 2))

    m.denoiser.place.inject = switched
    try:
        with T.autocast(DEV, m.cfg):
            h.inputs(g)
            ns = tuple(z.repeat(3, *([1] * (z.ndim - 1))) for z in R.random_noise(2 * n, seed + 2))
            p, v = R.predict(m, ctx, g, h, ns, steps=4)
            assert torch.equal(p[: 2 * n], p[2 * n : 4 * n]) and torch.equal(v[: 2 * n], v[2 * n : 4 * n])
            cmd = ctx["cmd"]
            fx = C.CENTRES.to(DEV)[todev(rows["q"]).long()].repeat(6, 1)
            rng = gen(seed + 3)
            ns = []
            for j, x0 in enumerate([x.p[f.t].float(), x.g[f.t].float(), x.v[f.t].float()]):
                eps = torch.randn((2 * n, *x0.shape[1:]), generator=rng, device=DEV)
                inp = eps if j == 1 else 0.875 * x0.repeat(2, *([1] * (x0.ndim - 1))) + 0.125 * eps
                ns.append(inp[:, None].repeat(3, *([1] * x0.ndim)))
            ctr = m.belief.memory(ctx["bp"]), ctx["record"]
            code = tuple(torch.full_like(cmd, M.shortcut_code(a, b, 8)) for a, b in [(7, 3), (0, 2)])
            pred = m.denoiser.step(
                tuple(ns),
                code,
                cmd,
                ctr,
                fx[:, None],
                ctx["cache"],
                place=R.Hooks(g, h, fx[:, None]),
                pos=ctx["pos"],
            )[0][1][:, 0]
            crop = M.crop(x.rgb[g.t], fx)
            true = m.perception.sharp(crop).float()
            light = x.v[g.t].float()
            cell = M.window(fx)
            means, logs = m.pixels(m.tsp.reconstruct(pred, light, cell), light, cell)
            target = M.cell_pixels(crop)
            nll = M.pixel_nll(means, logs, target).float().mean((1, 2))
            mse = (means.float() - target.float() / 127.5 + 1).square().mean((1, 2))
            latent = (true - pred.float()).square().mean((1, 2))
            raw = (p.float() - x.p[g.t].float()).square().mean(2)
            key = todev(rows["c"]).long().clamp(min=0).repeat(6)
            focal = raw.gather(1, key[:, None]).squeeze(1)
            err = torch.stack([nll, mse, latent, raw.mean(1), focal], -1)
            assert torch.isfinite(err).all()
    finally:
        del m.denoiser.place.inject
    return err.view(3, 2, n, 5).permute(2, 1, 0, 3).cpu().numpy()


def summarize():
    z = np.load(ROOT / "transfer.npz")
    rows = z["sites"]
    s = z["errors"].astype(float)
    out = {}
    assert np.array_equal(s[:, :, 0, 3:], s[:, :, 1, 3:])
    for tag, tags in [
        ("ordinary", ["4", "8", "32", "64", "128"]),
        ("returns", ["return", "cross"]),
        ("change", ["change"]),
        ("later", ["later"]),
    ]:
        mask = np.isin(rows["tag"], tags)
        a = s[mask]
        vals = {}
        for j, k in enumerate(["nll", "pixel", "latent", "physical", "focal"]):
            if j == 4 and tag not in ["returns", "change"]:
                continue
            full, physical, empty = a[:, :, :, j].mean(1).T
            for key, arr in [
                ("full", full),
                ("reduction", full - physical),
                ("empty", empty),
                ("retained", empty - physical),
            ]:
                vals[k + "_" + key] = arr
        out[tag] = estimates(rows["w"][mask], vals)
        print(tag, out[tag]["nll_reduction"], out[tag]["pixel_reduction"], out[tag]["physical_retained"])
    (ROOT / "transfer.json").write_text(json.dumps(out, indent=1) + "\n")


@torch.no_grad()
def run():
    gpu_check()
    torch.cuda.set_per_process_memory_fraction(0.45)
    rows = np.load(ROOT / "sites.npz")["sites"]
    m, h, *_ = E.models(E.OUT / "final_1800.pt")
    results = []
    st = time.monotonic()
    for w in np.unique(rows["w"]):
        if w % 6 == 0:
            gpu_check()
        path = RUN / f"live{w}.npy"
        if not path.exists():
            x = data(int(w), m)
            x.bp = E.beliefs(m, x, MM.Experience(x, x.z))[0]
            a = batch(m, x, h, rows[rows["w"] == w], SEED + 400000 + int(w) * 273)
            np.save(path, a)
        results.append(np.load(path))
        if w % 12 == 0:
            print(
                w, round(time.monotonic() - st, 2), int(torch.cuda.max_memory_allocated() / 2**20), flush=True
            )
    np.savez_compressed(ROOT / "transfer.npz", errors=np.concatenate(results), sites=rows)
    summarize()


if __name__ == "__main__":
    run()
