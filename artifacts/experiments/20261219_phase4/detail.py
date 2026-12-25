"""Post hoc localization: force a prior look or miss. Hold Mamba fixed and switch only the spatial route."""

from replay import (
    ROOT,
    RUN,
    E,
    R,
    T,
    MM,
    M,
    S,
    DEV,
    SEED,
    gpu_check,
    data,
    torch,
    np,
    encode,
    gen,
    sharp,
    archive,
    C,
    gpu,
)
from grade import estimates
import time, json

ARMS = ["hit", "miss", "hit_location", "hit_value", "hit_no_direct", "miss_no_direct", "empty"]


def sample(m, h, x, site, j):
    s, t, q = (int(site[i]) for i in ("s", "t", "q"))
    seed = SEED + 10000 * x.world + 100 * j
    assert t - s > 8
    loc = C.CENTRES.to(DEV)[gpu([int(site["h"]), int(site["j"])])]
    # Matched source noise. Preserve the selected controller in every other slot.
    with T.autocast(DEV, m.cfg):
        g = m.perception.sharp(M.crop(x.rgb[s].expand(2, -1, -1, -1), loc))
        v = torch.stack(
            [
                encode.project(m, x.p[s : s + 1], g[i : i + 1], x.v[s : s + 1], loc[i : i + 1], gen(seed + 90))[
                    0
                ][0].transpose(0, 1)
                for i in range(2)
            ]
        )
        target = m.perception.sharp(M.crop(x.rgb[t : t + 1], C.CENTRES.to(DEV)[q : q + 1])).float()
    f = R.memory(x, [t])
    ctx = R.context(m, x, f.t, True, seed + 11)
    results = []
    # The location bit at the earlier write is the only key feature that changes.
    for ids in torch.arange(7, device=DEV).split(7 if len(f.evt) < 14500 else 1):
        b = len(ids)
        at = ids.repeat(2)
        obs = gpu([0, 1, 0, 1, 0, 1, 1])[at]
        val = gpu([0, 1, 1, 0, 0, 1, 1])[at]
        item = archive(x, f, s, loc, v, obs)
        item.x.val[x.n :] = v[val]
        c = S.multiply(ctx, 2 * b)
        std = m.denoiser.place.inject

        def gated(i, z, r):
            active = (at != 6)[:, None, None, None]
            phys = r[:, :, :81] * active
            fine = r[:, :, 81:90] * (at < 4)[:, None, None, None]
            return std(i, z, torch.cat([phys, fine, r[:, :, 90:] * active], 2))

        m.denoiser.place.inject = gated
        saved = []

        def hook(module, args, output):
            saved.extend(output)

        def capture(module, args):
            saved.append(args[0][..., :64])

        a = m.pixels.register_forward_hook(hook)
        d = m.tsp.rec.register_forward_pre_hook(capture)
        try:
            with T.autocast(DEV, m.cfg):
                h.inputs(item)
                ll = sharp(m, x, t, q, seed + 3, h, c, item, 2 * b)
        finally:
            a.remove()
            d.remove()
            del m.denoiser.place.inject
        latent, mean, sigma = saved
        raw = M.cell_pixels(M.crop(x.rgb[t : t + 1], C.CENTRES.to(DEV)[q : q + 1])).float() / 127.5 - 1
        mse = (mean.float() - raw).square().mean((1, 2))
        e = (latent.float() - target).square().mean((1, 2))
        values = [ll, mse, e, sigma.float().flatten(1).mean(1)]
        results.append(torch.stack([a.view(2, b) for a in values], -1))
    return torch.cat(results, 1).cpu().numpy()


def summary():
    f = dict(np.load(ROOT / "detail.npz"))
    z = f["result"].astype(float).mean(1)
    tag = f["sites"]["tag"]
    out = {}
    for name, mask in [
        ("all_return", tag != "change"),
        ("change", tag == "change"),
        ("same", tag == "return"),
        ("earlier", tag == "cross"),
    ]:
        data = {}
        for i, k in enumerate(["log", "pixel", "latent", "log_scale"]):
            a, b, c, d, e, g, o = z[mask, :, i].T
            data.update(
                {
                    k + "_" + arm: q
                    for arm, q in [
                        ("miss", b),
                        ("hit", a),
                        ("no_direct", g),
                        ("empty", o),
                        ("target", a - b),
                        ("location", c - b),
                        ("content", d - b),
                        ("target_no_direct", e - g),
                        ("direct", a - e),
                        ("miss_direct", b - g),
                        ("target_over_empty", a - o),
                        ("miss_over_empty", b - o),
                    ]
                }
            )
        out[name] = estimates(f["sites"]["w"][mask], data)
        print(
            name,
            [
                (q, np.round(out[name][q], 7).tolist())
                for q in [
                    "log_target",
                    "log_location",
                    "log_content",
                    "log_target_no_direct",
                    "pixel_target",
                    "latent_target",
                ]
            ],
        )
    (ROOT / "detail.json").write_text(json.dumps(out, indent=1) + "\n")


@torch.no_grad()
def run():
    gpu_check()
    torch.cuda.set_per_process_memory_fraction(0.44)
    m, h, *_ = E.models(E.OUT / "final_1800.pt")
    z = np.load(ROOT / "sites.npz")["sites"]
    rows = []
    start = time.monotonic()
    for w in np.unique(z["w"]):
        if w % 6 == 0:
            gpu_check()
        path = RUN / f"detail{w}.npy"
        if not path.exists():
            x = data(int(w), m)
            x.bp = E.beliefs(m, x, MM.Experience(x, x.z))[0]
            v = [sample(m, h, x, r, j) for j, r in enumerate(z[z["w"] == w]) if r["c"] >= 0]
            assert np.isfinite(v).all()
            np.save(path, np.stack(v))
        rows.append(np.load(path))
        if w % 12 == 0:
            print(
                w,
                round(time.monotonic() - start, 2),
                int(torch.cuda.max_memory_allocated() / 2**20),
                flush=True,
            )
    np.savez_compressed(ROOT / "detail.npz", result=np.concatenate(rows), sites=z[z["c"] >= 0], arms=ARMS)
    summary()


if __name__ == "__main__":
    run()
