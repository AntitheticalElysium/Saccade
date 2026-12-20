"""With the same coefficients and selection, change the acuity of the crop, including its correction to belief."""

from decisions import engines
from tape import guard, RUN, load, raw, C, sites, world, torch, save, SEEDS, np
from fovea import fine
import time, sys


@torch.no_grad()
def run():
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    m, _ = world()
    engines0 = engines(SEEDS)
    rows = sites("dev")
    ixall = np.flatnonzero(rows[:, 2] & 1 != 0)
    assert len(ixall) == 1009
    phy = torch.from_numpy(load("dev", "kv"))
    old = torch.from_numpy(raw("dev", "pre")).float()
    pos = torch.from_numpy(load("dev", "pos"))
    prev = torch.from_numpy(load("dev", "prev"))
    detail = torch.from_numpy(np.load(RUN / "blur_sharp.npy", mmap_mode="c"))
    bc = torch.from_numpy(np.load(RUN / "blur_corrected.npy", mmap_mode="c"))
    predictions = torch.zeros(len(SEEDS), len(ixall), 49, 17)
    elapsed = time.monotonic()
    for j in range(0, len(ixall), 8):
        if j % 160 == 0:
            guard()
            print("degraded step", j, round(time.monotonic() - elapsed, 2), flush=True)
        part = slice(j, j + 8)
        ix = torch.tensor(ixall[part])
        c = len(ix)

        def noise_at(i):
            origin = 8 * (i // 8)
            return torch.randn(
                min(len(rows) - origin, 8), 1, 9, 64, generator=torch.Generator().manual_seed(31633 + origin)
            )[i - origin]

        noise = torch.stack([noise_at(int(v)) for v in ix])
        g = 0.875 * detail[part].float() + 0.125 * noise
        kv = phy[ix]
        attention = fine(m.denoiser, kv, g, C.CENTRES[None].expand(c, -1, -1), pos[ix], prev[ix]).half()
        for k, motor in enumerate(engines0):
            z = motor.initial(kv, old[ix]).repeat_interleave(49, dim=0)
            result = motor.update(z, attention.flatten(0, 1), bc[part].flatten(0, 1).float())
            predictions[k // 2, part] += 0.5 * motor.logits(result)[:, 0].softmax(1).reshape(c, 49, 17)
    assert torch.isfinite(predictions).all()
    np.save(RUN / "blur_predictions.npy", predictions.numpy())
    print("all", time.monotonic() - elapsed, flush=True)


def grade():
    from judge import E, policies

    x = np.load(RUN / "decisions.npz")["branch"][:, E.ordinary].astype(float)
    v = np.load(RUN / "blur_predictions.npy").astype(float)
    use = E.demo[E.ordinary]
    np.testing.assert_allclose(v.sum(-1), 1, atol=1.0e-6)
    a = E.act[E.ordinary]
    goal = E.actual[E.ordinary]
    weights = policies(True)
    rows = np.arange(len(a))
    assert np.array_equal(E.ep[E.ordinary], rows)

    def summary(arr, mask):
        est = arr[:, mask].mean(-1)
        z = arr.mean(0)[mask]
        out = np.random.default_rng(43411).choice(z, (10000, len(z))).mean(1)
        return dict(
            n=len(z), est=[float(z.mean()), *np.quantile(out, [0.025, 0.975]).tolist()], fits=est.tolist()
        )

    def ll(d):
        return np.take_along_axis(np.log(d.clip(min=1e-20)), a[None, :, None, None], axis=-1)[..., 0]

    def pay(d):
        return np.einsum("senj,ej->sen", d, goal)

    out = {}
    for tag in ["intent", "plain", "uniform", "published", "control", "wrong", "layer"]:
        w = weights[tag][:, E.ordinary]
        integrate = lambda y: (w * y).sum(-1)
        ordinary = np.ones(len(a), bool)
        out[tag] = dict(
            logp=summary(integrate(ll(x) - ll(v)), use),
            reward=summary(integrate(pay(x) - pay(v)), ordinary),
            change_mode=summary(integrate(x.argmax(3) != v.argmax(3)), ordinary),
            tv=summary(integrate(0.5 * np.abs(x - v).sum(-1)), ordinary),
            demo_tv=summary(integrate(0.5 * np.abs(x - v).sum(-1)), use),
        )
        print(tag, out[tag]["logp"]["est"], out[tag]["reward"]["est"], out[tag]["change_mode"]["est"])
    save("detail", out)


if __name__ == "__main__":
    if "score" in sys.argv:
        grade()
    else:
        run()
