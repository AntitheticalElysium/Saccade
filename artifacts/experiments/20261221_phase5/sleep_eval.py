"""Independent target draws and motion-consistent recent contexts. No selective changes to the network."""

from panels import *
from importlib import import_module
import inspect

MODES = ["legacy", "legacy_empty", "label", "label_empty", "live", "live_empty"]


def recent(m, x, o, t, stored, label, inject):
    h = stored
    # Use identical random histories at all three settings.
    world = x.g * 24 + x.j
    seed = 1120000 + world * 50
    if not label:
        return R.context(m, h, gpu(t), True, seed)
    if inject:
        times = (t[:, None] + np.arange(-8, 0)).reshape(1, -1)
        hook = SpatialRun(m, o.db, [x], times, h.fix[gpu(times.reshape(-1, 8))])
    else:
        hook = None
    code = inspect.getsource(R.context)
    assert "M.shortcut_code(7, 2," in code and "blk(tok, condition, *args)" in code
    code = code.replace("M.shortcut_code(7, 2,", "M.shortcut_code(7, 3,").replace(
        "blk(tok, condition, *args)",
        "blk(tok, condition, *args, place=None if hook is None else (lambda z:hook(j,z)))",
    )
    env = dict(vars(R), hook=hook)
    exec(code, env)
    return env["context"](m, h, gpu(t), True, seed)


@torch.no_grad()
def main():
    setup()
    import_module("artifacts.experiments.20261221_phase5.replay").fix()
    m = getarm("joint")
    case = dict(np.load(ROOT / "cases.npz"))
    begin = time.monotonic()
    import exchange

    swap = exchange.Swap(m)
    folder = RUN / "sleep_diagnostics"
    folder.mkdir(exist_ok=True)
    for world in range(216, 312):
        rows = (case["kind"] == "sleep") & (case["world"] == world)
        t = case["t"][rows]
        dest = folder / f"{world}.npz"
        if dest.exists() and (swap.folder / f"{world}.npz").exists():
            continue
        g, j = divmod(world, 24)
        x = lane(g, j, HIST)
        o = history(m, [x], visual=True, L=256)
        swap.run(world, m, x, o, case)
        if not len(t) or dest.exists():
            continue
        r = o.db.rows
        h = NS(
            n=x.n,
            p=r["p"][0],
            g=r["g"][0],
            v=r["v"][0],
            fix=r["fix"][0],
            pos=r["pos"][0],
            first=gpu(x.ix.first),
            prev=gpu(x.prev).long(),
            bp=o.bp[0],
        )
        # Three independent 4-draw blocks per case.
        draws = [
            [R.random_noise(4, 739175 + 50000 * world + int(stamp) + block * 20000000) for stamp in t]
            for block in range(3)
        ]
        ahead = [
            tuple(torch.stack([u[k] for u in block], 1).flatten(0, 1) for k in range(2)) for block in draws
        ]
        target = h.p[gpu(t)].float()
        old = h.p[gpu(t) - 1].float()
        output = []
        for label, inject in [(False, False), (True, False), (True, True)]:
            ctx = judge.multiply(recent(m, x, o, t, h, label, inject), 4)
            rd = SpatialRun(m, o.db, [x], np.tile(t, 4)[None], ctx["fix"])
            for runner in [rd, None]:
                samples = []
                for noise in ahead:
                    with T.autocast(dev, m.cfg):
                        p, v = roll(m, ctx, noise, runner)
                    pred = p.view(4, len(t), 81, 16)
                    mse = (pred - target).square().mean((2, 3))
                    last = (pred - old).square().mean((2, 3))
                    diff = old - target
                    ratio = ((pred - target) * diff).mean((2, 3)) / (
                        diff.square().mean((1, 2)).clamp_min(1.0e-7)
                    )
                    samples.append(torch.stack([mse, last, ratio], -1).cpu().numpy())
                output.append(np.concatenate(samples))
        y = np.stack(output).transpose(2, 0, 1, 3)
        assert np.isfinite(y).all()
        np.savez_compressed(dest, t=t, world=np.repeat(world, len(t)), score=y)
        del o, h, r, x, rd
        if world % 4 == 0:
            print("sleep", world, round(time.monotonic() - begin, 1), flush=True)
    exchange.grade()
    grade()


def grade():
    parts = [dict(np.load(p)) for p in sorted((RUN / "sleep_diagnostics").glob("*.npz"))]
    a = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    y = a["score"].astype(float)
    assert y.shape == (380, 6, 12, 3)
    code = a["world"] - 216
    n = np.bincount(code, minlength=96)
    w = np.random.default_rng(227801).multinomial(96, np.full(96, 1 / 96), 10000)

    def meter(v):
        v = v.mean(1)
        b = w @ np.bincount(code, v, minlength=96) / (w @ n)
        return dict(mean=v.mean(), ci=np.quantile(b, [0.025, 0.975]).tolist())

    data = {}
    for i, k in enumerate(MODES):
        a0 = y[:, i, :, 0]
        data[k] = dict(
            mse=meter(a0),
            large_draw=meter(a0 > 0.1),
            large_sites=int((a0.mean(1) > 0.1).sum()),
            awake=meter(y[:, i, :, 1] < a0),
            toward_old=meter(y[:, i, :, 2]),
        )
        print(k, data[k]["mse"], data[k]["large_sites"])
    for i, j in ((0, 1), (2, 3), (4, 5), (4, 3), (2, 0), (4, 2), (5, 3)):
        d = y[:, i] - y[:, j]
        label = MODES[i] + "-vs-" + MODES[j]
        data[label] = dict(
            mse=meter(d[:, :, 0]),
            toward_old=meter(d[:, :, 2]),
            large_draw=meter((y[:, i, :, 0] > 0.1).astype(float) - (y[:, j, :, 0] > 0.1)),
        )
        print(label, data[label]["mse"])
    np.savez_compressed(ROOT / "sleep.npz", **a)
    (ROOT / "sleep.json").write_text(json.dumps(data, indent=1) + "\n")


if __name__ == "__main__":
    main()
