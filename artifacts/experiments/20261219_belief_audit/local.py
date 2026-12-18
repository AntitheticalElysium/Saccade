"""A high-strength stress test of the conditioning channels. Never train any weights."""

from archive import ROOT, RUN, HISTORY, save, Boot, decode, digit
from delivery import donors
import sys
import time
from beliefs import E, R, DEV, torch, T, load, np


def contexts(x, m, at, seed, bank, y, raw):
    ts = torch.tensor([at], device=DEV)
    ix = np.arange(at - 8, at)
    base = x.p[ix, 65].clone()
    assert int(x.d["first"][at]) <= min(ix)
    results = {}
    factual = R.context(m, x, ts, True, seed)
    results["base"] = factual
    levels = {"mimic": [y - 1] * 8, "sham": raw[ix], "control": [y - 2] * 8}
    latest = torch.arange(at - 8, at + 1, device=DEV)
    mat = R.records(x, m, latest)
    orig = R.records

    def fixed(_, model, times):
        assert torch.equal(times, latest)
        return mat

    try:
        for k, nums in levels.items():
            for j, t in enumerate(ix):
                v, p = bank[65, int(nums[j])]
                who = np.square(v - x.raw["v"][t].astype(float)).sum(1).argmin()
                x.p[t, 65] = torch.tensor(p[who], device=DEV)
            results[k] = R.context(m, x, ts, True, seed)
            if k == "mimic":
                R.records = fixed
                results["visual_cache"] = R.context(m, x, ts, True, seed)
                R.records = orig
                results["target_record"] = dict(factual, record=results[k]["record"])
                current = orig(x, m, latest)
                x.p[ix, 65] = base
                R.records = lambda *args: current
                combo = R.context(m, x, ts, True, seed)
                R.records = orig
                results["cache_records"] = dict(combo, record=factual["record"])
                results["both_records"] = combo
    finally:
        R.records = orig
        x.p[ix, 65] = base
    return results


def probe(m, h, x, t, after, raw, bank):
    args = contexts(x, m, t, 1120000 + x.world * 50, bank, after, raw)
    f = R.memory(x, [t])
    noise = E.S.randoms([t], x.world, 4)
    goal = x.p[t, 65].float()

    def predict(ctx, n):
        g = E.S.expand(f, n)
        c = E.S.multiply(ctx, n)
        with T.autocast(DEV, m.cfg):
            h.inputs(g)
            p, _ = R.predict(m, c, g, h, tuple(v[:n] for v in noise), steps=4)
        return p[:, 65]

    # Optimise an input for two noise seeds. No trainable parameter or loop state changes.
    current = args["base"]
    q = current["bp"].clone().detach()
    bp = q.clone()
    radius = q.norm()

    def project(v, r):
        delta = v - q
        return q + delta * (radius * r / delta.norm().clamp_min(1.0e-10)).clamp(max=1)

    for _ in range(12):
        bp = bp.detach().requires_grad_()
        pred = predict(dict(current, bp=bp), 2)
        loss = (pred - goal).square().mean()
        g = torch.autograd.grad(loss, bp)[0]
        assert torch.isfinite(g).all()
        bp = project(bp.detach() - radius * 0.05 * g / g.norm().clamp_min(1.0e-9), 0.50)
    args["prior10"] = dict(current, bp=project(bp, 0.10))
    args["prior50"] = dict(current, bp=bp)
    with torch.no_grad():
        out = torch.stack([predict(v, 4) for v in args.values()])
    return dict(
        arms=list(args),
        pred=out.cpu().numpy(),
        norm=float((bp - q).norm() / radius),
        seen=int(x.look[t - 8 : t, 65].sum()),
    )


def run():
    m, h, *_ = load()
    d = np.load(ROOT / "delivery.npz")
    which = (d["tag"] == "drink") & (np.minimum(d["before"] + 1, 9) != d["after"])
    bank = donors()
    tic = time.monotonic()
    for w in np.unique(d["world"][which]):
        path = RUN / f"local{w}.npz"
        if path.exists():
            continue
        x = R.device(R.data(int(w)))
        x.model = m
        x.bp = torch.tensor(np.load(RUN / f"bp{w}.npy", mmap_mode="r")[0].copy(), device=DEV)
        lab = np.load(HISTORY / "run" / f"logged{w // 24}.npz")
        r = np.full(x.n, -1)
        r[lab["time"][w % 24]] = lab["raw"][w % 24]
        take = np.where(which & (d["world"] == w))[0]
        results = []
        for i in take:
            t = int(d["t"][i]) + 1
            assert (r[t - 8 : t] >= 0).all()
            res = probe(m, h, x, t, int(d["after"][i]), r, bank)
            assert np.array_equal(res["pred"][0], d["pred"][i, 0])
            results.append(res)
        print(
            w,
            len(results),
            round(time.monotonic() - tic, 1),
            round(torch.cuda.max_memory_allocated() / 2**20),
            flush=True,
        )
        np.savez_compressed(
            path,
            index=take,
            arms=results[0]["arms"],
            **{k: np.stack([r[k] for r in results]) for k in ("pred", "norm", "seen")},
        )
        del x


def summary():
    d = np.load(ROOT / "delivery.npz")
    if "--report" in sys.argv:
        z = dict(np.load(ROOT / "local.npz"))
    else:
        frames = [dict(np.load(f)) for f in sorted(RUN.glob("local*.npz"))]
        z = {k: np.concatenate([r[k] for r in frames]) if k != "arms" else frames[0][k] for k in frames[0]}
        np.savez_compressed(ROOT / "local.npz", **z)
    idx = z["index"]
    assert len(idx) == 71
    truth = d["truth"][idx]
    target = d["after"][idx]
    pred = digit(decode(), d["slot"][idx], z["pred"])
    mse = np.square(z["pred"] - truth[:, None, None]).mean(-1)
    correct = pred == target[:, None, None]
    out = dict(
        n=len(idx),
        worlds=np.unique(d["world"][idx]),
        prior_size=np.percentile(z["norm"], [0, 50, 100]),
        gazed=int((z["seen"] > 0).sum()),
    )
    for k, mask in [("all", np.ones(len(idx), bool)), ("unseen", z["seen"] == 0)]:
        if not mask.any():
            continue
        b = Boot(d["world"][idx][mask])
        tab = out[k] = {}
        for i, name in enumerate(z["arms"]):
            held = correct[mask, i, 2:].mean(-1)
            base = correct[mask, 0, 2:].mean(-1)
            tab[name] = dict(
                n=int(mask.sum()),
                opt=float(correct[mask, i, :2].mean()),
                held=float(held.mean()),
                diff=b.estimate(held - base),
                mse=float(mse[mask, i, 2:].mean()),
                total=float(correct[mask, i].mean()),
            )
    save("local", out)
    print({k: [round(v["opt"], 3), round(v["held"], 3), round(v["mse"], 3)] for k, v in out["all"].items()})


if __name__ == "__main__":
    if "--report" not in sys.argv:
        run()
    summary()
