"""Compare matched training treatments over independent optimizer draws, on the same final-world contexts."""

from .base import A, C, OUT, HERE, np, measure, write
from .fit import MODES, SEEDS
from .creatures import grids


def report():
    d = C.Data()
    s = np.load(C.OUT / "decision.npz")
    z = np.load(C.OUT / "engine.npz")
    episodes = s["ep"]
    at = d.starts[episodes] + s["time"]
    labels = grids(d)[at]
    labels[:, 31] = 0
    xy = np.indices((7, 9)).reshape(2, -1).T
    window = np.abs(xy[None] - C.C.CENTRES.numpy()[:, None]).max(-1) <= 1
    a, b = np.nonzero(labels == 1)
    y = s["actual"].astype(float)
    future = A.load_parts("visual", 40)
    base = s["prob"][:, 5].astype(float)
    q0 = s["prob"][:, 9].astype(float)
    expected = z["reward"][:, 1:].mean(1)
    regret = expected.max(1)[:, None] - np.take_along_axis(expected, s["expected"].argmax(2), axis=1)
    eligible = np.ptp(expected, axis=1) > 1.0e-6
    baseline = C.read(HERE / "fit.json")
    report = {}
    samples = {}
    for name in ("served", "last", "uniform", *MODES):
        if name in MODES:
            post = []
            drift = []
            dev = []
            for seed in SEEDS:
                q = np.load(OUT / f"eye_{name}_{seed}.npz")
                post.append(q["probs"])
                tr = q["trajectory"].astype(float)
                drift.append((np.abs(tr[1:] - tr[:-1]).sum(2) * 0.5).mean())
                dev.append((np.abs(tr[1:] - base[None, 256:384]).sum(2) * 0.5).mean())
            probs = np.stack(post).astype(float)
        else:
            probs = dict(served=base, last=q0, uniform=np.ones_like(base) / 49)[name][None]
            drift = []
            dev = []
        pi = probs.mean(0)
        rows = {}

        def add(label, i, values, mask):
            select = values.shape[0]
            pred = (probs[:, i] * values[None]).sum(-1)
            assert pred.shape[-1] == select
            incumbent = (base[i] * values).sum(-1)
            uniform = values.mean(-1)
            rows[label] = dict(
                vs_published=measure(episodes[i], pred.mean(0), mask, incumbent),
                vs_uniform=measure(episodes[i], pred.mean(0), mask, uniform),
                seeds_vs_uniform=(pred[:, mask] - uniform[mask]).mean(1),
            )

        add("zombies", a, window[:, b].T, np.ones(len(a), bool))
        add("visual", slice(256, 384), future["with_store"][:128, :, 1], np.ones(128, bool))
        add("visual_no_bank", slice(256, 384), future["without_store"][:128, :, 1], np.ones(128, bool))
        add("all_reward", slice(None), y[..., 0], np.ones(len(episodes), bool))
        add("zero", slice(None), y[..., 0], (s["r"] == 0) & ~s["d"])
        add("nonzero", slice(None), y[..., 0], (s["r"] != 0) & ~s["d"])
        add("terminal", slice(None), y[..., 1], s["d"])
        add("continued", slice(None), y[..., 1], ~s["d"])
        add("decision", slice(0, 256), regret, eligible)
        rows["drift"] = drift
        rows["from_initial"] = dev
        rows["hud"] = pi[:, 35:].sum(1).mean()
        rows["concentration"] = probs.max(-1).mean()
        rows["seeds_tv"] = (
            np.mean(
                [
                    np.abs(a1 - b1).sum(-1).mean() * 0.5
                    for idx, a1 in enumerate(probs)
                    for b1 in probs[idx + 1 :]
                ]
            )
            if len(probs) > 1
            else None
        )
        if name in baseline:
            assert np.isfinite([p["visual"] for seed in baseline[name] for p in seed]).all()
        samples[name] = probs.astype("f2")
        report[name] = rows
        print(
            name,
            np.round(
                [
                    rows[k]["vs_uniform"]["difference"]
                    for k in ["zombies", "visual", "nonzero", "terminal", "decision"]
                ]
                + [np.mean(drift) if drift else 0, rows["seeds_tv"] or 0],
                5,
            ),
        )
    write("local", report)
    np.savez_compressed(OUT / "readout_check.npz", **samples)


if __name__ == "__main__":
    report()
