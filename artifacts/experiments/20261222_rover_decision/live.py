"""Stronger brake timing comparator. No motion beyond t=.5 s is given to any decision rule."""

from traction import *

NEW = range(2000, 2048)
TEST_F = [*REGIMES, 0.20, 0.55, 0.90]


def collect_new(shard=None):
    old = np.load("traction.npz")
    cases = []
    start = time.monotonic()
    for seed in [*DEV, *TEST, *NEW]:
        if shard is not None and (seed < 2000 or (seed - 2000) // 16 != shard):
            continue
        if seed >= 2000 and shard is None:
            cases.extend(np.load(f"run/live-{seed}.npy"))
            continue
        m = scene.build(seed)[0]
        initial = settled(m)
        for f in REGIMES if seed < 2000 else TEST_F:
            m.geom("terrain").priority[0] = 1
            m.geom("terrain").friction[0] = f
            d = copy.copy(initial)
            x = pose(d)
            axis = np.array([np.cos(x[2]), np.sin(x[2])])
            history = []
            for _ in range(5):
                step(m, d, (-10, 0))
                history.append(
                    [-float((pose(d)[:2] - x[:2]) @ axis), -float((wheels(d) - wheels(initial)).mean())]
                )
            if seed >= 2000:
                r, tr = one(m, initial, f)
                np.testing.assert_allclose(r, history[-1], rtol=1e-10)
            else:
                j = len(cases)
                np.testing.assert_allclose(old["obs"][j], history[-1], rtol=1e-10)
                tr = old["tracks"][j]
            cases.append(np.vstack([history, tr[:5, :2], tr[5:, [2, 4]]]))
        if seed >= 2000:
            np.save(f"run/live-{seed}.npy", cases[-len(TEST_F) :])
        if seed % 10 == 0:
            print(seed, time.monotonic() - start, flush=True)
    if shard is not None:
        return
    np.savez_compressed("live.npz", cases=cases, new_seeds=list(NEW), frictions=TEST_F)


def score_live(threshold=False):
    a = np.load("live.npz")["cases"]
    n = len(DEV) * 3
    order = np.arange(n)
    y = abs(a[:, 10:, 0] - GOAL)
    radial = a[:, 10:, 1]
    # Normalize the five accumulated distances per sensor using development data.
    X = a[:, :10]
    z = (X - X[:n].mean(0)) / (X[:n].std(0) + 1e-8)
    summary = {}
    bs = np.random.default_rng(2718).multinomial(48, np.ones(48) / 48, 20000) / 48

    def dist(z):
        return np.mean((z[:, None] - z[:n][None]) ** 2, axis=(2, 3))

    def metric(risk, idx, true):
        sel = risk.argmin(-1)
        v = true[idx, sel]
        return v, sel + 6

    for k, feat in [("body", [0]), ("enc", [1]), ("both", [0, 1])]:
        if threshold:
            if k == "both":
                continue
            sensed = np.load("trigger.npz")["positions"][:, 5:, feat[0]]
            passed = sensed[:, :, None] >= np.arange(0.25, 0.91, 0.01)[None, None, :]
            ids = np.where(passed.any(1), passed.argmax(1), 14)
            y = np.take_along_axis(abs(a[:, 10:, 0] - GOAL), ids, 1)
            radial = np.take_along_axis(a[:, 10:, 1], ids, 1)
        d1 = dist(z[:, 5:, feat])
        d2 = dist(z[:, :5, feat])

        def predict(sub, w, h, fold, wrong=False):
            past = sub.reshape(-1, 3)[:, [1, 2, 0]].ravel() if wrong else sub
            score = -d1[sub] * w - d2[past] * h
            if fold:
                score[(sub[:, None] // 3 == order[None, :] // 3)] = -np.inf
            p = np.exp(score - score.max(1)[:, None])
            p /= p.sum(1)[:, None]
            return p @ y[:n]

        best = {}
        ws = [0.0, 0.032, 0.10, 0.32, 1.0, 3.2, 10.0, 32.0, 100.0, 320.0]
        for name in ["live", "prior", "combined"]:
            grid = []
            for w in ws if name != "prior" else [0.0]:
                for h in ws if name != "live" else [0.0]:
                    v, _ = metric(predict(order, w, h, True), order, y)
                    grid.append((v.mean(), h, w))
            dev, h, w = min(grid)
            best[name] = dict(development_error=dev, live=w, past=h)
        out = {"fit": best}
        for name, idx in [
            ("exploratory", np.arange(n, n + 144)),
            ("new", np.arange(n + 144, len(a)).reshape(-1, 6)[:, :3].ravel()),
            ("intermediate", np.arange(n + 144, len(a)).reshape(-1, 6)[:, 3:].ravel()),
        ]:
            r = {}
            err = {}
            for method in ["live", "prior", "combined", "wrong", "hindsight"]:
                if method == "hindsight":
                    risk = y[idx]
                else:
                    spec = best["combined" if method == "wrong" else method]
                    risk = predict(idx, spec["live"], spec["past"], False, method == "wrong")
                e, t = metric(risk, idx, y)
                err[method] = e
                r[method] = dict(
                    mae=e.mean(),
                    within=int((e <= 0.15).sum()),
                    radial=int((radial[idx, t - 6] <= 0.15).sum()),
                    median=np.median(e),
                )
            d = (err["live"] - err["combined"]).reshape(-1, 3).mean(1)
            r["improvement"] = [d.mean(), *np.quantile(bs @ d, [0.025, 0.975])]
            print(k, name, r["live"]["mae"], r["combined"]["mae"], r["improvement"], flush=True)
            out[name] = r
        summary[k] = out
    Path("trigger.json" if threshold else "live.json").write_text(json.dumps(summary, indent=1) + "\n")


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:
        collect_new(int(sys.argv[1]))
    else:
        collect_new()
        score_live()
