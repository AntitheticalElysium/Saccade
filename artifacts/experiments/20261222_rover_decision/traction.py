"""Environment opportunity assay. The instructor has six durations. No command or policy from Saccade."""

from drive import DEV, TEST, mj, scene, settled, wheels, step, pose, Path, np, json
import copy, time

REGIMES = [0.12, 0.32, 1.2]
DURS = np.arange(6, 17, 2) - 1
GOAL = 0.8


def one(m, start, friction):
    m.geom("terrain").priority[0] = 1
    m.geom("terrain").friction[0] = friction
    base = pose(start)
    axis = np.array([np.cos(base[2]), np.sin(base[2])])

    def moved(d):
        return [float((pose(d)[:2] - base[:2]) @ axis), float((wheels(d) - wheels(start)).mean())]

    d = copy.copy(start)
    for _ in range(5):
        step(m, d, (-10, 0))
    probe = -np.array(moved(d))
    d = copy.copy(start)
    rows = []
    for k in range(20):
        step(m, d, (10, 0))
        fork = copy.copy(d)
        fork.ctrl[:4] = 0
        mj.mj_step(m, fork, nstep=200)
        mj.mj_forward(m, fork)
        rows.append(
            moved(d)
            + moved(fork)
            + [
                np.linalg.norm((pose(fork)[:2] - base[:2]) - axis * GOAL),
                np.linalg.norm(fork.joint("rover").qvel[:2]),
            ]
        )
    return probe, np.array(rows)


def collect():
    obs = []
    tracks = []
    t = time.perf_counter()
    for seed in [*DEV, *TEST]:
        m = scene.build(seed)[0]
        start = settled(m)
        for f in REGIMES:
            probe, tr = one(m, start, f)
            obs.append(probe)
            tracks.append(tr)
        if seed % 10 == 0:
            print(seed, time.perf_counter() - t, flush=True)
    np.savez_compressed("traction.npz", obs=obs, tracks=tracks, regimes=REGIMES, seeds=[*DEV, *TEST])


def score():
    data = np.load("traction.npz")
    n = len(DEV) * 3
    obs = data["obs"]
    tr = data["tracks"]
    y = tr[:, :, 2]
    ref = y[n:]
    opts = y[:, DURS]
    bas = np.ones((len(ref), n)) / n

    def weights(k, wrong=False):
        x = obs[:n, k]
        v = obs[n:, k].copy()
        if wrong:
            v = np.roll(v.reshape(-1, 3), 1, axis=1).ravel()
        w = -0.5 * ((v[:, None] - x[None, :]) / (0.20 * np.std(x))) ** 2
        a = np.exp(w - w.max(1)[:, None])
        return a / a.sum(1)[:, None]

    conditions = {"none": bas, "prior": weights(0), "wrong": weights(0, True), "prior_wheels": weights(1)}
    results = {}
    evidence = {}

    def assess(label, idx, forecast=None):
        a = tr[n:][np.arange(len(idx)), idx]
        error = abs(a[:, 2] - GOAL)
        r = dict(
            mae=error.mean(),
            median=np.median(error),
            within=int((error <= 0.15).sum()),
            ended_radially_close=int((a[:, 4] <= 0.15).sum()),
            speed_median=np.median(a[:, 5]),
            avg_duration=(idx + 1).mean(),
            mae_by_surface=error.reshape(-1, 3).mean(0).tolist(),
        )
        if forecast is not None:
            r.update(forecast_mae=abs(forecast - opts[n:]).mean())
        results[label] = r
        evidence[label] = error.reshape(-1, 3)

    for arm, w in conditions.items():
        forecast = w @ opts[:n]
        assess("commit_" + arm, DURS[abs(forecast - GOAL).argmin(1)], forecast)
    # Include a stronger unconditional policy chosen for empirical absolute risk.
    assess("commit_fixed_opt", DURS[(bas @ abs(opts[:n] - GOAL)).argmin(1)])
    assess("commit_best", DURS[abs(opts[n:] - GOAL).argmin(1)])
    for j, name in [(0, "body"), (1, "enc")]:
        triggers = tr[:, :, j, None] >= np.arange(0.25, 0.91, 0.01)[None, None, :]
        idx = np.where(triggers.any(1), triggers.argmax(1), 19)
        risk = abs(np.take_along_axis(y, idx, 1) - GOAL)
        for arm, w in conditions.items():
            best = (w @ risk[:n]).argmin(1)
            act = idx[n:][np.arange(len(ref)), best]
            assess(name + "_" + arm, act)
    paired = {}
    bs = np.random.default_rng(3).multinomial(len(TEST), np.ones(len(TEST)) / len(TEST), 10000) / len(TEST)
    for label in ("commit", "body", "enc"):
        for b, a in [("none", "prior"), ("none", "prior_wheels"), ("wrong", "prior")] + (
            [("fixed_opt", "prior")] if label == "commit" else []
        ):
            x = evidence[label + "_" + b]
            v = evidence[label + "_" + a]
            diff = (x - v).mean(1)
            paired[label + "_" + b + "_minus_" + a] = [diff.mean(), *np.quantile(bs @ diff, [0.025, 0.975])]
    out = dict(
        mj=mj.__version__,
        probe_median=np.median(obs[n:].reshape(-1, 3, 2), 0).tolist(),
        results=results,
        paired=paired,
    )
    Path("traction.json").write_text(json.dumps(out, indent=1) + "\n")
    for k, r in results.items():
        print(k, round(r["mae"], 4), r["within"], r.get("forecast_mae"))
    print(paired)


if __name__ == "__main__":
    collect()
    score()
