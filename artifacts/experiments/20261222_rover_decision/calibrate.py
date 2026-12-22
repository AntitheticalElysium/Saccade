"""Can a short proprioceptive calibration reduce reliance on position fixes?"""

from drive import (
    DEV,
    TEST,
    Path,
    ACTIONS,
    RADIUS,
    np,
    json,
    scene,
    pose,
    angle,
    settled,
    choice,
    step,
    wheels,
)


def rot(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s], [s, c]])


def attempt(seed, weights, noise=False, collect=False):
    m = scene.build(seed)[0]
    d = settled(m)
    targets = [np.array([4.0, 0.0]), np.zeros(2)]
    readings = np.random.default_rng(72211 + seed).normal(0.05, 0.1, 200)
    state = np.zeros(3)
    k = 0
    hit = []
    log = []
    truth = []
    prev = np.zeros((3, 10))
    for i in range(201):
        p = pose(d)
        if len(hit) < 2 and np.linalg.norm(targets[len(hit)] - p[:2]) <= RADIUS:
            hit.append(i)
        loc = p if collect else state
        if np.linalg.norm(targets[k] - loc[:2]) <= 0.20:
            k += 1
            if k == 2:
                break
        if i == 200:
            break
        a = choice(loc, targets[k])
        q = wheels(d)
        step(m, d, ACTIONS[a])
        dx = wheels(d) - q
        pp = pose(d)
        da = angle(pp[2] - p[2])
        if noise:
            da += np.deg2rad(readings[i])
        prev[1:] = prev[:-1].copy()
        prev[0] = np.r_[dx, da, np.eye(5)[a]]
        log.append(prev.ravel().copy())
        if collect:
            truth.append(rot(-(p[2] + da / 2)) @ (pp[:2] - p[:2]))
        else:
            delta = log[-1] @ weights if weights is not None else np.array([dx.mean(), 0.0])
            state[:2] += rot(state[2] + da / 2.0) @ delta
            state[2] += da
    if collect:
        return np.array(log), np.array(truth)
    return dict(
        hit=hit,
        declared=k == 2,
        home=float(np.linalg.norm(p[:2])),
        last_error=float(np.linalg.norm(state[:2] - p[:2])),
    )


def build():
    pairs = [attempt(s, None, collect=True) for s in DEV]
    a, b = [np.vstack(t) for t in zip(*pairs)]
    coef = np.linalg.solve(a.T @ a + 0.01 * np.eye(a.shape[1]), a.T @ b)
    np.save("run/coef.npy", coef)
    print(len(a), np.linalg.norm(coef))


def run(shard):
    coef = np.load("run/coef.npy")
    for s in list(TEST)[16 * shard : 16 * (shard + 1)] + list(range(4000 + 16 * shard, 4016 + 16 * shard)):
        old = s < 4000
        r = {
            k: attempt(s, weights, noisy)
            for k, weights, noisy in [("cal", coef, False), ("basic", None, False), ("drift", coef, True)]
            if not old or k == "cal"
        }
        Path(f"run/odo{s}.json").write_text(json.dumps(r))
        if s % 5 == 0:
            print(s, flush=True)


def grade():
    summary = {}
    rows = {}
    for name, seeds in [("followup", TEST), ("new", range(4000, 4048))]:
        panel = [json.loads(Path(f"run/odo{s}.json").read_text()) for s in seeds]
        rows[name] = panel
        for tag in panel[0]:
            z = [x[tag] for x in panel]
            summary[name + "_" + tag] = dict(
                visited=sum(bool(x["hit"]) for x in z),
                passed=sum(len(x["hit"]) == 2 for x in z),
                median_error=np.median([x["last_error"] for x in z]),
                median_home=np.median([x["home"] for x in z]),
            )
    print(summary)
    Path("calibrate.json").write_text(
        json.dumps(dict(summary=summary, rows=rows, weights=np.load("run/coef.npy").tolist()), indent=1)
        + "\n"
    )


if __name__ == "__main__":
    import sys

    if sys.argv[1] == "build":
        build()
    elif sys.argv[1] == "grade":
        grade()
    else:
        run(int(sys.argv[1]))
