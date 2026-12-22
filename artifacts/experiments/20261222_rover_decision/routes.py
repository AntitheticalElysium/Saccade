"""Opposite exits from a common home. The contact assignment never reaches the selector."""

from drive import scene, mj, pose, wheels, settled, np, json, Path, time
import copy, sys


def traverse(m, base, slick, direction, speed, length):
    d = copy.copy(base)
    d.ctrl[:4] = scene.drive(direction * speed, 0)
    body = d.body("rover")
    grip = m.geom("terrain").friction
    tracks = [pose(d)]
    for _ in range(length):
        for j in range(20):
            grip[0] = 0.12 if body.xpos[0] * slick > 0.30 else 1.20
            mj.mj_step(m, d)
        mj.mj_forward(m, d)
        tracks.append(pose(d))
    return np.asarray(tracks), float((wheels(d) - wheels(base)).mean()) * direction, d


def point(arr):
    ok = (abs(arr[:, 0]) >= 3.5) & (abs(arr[:, 1]) <= 1.0)
    return int(np.argmax(ok)) if np.any(ok) else 61


def one(seed):
    m = scene.build(seed)[0]
    base = settled(m)
    m.geom("terrain").priority[0] = 1
    prev = np.empty((2, 2, 2))
    score = np.empty((2, 2, 4), int)
    paths = np.zeros((2, 2, 4, 61, 3))
    for i, side in enumerate([-1, 1]):
        for j, drive in enumerate([-1, 1]):
            a, e, _ = traverse(m, base, side, drive, 6, 20)
            prev[i, j] = [drive * (a[-1, 0] - a[0, 0]), e]
            b, _, _ = traverse(m, base, side, drive, 10, 60)
            score[i, j, 0] = point(b)
            paths[i, j, 0] = b
            for k, turn in enumerate([10, 15, 20], 1):
                c, _, mid = traverse(m, base, side, drive, 10, turn)
                np.testing.assert_allclose(c, b[: turn + 1], atol=1e-12)
                tail, _, _ = traverse(m, mid, side, -drive, 10, 60 - turn)
                path = np.concatenate([c, tail[1:]])
                score[i, j, k] = point(path)
                paths[i, j, k] = path
    np.testing.assert_allclose(paths[0, :, :, 0], paths[1, :, :, 0])
    np.savez_compressed("run/site" + str(seed) + ".npz", prev=prev, score=score, paths=paths)


def grade():
    z = [np.load("run/site" + str(seed) + ".npz") for seed in range(3000, 3048)]
    p, v, path = [np.stack([x[t] for x in z]) for t in ["prev", "score", "paths"]]
    np.savez_compressed("routes.npz", prev=p, score=v, paths=path)
    old = v[:, :, :, 0]
    reactive = v.min(-1)

    def pick(arr, idx):
        return np.take_along_axis(arr, idx[:, :, None], axis=2)[:, :, 0]

    def blind(arr):
        return pick(arr, np.repeat(arr.mean(1).argmin(-1)[:, None], 2, 1))

    y = p[:, :, :, 0].argmax(-1)
    x = p[:, :, :, 1].argmax(-1)
    values = dict(
        always_forward=old[:, :, 1],
        always_reverse=old[:, :, 0],
        best_fixed=blind(old),
        best_reactive=blind(reactive),
        distance=pick(old, y),
        encoder=pick(old, x),
        swapped=pick(old, 1 - y),
        hindsight=old.min(-1),
    )
    out = {}
    w = np.random.default_rng(34123).multinomial(48, np.ones(48) / 48, 20000) / 48
    for key, a in values.items():
        diff = (values["best_reactive"] - a).mean(1) / 10
        out[key] = dict(
            penalized_s=float(np.mean(a / 10)),
            miss=int((a > 60).sum()),
            beats_blind=int((a < values["best_fixed"]).sum()),
            paired_s_vs_best_reactive=[diff.mean(), *np.quantile(w @ diff, [0.025, 0.975])],
            fastest=int((a == values["hindsight"]).sum()),
        )
    print(json.dumps(out, indent=1))
    Path("routes.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        j = int(sys.argv[1])
        s = time.perf_counter()
        for seed in range(3000 + 16 * j, 3016 + 16 * j):
            if not Path(f"run/site{seed}.npz").exists():
                one(seed)
            print(seed, round(time.perf_counter() - s, 1), flush=True)
    else:
        grade()
