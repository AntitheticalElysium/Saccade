"""Compare alignment models, on the real trajectories, with true motion. No fitting to a reported loss."""

from drive import TEST, np, mj, scene, Path, json


def rays(m, d, o, v):
    q = np.full(len(v), -1, np.int32)
    r = np.empty(len(v))
    mj.mj_multiRay(m, d, o.copy(), np.ascontiguousarray(v).ravel(), None, True, -1, q, r, None, len(v), 120.0)
    return q, r


def camera(m, d, q):
    d.qpos[:] = q
    mj.mj_forward(m, d)
    cam = d.cam("wide")
    return cam.xpos.copy(), cam.xmat.copy().reshape(3, 3)


def analyze(seed, data):
    m = scene.build(seed)[0]
    d = mj.MjData(m)
    states = data[f"{seed}_q"]
    actions = data[f"{seed}_a"]
    ft = 4.5 / np.tan(np.deg2rad(m.camera("wide").fovy[0] / 2))
    x, y = np.meshgrid(np.arange(9) - 4, 4 - np.arange(9))
    vec = np.stack([x.ravel(), y.ravel(), np.full(81, -ft)], 1)
    vec /= np.linalg.norm(vec, axis=1, keepdims=True)
    orig = vec[:, :2] / (-vec[:, 2:]) * ft

    def proj(v):
        return ft * v[:, :2] / (-v[:, 2:])

    rows = []
    for start in range(0, len(states) - 1, 3):
        o, R = camera(m, d, states[start])
        r = vec @ R.T
        tags, z = rays(m, d, o, r)
        ok = (z > 0.04) & (m.geom_bodyid[tags] == 0)
        # Camera geometry alone predicts the static points the scene would project.
        pts = o + r * z[:, None]
        for horizon in [1, 5, 15]:
            if start + horizon >= len(states):
                continue
            b, Q = camera(m, d, states[start + horizon])
            u = (pts - b) @ Q
            ij = proj(u)
            visible = ok & (u[:, 2] < -0.04) & (np.abs(ij) < 4.5).all(1)
            if not visible.any():
                continue
            delta = pts[visible] - b
            norm = np.linalg.norm(delta, axis=1)
            other, depth = rays(m, d, b, delta / norm[:, None])
            visible[visible.copy()] = (np.abs(depth - norm) < 0.02) & (tags[visible] == other)
            n = int(visible.sum())
            if n == 0:
                continue

            def hits(uv):
                return int(((np.rint(ij[visible]) == np.rint(uv[visible])).all(-1)).sum())

            # Each original ray strikes the center of a 9 x 9 cell. With a fixed translation
            # the resulting cell displacement must be the same for all of these points.
            flow = (np.rint(ij[visible]) - orig[visible]).round().astype(int)
            best = np.unique(flow, axis=0, return_counts=True)[1].max()
            rot = proj(r @ Q)
            # Flat ground under the camera, range 120m above the horizon.
            height = 0.21
            flat_range = np.where(r[:, 2] < -height / 120, -height / np.minimum(-1e-9, r[:, 2]), 120.0)
            plane = proj((o + flat_range[:, None] * r - b) @ Q)

            # Follow-up, log-quantized metric range at each source center ray. This uses perfect sensor readings and motion.
            def bin_hits(count):
                levels = np.geomspace(0.12, 60.0, count)
                pos = np.abs(np.log(levels)[None] - np.log(np.maximum(z, 0.12))[:, None]).argmin(1)
                newcam = (o + levels[pos, None] * r - b) @ Q
                uv = proj(newcam)
                uv[newcam[:, 2] >= -0.04] = 999
                return hits(uv)

            assert hits(ij) == n
            turning = int(np.any(actions[start : start + horizon] >= 3))
            rows.append(
                [
                    seed,
                    start,
                    horizon,
                    turning,
                    ok.sum(),
                    n,
                    best,
                    hits(orig),
                    hits(rot),
                    hits(plane),
                    bin_hits(8),
                    bin_hits(16),
                    bin_hits(32),
                ]
            )
    return rows


def report(rows):
    tot = {}
    for h in [1, 5, 15]:
        for c in ("all", "pivots", "other"):
            a = rows[(rows[:, 2] == h) & ((rows[:, 3] == (c == "pivots")) if c != "all" else True)]
            vals = a[:, 4:].sum(0)
            metrics = {
                key: float(value / vals[1])
                for key, value in zip(
                    ["best_translation", "unchanged", "rotation", "ground", "bins8", "bins16", "bins32"],
                    vals[2:],
                )
            }
            tot[f"{h}_{c}"] = dict(
                pairs=len(a), points=int(vals[1]), mean_points=float(vals[1] / len(a)), **metrics
            )
    np.savez_compressed("geometry.npz", rows=rows)
    Path("geometry.json").write_text(json.dumps(tot, indent=1) + "\n")
    for k in tot:
        print(k, tot[k])


if __name__ == "__main__":
    data = np.load("drive.npz")
    rows = []
    for key in TEST:
        rows.extend(analyze(key, data))
        if key % 12 == 0:
            print(key, flush=True)
    report(np.asarray(rows))
