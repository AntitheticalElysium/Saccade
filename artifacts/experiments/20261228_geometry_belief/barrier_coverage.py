"""Post hoc physical coverage. Did any changed earlier camera cell project to the target?
This counts candidate addresses. It does not use the agent's weights or infer which source was selected.
"""

import numpy as np, json
from opening import HOME, HERE, RAW

MID = 32.0
FOCAL = 32 / np.tan(np.deg2rad(40))
p = (3.5 + 7 * np.arange(9) - MID) / FOCAL
RAY = np.stack([np.tile(p, 9), -np.repeat(p, 9), -np.ones(81)], 1)


def locations(cam, rot, z):
    return cam[:, None] + np.einsum("tij,kj,tk->tki", rot, RAY, z)


def exposures(frame, cell, eye, rot, depth, now, targets, t):
    a = locations(eye[frame], rot[frame], depth)
    b = locations(eye[t : t + 1], rot[t : t + 1], now[None])[0]
    target = a[cell]
    q = (target - eye[t]) @ rot[t]
    z = -q[:, 2]
    d = z.clip(min=0.05)
    uv = (q[:, :2] * np.array([FOCAL, -FOCAL]) / d[:, None] + MID) / 7.0
    ok = (z > 0.05) & ((uv >= 0) & (uv < 9)).all(1)
    ix, iy = np.floor(uv[ok]).astype(int).T
    into = iy * 9 + ix
    close = np.linalg.norm(b[into] - target[ok], axis=1) <= 0.25
    return np.bincount(into, minlength=81)[targets], np.bincount(into[close], minlength=81)[targets]


def report(tag):
    with np.load(HOME / "read" / f"door-{tag}.npz") as f:
        label = json.loads(str(f["stats"]))
        t = label["t"]
        m = f["mask"]
        a, b = f["goal"].astype(float)[:, m]
        pred = f["pred"].astype(float)[:, 0].mean(0)[:, m]
    with np.load(HOME / f"door-{tag}.npz") as f:
        path = f["frame"]
        old = path < t
        s = path[old]
        assert s.max() <= t - 66
        images = f["image"][old]
        d1 = f["depth"][old].reshape(-1, 81)
        after = f["depth"][path == t].reshape(81)
    g, j = tag.split("-")
    with np.load(RAW / f"raw-{int(g):05d}.npz") as f:
        get = lambda k: f[f"{j}_{k}"]
        eye, rot, depth = get("cam"), get("rot").reshape(-1, 3, 3), get("depth").reshape(-1, 81)
        diff = abs(get("image")[s].astype(int) - images.astype(int))
    changed = (diff >= 3).reshape(len(s), 9, 7, 9, 7, 4).any((2, 4, 5)).reshape(len(s), 81)
    c0, n0 = exposures(s, changed, eye, rot, depth[s], depth[t], m, t)
    c1, n1 = exposures(s, changed, eye, rot, d1, after, m, t)
    return dict(
        count=np.stack([c0, c1], 1),
        near=np.stack([n0, n1], 1),
        numerator=((b - a) * (pred[1] - pred[0])).sum(-1),
        mass=((b - a) ** 2).sum(-1),
        earlier=np.full(int(m.sum()), int(changed.any(-1).sum())),
    )


def run():
    original = json.loads((HERE / "door_results.json").read_text())
    tags = original["scenes"]
    cases = [report(tag) for tag in tags]
    fit = lambda k: np.concatenate([d[k] for d in cases])
    first = fit("numerator")
    weight = fit("mass")
    assert abs(first.sum() / weight.sum() - original["changed"]["whole"]["response"][0]) < 1.0e-8
    n = np.repeat(np.arange(len(cases)), [len(z["mass"]) for z in cases])
    out = {}
    for tag in ("count", "near"):
        support = (fit(tag) > 0).sum(1)
        for i in (0, 1, 2):
            select = support == i
            if not np.any(select):
                continue
            out[tag + str(i)] = dict(
                cells=int(select.sum()),
                walks=int(len(np.unique(n[select]))),
                share=float(weight[select].sum() / weight.sum()),
                response=float(first[select].sum() / weight[select].sum()),
            )
    for key in ("3-1", "4-21"):
        d = cases[tags.index(key)]
        out[key] = dict(
            changed_frames=int(d["earlier"][0]),
            changed_cells=len(d["mass"]),
            sources=d["count"].sum(0).tolist(),
            near=d["near"].sum(0).tolist(),
        )
    print(out)
    (HERE / "barrier_coverage.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    run()
