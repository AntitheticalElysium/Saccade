"""Two independent old bearings. Opportunity labels are not given to the student."""

import sys, time, json
from pathlib import Path
import numpy as np
from survey import turn, OUT, PICK
from retina import GROUPS, optics

HERE = Path(__file__).parent
RAY = optics.rays(9, "cpu").reshape(3, -1).T.numpy()
# 3 rows including the horizon. Omit OUTER columns of the old view.
O = np.array([j * 9 + i for j in (3, 4, 5) for i in range(1, 8)])
N = np.array([j * 9 + i for j in (3, 4, 5) for i in range(9)])
H = np.array([36, 44])
RINGS = np.array([0, 4, 8, 16, 32, 64])


def hidden(target, pose, t):
    # Beyond horizontal field of view, conservatively padded. Does not infer hidden from a depth test.
    at = pose[t[:, None] + np.arange(-64, 65)[None, :]]
    d = turn(-at[:, None, None, :, 2], target[..., None, :] - at[:, None, None, :, :2])
    out = d[..., 0] < 0.728 * (d**2).sum(-1) ** 0.5  # cos(43.3 degrees), larger than the nominal half-angle
    return tuple(np.stack([out[..., a : 65 + n].all(-1) for n in RINGS], -1) for a in (0, 64))


def course(pose, depth, j, rng):
    local = depth[..., None] * RAY[None]
    world = turn(pose[:, None, 2], local[..., :2]) + pose[:, None, :2]
    points = np.concatenate([world, local[..., 2:]], -1)
    valid = (depth > 0.10) & (depth < 16)
    # Unique potential updates every 8 steps, after there could be two older anchors.
    mid = PICK[(PICK >= 135) & (PICK <= 935)]
    bytime = []
    index = np.arange(len(mid))
    # A step toward an anchor or two views side by side will often have no joint support. Keep those separate.
    xyz = points[mid][:, N]
    ok = valid[mid][:, N]
    candidates = PICK[PICK >= 23]
    trans = pose[candidates, None, :2] - pose[mid][None, :, :2]
    sep = np.sqrt((trans**2).sum(-1)).T
    a, b = np.where((sep < 5.0) & (candidates[None] + 72 <= mid[:, None]))
    left = candidates[b]
    old = points[left][:, O]
    z = xyz[a]
    R = (((old[:, :, None] - z[:, None]) ** 2).sum(-1) < 0.42**2) & valid[left][:, O, None] & ok[a, None, :]
    # Geometric support is entirely a judge. No selected ray, confidence or target is a student input.
    shared = np.minimum(R.any(1).sum(-1), R.any(2).sum(-1))
    table = np.full((len(mid), len(candidates)), -1)
    table[a, b] = shared
    chosen = []
    for k in index:
        near = np.where(table[k] >= 0)[0]
        if len(near) < 2:
            continue
        aa, bb = np.triu_indices(len(near), 1)
        u, v = near[aa], near[bb]
        valid_pair = candidates[v] - candidates[u] >= 32
        if not valid_pair.any():
            continue
        u, v = u[valid_pair], v[valid_pair]
        supply = np.minimum(table[k, u], table[k, v])
        # Up to one random pair in each of three disjoint bands. No copying easy events.
        for kind, mask in enumerate([supply >= 5, (supply >= 1) & (supply < 5), supply == 0]):
            opts = np.flatnonzero(mask)
            if not len(opts):
                continue
            row = rng.choice(opts)
            # new random order. No ordering variable given to the network.
            ids = np.array([u[row], v[row]])[:: 1 if rng.random() < 0.5 else -1]
            chosen.append([j, mid[k], *candidates[ids], kind, *table[k, ids]])
    if not chosen:
        return
    x = np.array(chosen)
    t = x[:, 1]
    s = x[:, 2:4]
    relative = turn(-pose[t, None, 2], pose[s, :2] - pose[t, None, :2])
    heading = pose[s, 2] - pose[t, None, 2]
    assert ((t[:, None] - s) >= 65).all()
    # Held-out surfaces from this file, plus another observation 16 moments earlier in the same local frame.
    e = np.concatenate([s[..., None], s[..., None], (s - 16)[..., None]], -1)
    r = np.broadcast_to([*H, 40], e.shape)
    point = world[e, r]
    known = valid[e, r]
    unseen, absent = (x & known[..., None] for x in hidden(point, pose, t))
    filed = turn(-pose[t, None, None, 2], point - pose[t, None, None, :2])
    return dict(
        j=x[:, 0],
        t=t,
        s=s,
        kind=x[:, 4],
        support=x[:, 5:],
        relation=relative,
        heading=heading,
        endpoint=filed,
        valid=known,
        unseen=unseen,
        absent=absent,
    )


def create(gs):
    begin = time.monotonic()
    for g in gs:
        rays = np.load(OUT / f"rays{g}.npz")
        pose = rays["pose"]
        depth = rays["correct"]
        tracks = []
        for j in range(len(pose)):
            y = course(pose[j], depth[j], j, np.random.default_rng([420, g, j]))
            if y:
                tracks.append(y)
        z = {k: np.concatenate([v[k] for v in tracks]) for k in tracks[0]}
        z["g"] = np.full(len(z["j"]), g)
        np.savez(OUT / f"pairs{g}.npz", **z)
        print(
            g,
            np.bincount(z["kind"]),
            z["unseen"][z["kind"] == 0, :, :, 2].sum((0, 1)),
            round(time.monotonic() - begin, 1),
            flush=True,
        )


def report():
    doc = {}
    for split, gs in [("fit", range(10, 20)), ("early", [20]), ("dev", [2, 3, 4, 5])]:
        p = {}
        for g in gs:
            with np.load(OUT / f"pairs{g}.npz") as a:
                for k in a:
                    p.setdefault(k, []).append(a[k])
        rows = {k: np.concatenate(v) for k, v in p.items()}
        table = {}
        for i, kind in enumerate(["both", "some", "one_or_both_unsupported"]):
            q = {k: v[rows["kind"] == i] for k, v in rows.items()}
            table[kind] = dict(
                events=len(q["g"]),
                worlds=len(np.unique(q["g"] * 100 + q["j"])),
                age=int(np.median(q["t"][:, None] - q["s"])),
                absent=q["absent"].sum((0, 1)).tolist(),
                withheld=q["unseen"].sum((0, 1)).tolist(),
                lag=RINGS.tolist(),
                separation_m=float(np.median(np.linalg.norm(np.diff(q["relation"], axis=1), axis=-1))),
                joint_unseen=int(q["unseen"][..., :2, 2].any(2).all(1).sum()),
            )
        doc[split] = table
    print(json.dumps(doc["dev"]["both"]))
    (HERE / "cohort.json").write_text(json.dumps(doc, indent=1) + "\n")


if __name__ == "__main__":
    if sys.argv[1:]:
        create(list(map(int, sys.argv[1:])))
    else:
        create(GROUPS)
        report()
