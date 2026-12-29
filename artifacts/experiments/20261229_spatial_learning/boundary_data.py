"""Pre-select a matched, flat surface using the physical rays, before opening any trained responses."""

import json
import numpy as np
from base29 import HERE, RUN, torch, sha, save, GPU
import core29 as C
import observation29 as O
import physical29 as J

assert not GPU

OLD = 0.25


def census(pose, depth, options):
    rows, slots = np.where((np.arange(1000)[:, None] - options[:1000]) >= 65)
    s = options[rows, slots]
    columns = np.arange(37, 44)
    ray = J.RAYS[columns] * depth[:, columns, None]
    real = J.turn(pose[:, None, 2], ray[..., :2]) + pose[:, None, :2]
    old, new = real[s], real[rows]
    mid = old.mean(1, keepdims=True)
    eigen, basis = np.linalg.eigh((old - mid).transpose((0, 2, 1)) @ (old - mid))
    a, b = (x - mid for x in (old, new))
    p, q = a @ basis, b @ basis
    error = np.abs(np.concatenate([p[..., 0], q[..., 0]], 1)).max(1)
    span = np.minimum(p[..., 1].max(1), q[..., 1].max(1)) - np.maximum(p[..., 1].min(1), q[..., 1].min(1))
    valid = ((depth[:, columns] > 0.10) & (depth[:, columns] < 16.0)).all(1)
    side0 = ((pose[s, :2] - mid[:, 0]) * basis[:, :, 0]).sum(1)
    side1 = ((pose[rows, :2] - mid[:, 0]) * basis[:, :, 0]).sum(1)
    ok = valid[s] & valid[rows] & (span >= 0.40) & (error <= 0.03) & (side0 * side1 > 0)
    world_normal = basis[ok, :, 0] * np.sign(side1[ok, None])
    cam = J.turn(-pose[rows[ok], 2], world_normal)
    axes = np.stack([cam, np.stack([-cam[:, 1], cam[:, 0]], 1)], 1)
    assert np.allclose(axes @ axes.transpose((0, 2, 1)), np.eye(2))
    return dict(
        t=rows[ok], s=s[ok].astype(int), slot=slots[ok], axis=axes, error=error[ok], width=span[ok]
    )


def dose(tape, g, j, index, info, p):
    t = info["t"][index]
    ids = tape["selected"][j, t : t + 1].numpy().astype(int)
    pose = tape["pose"][j].numpy()
    loc = pose[ids]
    th = loc[..., 2] - pose[t, 2]
    rel = O.turn(-pose[t, 2], loc[..., :2] - pose[t, :2])
    query = dict(j=np.array([j]), t=np.array([t]), s=ids, relation=rel, heading=th)
    k = info["slot"][index]
    assert ids[0, k] == info["s"][index]
    noise = np.zeros_like(rel)
    base = O.E.compare(p, query, 0, noise, "correct")
    recorded = tape["pairs"][j, t, k, :84].numpy()
    assert np.array_equal(recorded, base[0, k].astype("float16"))
    variants = []
    for axis in info["axis"][index]:
        for sign in (1, -1):
            noise[0, k] = axis * sign * OLD
            result = O.E.compare(p, query, 0, noise, "correct")
            assert np.array_equal(result[0, 1 - k], base[0, 1 - k])
            variants.append(result[0, k])
    x = np.stack(variants).astype(np.float16)
    assert np.isfinite(x).all()
    normals = x.astype(float).reshape(2, 2, 3, 2, 14)[:, :, :, 1, 11:13].mean(2)
    gains = -np.sum((normals[:, 0] - normals[:, 1]) * info["axis"][index], axis=-1) / (2 * OLD)
    return x, gains


def prepare():
    folder = RUN / "boundary"
    folder.mkdir(exist_ok=True)
    plan = dict(observer=O.settings(), source=sha(__file__), distance=OLD)
    for mode in ("good", "poor"):
        rows = []
        digests = {}
        for g in range(2, 6):
            digests[g] = sha(O.dest(g, mode))
            poses, depth = J.raw(g)
            tape = C.load(g, mode, 28439)
            physical = O.E.sensor(g)
            for j in range(24):
                info = census(poses[j], depth[j], tape["selected"][j].numpy())
                count = len(info["s"])
                trial = dict(g=g, j=j, count=count)
                rows.append(trial)
                if not count:
                    continue
                i = int(np.random.default_rng([86312, g, j]).integers(count))
                features, gain = dose(tape, g, j, i, info, physical)
                trial.update(
                    index=i,
                    t=int(info["t"][i]),
                    s=int(info["s"][i]),
                    slot=int(info["slot"][i]),
                    width=info["width"][i],
                    error=info["error"][i],
                    axis=info["axis"][i].tolist(),
                    cue=gain.tolist(),
                )
                file = folder / f"{g}-{j}-{mode}.npz"
                np.savez(file, **info, index=i, observations=features)
                trial["digest"] = sha(file)
        yes = [z for z in rows if z["count"]]
        desc = dict(
            total=sum(z["count"] for z in yes),
            walks=len(yes),
            delay=np.median([a["t"] - a["s"] for a in yes]) if yes else None,
        )
        print(mode, desc, flush=True)
        plan[mode] = dict(**desc, records=rows, instruments=digests)
    save("boundary_selection", plan)


if __name__ == "__main__":
    prepare()
