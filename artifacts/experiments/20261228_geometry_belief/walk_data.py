"""A continuous walk with inaccurate instruments. Students see neither the panel nor the true poses.
Read-only ranges from the AP sensor, or its RGB estimate. The same walks and cue projections throughout.
"""

import sys, time, json
from pathlib import Path
import numpy as np
import torch
import binding as B
from binding import OUT, E, Context, network, DECK, ROOT
import carrier as C
from survey import turn
from cohort import RAY, optics

sys.path.append(str(ROOT.parent / "20261227_spatial_belief"))
import drift
import addresses

RUN = OUT / "walk"
TIMES = np.arange(129, 1000)
CONDITIONS = ("poor", "good", "clean")
SIGNALS = ("correct", "estimated")
ARMS = [(m, k) for m in ("add", "delta") for k in E.SEEDS]


def variant(scheme):
    return C.fetch("conditional", *scheme)[0]


def perceived(pose, g, condition):
    if condition == "clean":
        return pose.copy()
    z = []
    for j, ref in enumerate(pose.astype("float64")):
        sensor = drift.sensed(ref, drift.ROBOTS[condition], np.random.default_rng([28439, g, j]))
        x = optics.integrate(torch.as_tensor(sensor)).numpy()
        z.append(np.vstack([np.zeros(3), x]))
    return np.stack(z).astype("float32")


def reach():
    # Reusable calibration of the viewpoint metric, strictly on TRAIN.
    z = [E.sensor(i)["correct"][:, :, 36:45].reshape(-1) for i in E.FIT]
    return float(np.median(np.concatenate(z)))


def keys(g):
    basis = torch.load(DECK / "cues.pt", weights_only=True, map_location="cpu")
    x = torch.stack([torch.tensor(np.load(OUT / f"native2/{g}-{j}.npz")["emb"]).double() for j in range(24)])
    code = torch.nn.functional.normalize((x - basis["mu"]) @ basis["basis"], dim=-1).float()
    a = basis["code"][B.ORDER.index(g)]
    assert torch.allclose(code[:, B.PICK], a, atol=1e-6)
    return code


def choose(pose, dist):
    # Compare the damaged endpoints only. File number is never compared with any future row.
    sel = []
    for p in pose:
        u = np.c_[p[:, :2], dist * np.cos(p[:, 2]), dist * np.sin(p[:, 2])]
        r = (u**2).sum(-1)
        d = r[TIMES, None] + r[None, :] - 2 * (u[TIMES] @ u.T)
        d[np.arange(len(p))[None, :] > TIMES[:, None] - 65] = np.inf
        a = d.argmin(1)
        d[abs(np.arange(len(p))[None, :] - a[:, None]) < 32] = np.inf
        b = d.argmin(1)
        assert np.isfinite(d.min(1)).all()
        sel.append(np.stack([a, b], 1))
    z = np.stack(sel)
    assert (z <= TIMES[None, :, None] - 65).all() and np.abs(z[:, :, 0] - z[:, :, 1]).min() >= 32
    return z


def all_features(p, g, pose, s, source):
    n = len(pose)
    ix = np.repeat(np.arange(n), len(TIMES))
    times = np.tile(TIMES, n)
    sel = s.reshape(-1, 2)
    old = pose[ix[:, None], sel]
    now = pose[ix, times]
    disp = turn(-now[:, None, 2], old[..., :2] - now[:, None, :2])
    heading = old[..., 2] - now[:, None, 2]
    q = dict(j=ix, t=times, s=sel, relation=disp, heading=heading)
    chunks = [
        E.compare(
            p, E.subset(q, slice(i, i + 320)), g, np.zeros((len(sel[i : i + 320]), 2, 2), "float32"), source
        )
        for i in range(0, len(ix), 320)
    ]
    val = torch.from_numpy(np.concatenate(chunks))
    result = []
    for seed in E.SEEDS:
        y = E.guess(
            dict(features=val), torch.load(E.files(source, seed), map_location="cpu", weights_only=True)
        ).numpy()
        change = turn(now[:, None, 2], y)
        result.append(change.reshape(n, len(TIMES), 2, 2))
    return np.stack(result), val.reshape(n, len(TIMES), 2, -1)


def build(g, dist, store_feature=False):
    p = E.sensor(g)
    code = keys(g)
    for condition in CONDITIONS:
        path = RUN / f"{condition}-{g}.npz"
        if path.exists():
            continue
        pose = perceived(p["pose"], g, condition)
        sel = choose(pose, dist)
        values = {}
        for kind in SIGNALS:
            message, features = all_features(p, g, pose, sel, kind)
            values[kind] = message
            if store_feature:
                values[kind + "_fields"] = features.numpy().astype("float16")
        with path.with_suffix(".part").open("wb") as f:
            np.savez(f, s=sel, cue=code.numpy(), pose=pose, reach=dist, **values)
        path.with_suffix(".part").replace(path)


def old_queries():
    with np.load(addresses.fixture) as a:
        p, i, worlds = a["rows"], a["choices"], a["groups"]
    times, source, cell = i.T.astype(int)
    choose = np.full(len(p), -1, dtype=int)
    ordered = np.lexsort((cell, source, times))
    choose[times[ordered]] = ordered
    idx = np.where(choose >= 0)[0]
    at = choose[idx]
    world, t, into = p[idx, :3].astype(int).T
    g, j = worlds[world].astype(int).T
    out = np.stack([g, j, source[at], cell[at], t, into], 1)
    assert np.all(out[:, 4] - out[:, 2] >= 65)
    return out


def check():
    p = old_queries()
    n = 0
    borders = []
    for g in E.DEV:
        j, s, k, t, c = p[p[:, 0] == g, 1:].T
        data = E.sensor(g)
        z = data["pose"]
        b = RAY[k] * data["correct"][j, s, k, None]
        xy = turn(z[j, s, 2], b[:, :2]) + z[j, s, :2]
        correct = addresses.project(np.c_[xy, b[:, 2]], z[j, t], c)
        # The independent judge used the collector's 3D points, whereas the learner sees
        # fixed camera extrinsics and integrates planar steps. Verify exact reproduction
        # with the former and quantify discrepancies using the latter. Keep every case.
        _, distance, points, real = addresses.grade.judge_data(g)
        oracle = points[j, s, k].numpy().copy()
        oracle[:, 2] -= points[j, 0, 0, 2].numpy() - RAY[0, 2] * distance[j, 0, 0].numpy()
        assert addresses.project(oracle, real[j, t].numpy(), c).all()
        u, v, d = addresses.uvs(xy, b[:, 2], z[j, t])
        gap = np.maximum.reduce([u - (c % 9 + 1), v - (c // 9 + 1), c % 9 - u, c // 9 - v])
        assert gap.max() < 0.01 and (d > 0.05).all()
        for h in np.flatnonzero(~correct):
            borders.append([int(i) for i in (g, j[h], s[h], k[h], t[h], c[h])] + [float(gap[h])])
        n += int((~correct).sum())
    print("independent panel", len(p), "misses at exact geometry", n, flush=True)
    assert len(p) == 9944
    (ROOT / "projection_check.json").write_text(
        json.dumps(dict(eligible=len(p), archive_misses=0, planar_misses=n, cases=borders), indent=1) + "\n"
    )


@torch.no_grad()
def project(net, g, methods):
    # Prefix before *each* observation, not a sampled decoder label.
    src = np.load(DECK / f"x_{g}.npy", mmap_mode="r")
    body = net.belief
    input = torch.from_numpy(np.array(src)).float()
    m = body.mixers[-1]
    state = m.initial(len(src), "cpu")
    uv = [f.basis() for f in methods]
    pop = []
    s = C.attenuation(net, input).reshape(len(src), 1001, 2, 4).sum(2).exp()
    for j in range(1001):
        pop.append(torch.stack([f.population(state.ssm, o) for f, o in zip(methods, uv)]))
        x = input[:, 2 * j : 2 * j + 2]
        _, state = m(body.norms[-1](x), state)
    return torch.stack(pop, 2), s


def run():
    RUN.mkdir(exist_ok=True)
    tic = time.monotonic()
    check()
    calibration = reach()
    net, _, _ = network(2)
    methods = [variant(arm) for arm in ARMS]
    for g in E.DEV:
        file = RUN / f"population{g}.npz"
        if not file.exists():
            p, s = project(net, g, methods)
            with file.with_suffix(".tmp").open("wb") as f:
                np.savez(f, projected=p.numpy(), factor=s.numpy())
            file.with_suffix(".tmp").replace(file)
        build(g, calibration, True)
        print("group", g, "range", calibration, "time", time.monotonic() - tic, flush=True)


if __name__ == "__main__":
    run()
