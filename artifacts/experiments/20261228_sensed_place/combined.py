"""Transfer the mature, normalized read on the two sizes. A pose or range label
never enters an optical model. Every statistic uses the real-time map version.
"""

import hashlib
import math
import os
import sys
import time
from types import ModuleType
import subprocess
import numpy as np
import torch
import addresses as A
from transfer import D, G, O, CACHE, SOURCES, panel, drift, command_order

os.environ["PLACE_DEV"] = "cpu"
file = SOURCES / "place.py"
name = str(file.relative_to(D.ROOT))
pinned = subprocess.check_output(["git", "show", "22571644:" + name], cwd=D.ROOT)
assert (
    hashlib.sha256(pinned).hexdigest() == "bffad0e1e0086e346950bb7464f90af0dab4fd7b48f43cdc1ec86c28f687dece"
)
sys.path.insert(0, str(SOURCES))
C = ModuleType("normalized_place")
C.__file__ = str(file)
exec(compile(pinned, str(file) + "@22571644", "exec"), C.__dict__)

INDEX = np.r_[25:37, 48:60]
WHICH = [tuple(map(int, q)) for q in panel[INDEX]]
N = 24


def records():
    source = torch.load(CACHE / "fresh.pt", map_location="cpu", mmap=True, weights_only=True)
    assert source["which"] == WHICH
    return source


def load_model():
    fn = D.OUT / "block.pt"
    assert (
        hashlib.sha256(fn.read_bytes()).hexdigest()
        == "232da81b1579352b315c7220041de74192077a606219015368837e227858859e"
    )
    ck = torch.load(fn, map_location="cpu", weights_only=False)
    net = C.Where().eval()
    net.load_state_dict(ck["nets"][4000])
    return net, C.Eye(ck["eye"]).eval(), ck["spread"]


def features(root, source, eye, spread):
    # The only roles of simulator data are generating the noisy sensor for a
    # controlled evaluation, the explicit oracle arms, and held-out scoring.
    clean = root in ("clean", "ideal")
    known = root in ("measured", "ideal")
    data = source["coarse"]
    if root in ("command", "video", "joint"):
        label = ("video" if root == "video" else "residual") + "_2401_2400"
        model = G.fetch(label)
        if root != "video":
            group = {sh: G.read(sh, "command") for sh, _ in set(WHICH)}
            action = torch.stack([group[sh][i] for sh, i in WHICH])
            prior = model.prior(command_order(action).flatten(0, 1)).reshape(N, -1, 3)
        if root in ("video", "joint"):
            reads = {sh: np.load(D.OUT / f"pred-{label}-{sh}.npz")["step"] for sh in set(k[0] for k in WHICH)}
            steps = torch.from_numpy(np.stack([reads[sh][i, 1:] for sh, i in WHICH])).float()
            if root == "video":
                prior = torch.nn.functional.pad(steps[:, :-1], (0, 0, 1, 0))
        else:
            steps = prior
    else:
        label = "noisy_2401_2400"
        if clean:
            steps = C.steps(source["pose"]).float()
        else:
            steps = torch.tensor(
                np.stack(
                    [
                        drift.sensed(x.numpy(), drift.ROBOTS["poor"], np.random.default_rng([7, j + 101]))
                        for j, x in enumerate(source["pose"])
                    ]
                ),
                dtype=torch.float32,
            )
        prior = steps
    if known:
        rel, solid = source["rel"], source["solid"]
        color = data
    else:
        model = G.fetch(label)
        groups = {sh: G.read(sh, "rgb") for sh in set(k[0] for k in WHICH)}
        rgb = torch.stack([groups[sh][i] for sh, i in WHICH])
        coords = rgb.reshape(N, 1001, 3, 9, 3, 9, 3).permute(0, 1, 3, 5, 2, 4, 6).reshape(N, 1001, 81, 27)
        assert torch.equal(coords, data[..., :27])
        pred = torch.cat([model.distance(chunk.float() / 255) for chunk in rgb.flatten(0, 1).split(128)])
        d = pred.reshape(N, 1001, 9, 3, 9, 3).transpose(3, 4).reshape(N, 1001, 81, 9)
        pixels = ((d / 0.1).log() * (255 / math.log(1000))).clamp(0, 255).round().byte()
        color = torch.cat([coords, pixels], -1)
        dist = d[..., 4]
        rel, solid = O.rays(9, "cpu").flatten(1).T * dist[..., None], dist < 25
    mean, std = spread
    seen = torch.stack([eye(q, z.float()).half() for q, z in zip(color, source["stats"])])
    return steps, prior, dict(rel=rel, solid=solid, look=(seen - mean.half()) / std.half()), label


def eligible():
    with np.load(A.fixture) as data:
        rows, edges = data["rows"], data["choices"].astype(int)
    retain = np.flatnonzero(np.isin(rows[:, 0], INDEX))
    edges = edges[np.isin(edges[:, 0], retain)]
    edges[:, 0] = np.searchsorted(retain, edges[:, 0])
    ix, s, c = edges.T
    rows = rows[retain]
    maze, t, d = rows[:, :3].astype(int).T
    maze = np.searchsorted(INDEX, maze)
    assert np.all(t[ix] - s >= 65)
    # For each query obtain the exact version of its old source at decision time.
    return rows, ix, maze, t, s, c, d


@torch.no_grad()
def run(key, smoke=False):
    root, late, *extras = key.split("-")
    late = int(late)
    target = D.OUT / f"combined-{key}.npz"
    if target.exists() and not smoke:
        print(key, "already complete")
        return
    then = time.monotonic()
    net, eye, spread = load_model()
    src = records()
    steps, prior, data, label = features(root, src, eye, spread)
    assert set(extras) <= {"wrong", "rotate", "height", "valid", "relative", "misclass"}
    if "height" in extras:  # diagnostic for the old convention of absolute height
        assert root == "estimated"
        data["rel"][..., 2] += 0.9
    if "relative" in extras:  # same shift applied to all coordinates
        assert root == "measured"
        data["rel"][..., 2] -= 0.9
    if "valid" in extras:  # diagnostic oracle for surface eligibility, never train on this
        assert root == "estimated"
        data["solid"] = src["solid"]
    if "misclass" in extras:
        assert root == "measured"
        data["solid"] = features("estimated", src, eye, spread)[2]["solid"]
    del src, eye
    rows, ix, maze, t, s, cell, d = eligible()
    xyz = torch.zeros((N, 1001, 3), dtype=torch.float64)
    if "rotate" in extras:
        xyz[:, 0] = torch.tensor([17.0, -14.0, 1.19])
    traj = C.Lives(data, torch.arange(N), xyz, steps)
    traj.path[:, 1:] = torch.nan
    online = xyz.clone()
    cov = torch.full((N, 1001, 3, 3), 0.0)
    old = np.zeros((len(s), 3), dtype=np.float64)
    bad = data["look"].roll(1, dims=2) if "wrong" in extras else None
    visited = np.zeros(len(s), dtype=np.int8)
    draw = torch.Generator().manual_seed(2)
    tap = []
    while traj.s < 1000:
        n = min(64, 1000 - traj.s)
        j = (traj.s < t[ix]) & (t[ix] <= traj.s + n)
        if np.any(j):
            # A 65-step absence forces all these sources to predate the active block.
            assert np.max(s[j]) <= traj.s
            old[j] = traj.path[maze[ix[j]], s[j]].numpy()
            visited[j] += 1
        obs = traj.stretch(net, 2048, 12, n, bad, True, draw)
        obs.pop("true")
        got = []
        for h in torch.arange(N).split(1):
            carry = None if traj.judge is None else [v[:, h].contiguous() for v in traj.judge]
            y, state = net(
                obs["x0"][h],
                obs["P0"][h],
                obs["u"][h],
                (obs["rel"][h], net.code(obs["look"][h]), obs["on"][h]),
                (obs["m"][h], net.code(obs["mlook"][h]), obs["a"][h], obs["ok"][h], obs["bulk"][h]),
                carry,
            )
            got.append((y[-1], state))
        out = [torch.cat(k) for k in zip(*(v[0] for v in got))]
        state = [torch.cat(k, 1) for k in zip(*(v[1] for v in got))]
        traj.lived(out, state)
        online[:, traj.now] = traj.path[:, traj.now]
        cov[:, traj.now] = out[1]
        if late:

            def move(x):
                return torch.cat([x[..., :2].double() + traj.mid, x[..., 2:].double()], -1)

            tap = (tap + [(move(out[0]), out[1], move(out[2]), out[3], obs["u"], traj.now)])[-late:]
            *args, indices = (torch.cat(q, 0 if k == 5 else 1) for k, q in enumerate(zip(*tap)))
            smoothed, V = C.carried_back(*args)
            ids = indices[:-1]
            traj.path[:, ids] = smoothed[:, :-1]
            traj.doubt[:, ids] = V[:, :-1].float()
            traj.var[:, ids] = ((V[:, :-1, 0, 0] + V[:, :-1, 1, 1]) / 2).float()
        if traj.s % 256 == 0 or traj.s == 64 or traj.s == 1000:
            print(key, traj.s, round(time.monotonic() - then, 2), flush=True)
        if smoke and traj.s >= 128:
            return
    assert np.all(visited == 1) and np.isfinite(old).all() and torch.isfinite(online).all()
    point = data["rel"][maze[ix], s, cell]
    if "height" in extras:
        point[..., 2] -= 0.9  # report all points from the optical center
    assert torch.isfinite(point).all()
    with target.with_suffix(".partial").open("wb") as f:
        np.savez_compressed(
            f,
            online=online.numpy(),
            old=old,
            cov=cov.numpy(),
            relative=point.numpy(),
            steps=steps.numpy(),
            prior=prior.numpy(),
            label=label,
        )
    target.with_suffix(".partial").replace(target)


if __name__ == "__main__":
    for candidate in sys.argv[1:]:
        run(candidate.split(":")[0], candidate.endswith(":smoke"))
