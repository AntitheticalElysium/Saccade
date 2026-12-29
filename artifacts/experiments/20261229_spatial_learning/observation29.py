"""Make the comparison inputs from local RGB-D and odometry only.
Independent of the world weights and target. Never called on the card.
"""

from base29 import torch, np, G, RUN, HERE, sha, save, D, GPU

assert not GPU
import sys, time, json
from pathlib import Path

sys.path.append(str(HERE.parent / "20261227_spatial_belief"))
import alignment as E
import optics, drift
from survey import turn
from interval_data import local_sensor

OUT = RUN / "sensor"
OUT.mkdir(exist_ok=True)
N = 1001
MODES = ("good", "poor", "clean")
CFG = dict(
    clean=(0.0, 0.0, 0.0),
    good=(0.02, 0.02, 1.0),
    poor=(0.05, 0.05, 5.0),
    gain=(0.05, 0.0, 0.0),
    yaw=(0.0, 0.0, 5.0),
)


# The previous study used this seed and these perturbation sizes. The exact draws differ.
def motion(d, g, j, mode, seed=28439):
    if mode == "clean":
        return d.copy()
    s, n, h = CFG[mode]
    gen = np.random.default_rng([seed, g, j])
    step = d[1:].astype(np.float64)
    r = np.linalg.norm(step[:, :2], axis=1, keepdims=True)
    segment = (np.cumsum(r) // 20).astype(int)
    # Avoid binding the random draws to any future step.
    # Draw fixed-size streams, independent of the path beyond the prefix.
    a, b, c = gen.standard_normal(N), gen.standard_normal((N - 1, 2)), gen.standard_normal((N - 1, 1))
    out = step.copy()
    out[:, :2] = step[:, :2] * (1 + s * a[segment, None]) + n * r * b
    out[:, 2:] += np.radians(h) * np.sqrt(r / 100) * c
    return np.concatenate([np.zeros((1, 3)), out]).astype("float32")


def pick(p):
    # Closest earlier viewpoint outside the temporal window and a second, distinct older view.
    # Separation is in time, not in the map. No visibility or true-location test.
    u = np.c_[p[:, :2], 3 * np.cos(p[:, 2]), 3 * np.sin(p[:, 2])]
    r = (u * u).sum(-1)
    cost = r[:, None] + r[None, :] - 2 * (u @ u.T)
    t = np.arange(len(p))
    cost[t[None] + 5 > t[:, None]] = np.inf
    first = cost.argmin(1)
    cost[np.abs(t[None] - first[:, None]) < 16] = np.inf
    second = cost.argmin(1)
    second = np.where(np.isfinite(cost[t, second]), second, t)
    first = np.where(t >= 5, first, t)
    return np.stack([first, second], -1)


def field(view, pick_, sensors, action):
    n = len(view)
    assert n == 1001
    loc = view[pick_]
    signed = turn(-view[:, None, 2], loc[..., :2] - view[:, None, :2])
    angle = loc[..., 2] - view[:, None, 2]
    extra = np.stack(
        [
            signed[..., 0],
            signed[..., 1],
            np.sin(angle),
            np.cos(angle),
            np.log1p(np.arange(n)[:, None] - pick_),
        ],
        axis=-1,
    )
    item = dict(j=np.zeros(n, int), t=np.arange(n), s=pick_, relation=signed, heading=angle)
    pairs = {k: v[None] for k, v in sensors.items() if k in ("rgb", "correct")}
    tiles = []
    for start in range(0, n, 192):
        q = E.subset(item, slice(start, start + 192))
        tiles.append(E.compare(pairs, q, 0, np.zeros_like(q["relation"]), "correct"))
    x = np.concatenate([np.concatenate(tiles), extra], -1).astype("float32")
    x[pick_ == np.arange(n)[:, None]] = 0.0
    body = local_sensor(view, sensors, action, "correct")
    return torch.from_numpy(x), body


def senses(g):
    assert g in (2, 3, 4, 5) or 10 <= g <= 20 or 130 <= g < 142
    with np.load(G / f"run/rays{g}.npz") as z:
        rays = {k: z[k] for k in ("rgb", "correct", "motion")}
    src = D.shard("artifacts/maze_v2", g)
    assert all(x["split"] == ("train" if 10 <= g < 21 else "dev") for x in src) if g < 130 else True
    parts = []
    for j, r in enumerate(src):
        one = {k: v[j] for k, v in rays.items()}
        assert np.array_equal(one["motion"], r["geometry"][:, -3:].numpy())
        assert np.array_equal(one["correct"], r["geometry"][:, 12:336].reshape(-1, 81, 4)[..., 3].numpy())
        parts.append((one, r["actions_taken"]))
    return parts


def build(item, g, j, mode, seed=28439):
    raw, action = item
    step = motion(raw["motion"], g, j, mode, seed)
    measured = torch.from_numpy(step)
    p = optics.integrate(measured.double()).float()
    s = pick(p.numpy())
    x, b = field(p.numpy(), s, raw, action)
    assert x.isfinite().all() and b.isfinite().all()
    assert x.abs().max() < 5000
    return dict(pose=p, step=measured, selected=torch.from_numpy(s).short(), pairs=x.half(), body=b)


def dest(g, mode, seed=28439):
    return OUT / f"evidence-{g}-{mode}-{seed}.pt"


def settings():
    return dict(
        observer=sha(__file__),
        compare=sha(G / "alignment.py"),
        body=sha(G / "interval_data.py"),
        frame=sha(HERE.parent / "20261228_sensed_place/optics.py"),
    )


def cache(g, mode, seed=28439):
    path = dest(g, mode, seed)
    if path.exists():
        z = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
        assert z["source"] == settings()
        return
    data = senses(g)
    tic = time.monotonic()
    rows = [build(item, g, j, mode, seed) for j, item in enumerate(data)]
    tensors = {k: torch.stack([r[k] for r in rows]) for k in rows[0]}
    q = path.with_suffix(".tmp")
    torch.save(dict(source=settings(), data=tensors), q)
    q.replace(path)
    D.shard.cache_clear()
    print(g, mode, seed, round(time.monotonic() - tic, 3), flush=True)


def stats():
    moments = {}
    for mode in MODES:
        x = torch.load(dest(10, mode), map_location="cpu", mmap=True, weights_only=True)
        assert x["source"] == settings()
        for k in ["body", "pairs"]:
            x1 = x["data"][k].float()
            if k == "body":
                x1 = x1[:, 1:].flatten(0, 1)
            else:
                x1 = x1[x["data"]["selected"] < torch.arange(N)[None, :, None]]
            moments.setdefault(k, []).append(x1)
    output = {}
    for k, parts in moments.items():
        z = torch.cat(parts, 0)
        output[k] = torch.stack([z.mean(0), z.std(0).clamp_min(0.0001)]).tolist()
    save("stats", dict(tables=output, sources=settings()))


def verify():
    import data_view

    g, j = 10, 0
    a, b = senses(g)[:2]
    raw, action = a
    f = D.shard("artifacts/maze_v2", g)[j]["observations"]
    expected = (
        data_view.retina(f[:13, ..., :3])
        .float()
        .unfold(2, 3, 3)
        .unfold(3, 3, 3)
        .mean((-2, -1))
        .round()
        .byte()
        .reshape(13, 3, 81)
        .transpose(1, 2)
    )
    assert np.array_equal(expected.numpy(), raw["rgb"][:13])
    test = build(a, g, j, "poor")
    ref = test["pose"].numpy()
    info = dict(inputs=settings(), measurement=True, spans={})
    for t in [64, 254, 518, 738]:
        alt = raw["motion"].copy()
        alt[t:] = 0
        assert np.array_equal(motion(alt, g, j, "poor")[:t], test["step"].numpy()[:t])
        p = ref.copy()
        p[t + 1 :] += np.array([3.0, -2.0, 1.0])
        s = pick(p)
        x = {k: np.concatenate([v[:t], b[0][k][t:]]) for k, v in raw.items()}
        u = action.clone()
        u[t:] = (u[t:] + 2) % 6
        f, local = field(p, s, x, u)
        assert torch.equal(f[:t].half(), test["pairs"][:t])
        assert torch.equal(local[:t], test["body"][:t])
        assert np.array_equal(s[: t + 1], test["selected"].numpy()[: t + 1])
        peak = float((f[t] - test["pairs"][t].float()).abs().max())
        assert peak > 0
        info["spans"][t] = peak
    for mode in MODES:
        z = build(a, g, j, mode)
        p = z["pose"]
        assert np.abs(p.numpy()).max() < 200
        if mode == "clean":
            test = optics.integrate(torch.from_numpy(raw["motion"]).double()).float()
            assert torch.equal(test, p)
        assert torch.equal(z["step"], torch.from_numpy(motion(raw["motion"], g, j, mode)))
    save("sensor_check", info)
    print("ok", info)


if __name__ == "__main__":
    if sys.argv[1] == "verify":
        verify()
    elif sys.argv[1] == "stats":
        stats()
    else:
        modes = sys.argv[1].split(",")
        for g in map(int, sys.argv[2:]):
            for kind in modes:
                cache(g, kind)
