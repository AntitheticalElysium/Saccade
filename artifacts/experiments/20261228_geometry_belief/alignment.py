"""Signed evidence from real sensor returns. No semantic landmarks and no simulator addresses.
Only the cohort supplies two candidate times. Recovered relative motion supplies the teaching comparison.
"""

import json, time, sys, torch
import numpy as np
from pathlib import Path
from cohort import OUT, O, N, RAY, GROUPS
from survey import turn

ROOT = Path(__file__).resolve().parent
torch.set_num_threads(1)
FIT = tuple(range(10, 20))
EARLY = (20,)
DEV = (2, 3, 4, 5)
FILES = OUT / "align"


def sensor(g):
    with np.load(OUT / f"rays{g}.npz") as a:
        return {k: a[k] for k in ("rgb", "correct", "estimated", "motion", "pose")}


def labels(g):
    with np.load(OUT / f"pairs{g}.npz") as a:
        return {k: a[k] for k in a}


def view(p, i, t, cells, source):
    dep = p[source][i, t][:, cells]
    rgb = p["rgb"][i, t][:, cells].astype(np.float32) / 255.0
    point = RAY[cells] * dep[..., None]
    p0 = point.reshape(len(dep), 3, -1, 3)
    delta = np.diff(p0[..., :2], axis=-2)
    pad = np.zeros_like(p0[..., :1, :2])
    lengths = (delta**2).sum(-1, keepdims=True)
    a = np.concatenate([pad, delta], axis=2)
    b = np.concatenate([delta, pad], axis=2)
    # Tangent to a surface in the horizontal plane, taking the nearer neighbour.
    w = np.where(((a * a).sum(-1, keepdims=True) < (b * b).sum(-1, keepdims=True)), a, b)
    w[:, :, 0] = b[:, :, 0]
    w[:, :, -1] = a[:, :, -1]
    d = w.reshape(len(dep), -1, 2)
    normal = d[..., ::-1] * np.array([-1.0, 1.0], np.float32)
    normal /= np.maximum(1e-6, np.linalg.norm(normal, axis=-1, keepdims=True))
    valid = (dep > 0.1) & (dep < 16)
    return point, normal, rgb, valid


def compare(p, q, g, noise, source, swapped=False):
    i, t, s = q["j"], q["t"], q["s"]
    old = np.repeat(i, 2)
    target = np.repeat(t, 2)
    a, ua, ca, va = view(p, old, s.flatten(), O, source)
    b, ub, cb, vb = view(p, (old + 2) % 24 if swapped else old, target, N, source)
    delta = q["relation"] + noise
    # Measurements from the old view expressed in the coordinate system of the live camera.
    heading = q["heading"].reshape(-1, 1)
    a0 = turn(heading, a[..., :2]) + delta.reshape(-1, 1, 2)
    ao = turn(heading, ua)
    x, y = (b[:, None, :, :2] - a0[:, :, None, :2]).transpose(3, 0, 1, 2)
    z = b[:, None, :, 2] - a[:, :, None, 2]
    hue = ((cb[:, None] - ca[:, :, None]) ** 2).sum(-1)
    valid = (va[:, :, None] & vb[:, None, :]).astype("float32")
    ap, ar = ao[:, :, 0, None], ao[:, :, 1, None]
    bp, br = ub[:, None, :, 0], ub[:, None, :, 1]
    # A planar surface provides stronger evidence across its normal than along it.
    ax, bx = ap**2, bp**2
    ay, by = ap * ar, bp * br
    xx = (ax + bx) * 0.5
    xy = (ay + by) * 0.5
    yy = 1.0 - xx
    dot = (ap * bp + ar * br) ** 2
    rx, ry = xx * x + xy * y, xy * x + yy * y
    d2 = x * x + y * y
    channels = []
    for span in (0.30, 0.78, 1.35):
        space = np.exp(-0.5 * d2 / span**2) * valid
        for rich in [0, 1]:
            if rich:
                weight = space * np.exp(-0.5 * (hue / 0.17**2 + z * z / 0.18**2)) * (0.12 + 0.88 * dot)
            else:
                weight = space * np.exp(-0.5 * z * z / 0.55**2)
            total = weight.sum((1, 2))
            w = weight / (total + 0.08)[:, None, None]

            def av(u):
                return (w * u).sum((1, 2))

            channels.extend(
                [
                    np.log1p(total),
                    av(x),
                    av(y),
                    av(x * x),
                    av(y * y),
                    av(x * y),
                    av(z * z),
                    av(hue),
                    av(xx),
                    av(xy),
                    av(dot),
                    av(rx),
                    av(ry),
                    av(rx**2 + ry**2),
                ]
            )
    h = np.stack(channels, -1).reshape(len(i), 2, -1)
    assert np.isfinite(h).all()
    return h


def noise_samples(n, g, k, kind):
    r = np.random.default_rng([3988, g, k])
    z = (r.normal(size=(n, 2, 2)) * 0.5).astype("float32")
    if kind == "mixed":
        # 60% independent; 20% both clean; 10% one clean; 10% the same shift.
        a = r.random(n)
        z[a < 0.2] = 0
        z[(a >= 0.2) & (a < 0.3), 0] = 0
        z[(a >= 0.3) & (a < 0.4), 1] = z[(a >= 0.3) & (a < 0.4), 0]
    elif kind == "clean":
        z *= 0
    elif kind == "common":
        z[:, 1] = z[:, 0]
    elif kind == "one":
        z[:, 0] = 0
    elif kind != "independent":
        raise ValueError(kind)
    return z


def subset(q, index):
    return {k: v[index] for k, v in q.items()}


def make(g, fast=False):
    p = sensor(g)
    q = labels(g)
    n = len(q["j"])
    out = FILES / f"{g}.npz"
    seeds = range(5) if g in FIT else [7]
    r = np.random.default_rng([391, g])
    # Oversample real support in the training cohort. Never pass the support labels in.
    rows = {}
    for k in seeds:
        idx = np.where((q["kind"] == 0) | (r.random(n) < 0.23))[0] if g in FIT else np.arange(n)
        if fast:
            idx = idx[:96]
        kinds = ["mixed"] if g in FIT else ["independent", "common", "clean", "one", "wrong"]
        for kind in kinds:
            take = idx if kind in ("mixed", "independent") else idx[q["kind"][idx] == 0]
            corrupt = noise_samples(n, g, k, kind if kind != "wrong" else "independent")[take]
            for name in ["correct", "estimated"]:
                y = corrupt.copy()
                hs = []
                for a in range(0, len(take), 250):
                    b = slice(a, a + 250)
                    hs.append(compare(p, subset(q, take[b]), g, corrupt[b], name, kind == "wrong"))
                assert np.array_equal(y, corrupt)
                rows[f"{kind}_{k}_{name}"] = np.concatenate(hs)
            rows[f"{kind}_{k}_sample"] = take
            rows[f"{kind}_{k}_error"] = corrupt
    if not fast:
        with out.with_suffix(".tmp").open("wb") as s:
            np.savez(s, **rows)
        out.with_suffix(".tmp").replace(out)
    print(
        g, n, rows[next(iter(rows))].shape, round(sum(v.nbytes for v in rows.values()) / 1e6, 1), flush=True
    )


def build(gs):
    FILES.mkdir(exist_ok=True)
    tic = time.monotonic()
    for g in gs:
        if (FILES / f"{g}.npz").exists():
            continue
        make(g)
        print("time", round(time.monotonic() - tic, 2), flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "test":
        make(10, True)
    else:
        build(GROUPS if len(sys.argv) == 1 else list(map(int, sys.argv[1:])))
