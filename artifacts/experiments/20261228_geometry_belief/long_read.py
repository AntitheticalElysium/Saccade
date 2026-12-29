"""Out-of-length diagnostic of the compact state. No change to the 1,001-step trained world."""

import json, time, sys
from pathlib import Path
from unittest.mock import patch
from collections import defaultdict
import numpy as np, torch
import confidence as L, walk_data as W, confidence_eval as CE, attribution as A, trust as T
from walk_data import E, ROOT, RUN, RAY, turn, addresses, drift, optics
import retina

BASE = E.OUT / "long"
STAMPS = np.arange(129, 4001, 8)


def walk_record(j):
    return dict(np.load(BASE / f"{j}.npz"))


def sense(x, lens):
    # Start relative to the first camera using only the local displacements.
    cam = x["cam"]
    rot = x["rotation"].reshape(-1, 3, 3)
    a = np.unwrap(np.arctan2(-rot[:, 1, 2], -rot[:, 0, 2]))
    pose = np.c_[cam[:, :2], a]
    delta = torch.from_numpy(drift.between(pose[:-1], pose[1:]))
    measured = np.vstack([np.zeros(3), optics.integrate(delta).numpy()])
    rgb = torch.from_numpy(x["rgb"]).permute(0, 3, 1, 2)
    patch = rgb.unfold(2, 3, 3).unfold(3, 3, 3).float().mean((-2, -1)).round().byte()
    image = patch.reshape(len(pose), 3, 81).transpose(1, 2)
    d = torch.cat([lens.distance(v.float() / 255.0)[:, 1::3, 1::3].flatten(1) for v in rgb.split(80)])
    return dict(
        estimated=d[None].numpy(),
        rgb=image[None].numpy(),
        pose=measured[None].astype("float32"),
        correct=x["depth"][None],
    )


def prepare(pose, p, g, j, dist):
    with patch.object(W, "TIMES", STAMPS):
        anchors = W.choose(pose, dist)
        proposals, features = W.all_features(p, g, pose, anchors, "estimated")
    # The original evaluator stores candidates at every step after 128 and indexes
    # those arrays by absolute time minus 129. Only the eight-step grid is consumed.
    expand = lambda z, axis: np.repeat(z, 8, axis=axis)
    return dict(
        s=expand(anchors, 1),
        pose=pose,
        estimated=expand(proposals, 2),
        estimated_fields=expand(features.half().numpy(), 1),
    )


def step(horizon, p, mu):
    cue, ids, sig, alpha, beta = p
    h = torch.zeros(2, 24)
    out = torch.empty(horizon, 2, 24)
    k = cue[0, ids[0]]
    for t in range(horizon):
        out[t] = h
        if t >= 129 and (t - 129) % 8 == 0:
            i = (t - 129) // 8
            key = k[i]
            predicted = key @ h.mT
            h = h + (sig[0, i] * alpha[0, i, :, None] - beta[0, i, :, None] * predicted).mT @ key
        h = h * mu
    return out


def shifts(s, t, h, p, info):
    cue = p[0][0, s]
    value = (h[t] @ cue[:, :, None]).squeeze(-1)
    trace = T.trace(h[None, STAMPS], *p[2:])
    choice = (t - 130) // 8
    features = T.features(trace[0, choice.clip(min=0)], value, h[t])
    trust = T.readout(features, info)["selected"]
    trust[choice < 0] = 0
    return (value * trust[:, None]).numpy(), value.numpy(), trust.numpy()


def hit(pose, depth, s, k, t, cell):
    d = RAY[k] * depth[s, k, None]
    v = pose[s]
    filed = v[:, :2] + turn(v[:, 2], d[:, :2])
    return lambda step: addresses.project(np.c_[filed + step, d[:, 2]], pose[t], cell).astype(float)


@torch.no_grad()
def run(ids):
    models = {}
    cal = T.selected()
    mu = json.loads((ROOT / "attribution.json").read_text())["fade"]
    for seed in E.SEEDS:
        for what, mode, div in [
            ("time", "time", 1.0),
            ("shared", "shared", 1.0),
            ("compressed", "time", 4.0),
        ]:
            m = L.restore(mode, seed)[0]
            m.time = torch.arange(4001, dtype=torch.float32) / div
            models[seed, what] = m
    dist = W.reach()
    lens = retina.grade.fetch("noisy_2401_2400").eval()
    start = time.monotonic()
    for j in ids:
        name = BASE / f"grades-{j}.npz"
        if name.exists():
            continue
        v = walk_record(j)
        g = int(v["group"])
        p = sense(v, lens)
        s, k, t, cell = v["rows"].T
        assert (t - s >= 65).all()
        correct = hit(p["pose"][0], p["correct"][0], s, k, t, cell)(0.0)
        answers = dict(s=s, t=t, cell=cell, physical=correct)
        for grade in W.CONDITIONS:
            current = W.perceived(p["pose"], g * 24 + j, grade)
            candidates = prepare(current, p, g, j, dist)
            measure = hit(current[0], p["estimated"][0], s, k, t, cell)
            answers[grade + "_base"] = measure(0.0)
            for ix, seed in enumerate(E.SEEDS):
                for tag in ("time", "shared", "compressed"):
                    m = models[seed, tag]
                    q = CE.params(m, candidates, "estimated", ix, STAMPS)
                    a = step(4001, q, mu)
                    z, r, trust = shifts(s, t, a, q, cal[str(seed)])
                    answers[f"{grade}_{tag}_{seed}"] = measure(z if tag != "shared" else r)
                    if tag == "time":
                        answers[f"{grade}_raw_{seed}"] = measure(r)
                        answers[f"{grade}_weight_{seed}"] = trust
                        answers[f"kernel_{seed}"] = (q[0][0, s] * q[0][0, t]).sum(-1).numpy()
        with name.with_suffix(".part").open("wb") as f:
            np.savez(f, **answers)
        name.with_suffix(".part").replace(name)
        print("graded", j, len(t), round(time.monotonic() - start, 1), flush=True)


def table(size):
    series = [np.load(BASE / f"grades-{i}.npz") for i in range(size)]
    x = {k: np.concatenate([r[k] for r in series]) for k in series[0]}
    distance = x["t"] - x["s"]
    clock = np.mean([x[f"kernel_{k}"] for k in E.SEEDS], 0)
    maze = np.repeat(np.arange(size), [len(v["t"]) for v in series])
    assert x["physical"].mean() > 0.99
    doc = {}
    buckets = dict(
        all=distance > 0,
        early=x["t"] < 1000,
        late=x["t"] >= 3000,
        mid_age=(distance >= 257) & (distance <= 1000),
        old=distance > 1000,
        far=distance > 2000,
        reappearing_similarity=(distance > 1000) & (clock > 0.35),
        weak_similarity=(distance > 1000) & (clock <= 0),
        late_short=(x["t"] >= 3000) & (distance <= 256),
    )
    for grade in W.CONDITIONS:
        z = doc[grade] = {}
        for tag, mask in buckets.items():
            if not mask.any():
                continue
            m = maze[mask]
            avg = lambda k: np.mean([x[f"{grade}_{k}_{s}"][mask] for s in E.SEEDS], 0)
            score = lambda a: E.interval(a, m)
            base = x[grade + "_base"][mask]
            a = z[tag] = dict(
                n=len(m),
                worlds=len(np.unique(m)),
                file=score(base),
                mean_similarity=float(clock[mask].mean()),
            )
            for name in ("time", "raw", "shared", "compressed"):
                v = avg(name)
                a[name] = dict(placement=score(v), gain=score(v - base), vs_time=score(v - avg("time")))
            print(
                grade,
                tag,
                len(m),
                a["worlds"],
                round(base.mean(), 3),
                np.round(a["time"]["gain"], 4),
                flush=True,
            )
    (ROOT / "long.json").write_text(
        json.dumps(dict(truth=float(x["physical"].mean()), walks=len(series), results=doc), indent=1) + "\n"
    )


if __name__ == "__main__":
    run(list(map(int, sys.argv[1:])) if sys.argv[1:] else list(range(24)))
    if not sys.argv[1:]:
        table(24)
