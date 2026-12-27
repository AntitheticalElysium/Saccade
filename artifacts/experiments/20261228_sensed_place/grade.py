"""Scoring is separate from fitting. No fine-tuning, alignment per episode or future lookups."""

import json
import sys
import math
import torch
import numpy as np

import data_view as D
import optics as O
from view_model import Local, command_order, noisy_instrument


def fetch(label):
    fn = D.OUT / (label + ".pt")
    state = torch.load(fn, map_location="cpu", weights_only=True)
    mode = state["meta"]["args"]["mode"]
    if "variant" in state["meta"]:
        from joint_view import Restore

        model = Restore(state)
    else:
        model = Local(mode)
        model.load_state_dict(state["state"])
    model.eval()
    return model


def judge_data(group):
    # Geometry for grading only, never loaded in the fitting script or by a video model.
    src = D.ROOT / f"artifacts/maze_v2/shard-{group:06d}.pt"
    ys = torch.load(src, weights_only=False, mmap=True, map_location="cpu")["episodes"]
    geom = torch.stack([e["geometry"] for e in ys]).float()
    d = geom[:, :, 12:336].reshape(*geom.shape[:2], 81, 4)
    mat = geom[:, :, :12].reshape(*geom.shape[:2], 3, 4)
    angle = torch.atan2(mat[..., 2, 1], mat[..., 2, 0])
    ground = geom[..., 336:339]
    origin = torch.cat([ground[:, 0, :2], angle[:, 0:1]], -1)
    step = geom[:, :, -3:]
    absolute = O.integrate(step.double(), origin.double()).float()
    # Check convention, including tilt and action direction, against archive.
    assert (absolute[..., :2] - ground[..., :2]).abs().max() < 0.0005
    offset = O.pack(absolute, d[..., 3], step)
    correction = ground[..., 2:3]
    assert (offset[..., 12:336].reshape(*d.shape)[..., :2] - d[..., :2]).abs().max() < 0.001
    assert (offset[..., 12:336].reshape(*d.shape)[..., 2] + correction - d[..., 2]).abs().max() < 0.001
    return step, d[..., 3], d[..., :3], absolute


def read(group, name):
    return torch.load(D.OUT / f"{name}{group:02d}.pt", weights_only=True, mmap=True, map_location="cpu")


@torch.inference_mode()
def infer(net, group, how=None, cache=None):
    name = D.OUT / f"pred-{cache}-{group}.npz"
    if cache and name.is_file():
        with np.load(name) as h:
            return [torch.from_numpy(h[k]) for k in ("step", "distance")]
    x = read(group, "rgb")
    if net.mode in ("instrument", "noisy"):
        moves = read(group, "instrument")
        if how == "noise" or (how is None and net.mode == "noisy"):
            moves = noisy_instrument(moves, 1205 + group)
        u = moves
    elif net.mode in ("action", "video", "both"):
        cmd = command_order(read(group, "command")) if net.mode != "video" else None
        u = torch.zeros(len(x), x.size(1), 3)
        for lane in range(len(x)):
            obs = x[lane].float() / 255.0
            a = cmd[lane] if cmd is not None else None
            u[lane, 1:] = net.pair(obs[:-1], obs[1:], a)
    else:
        raise ValueError(net.mode)
    if hasattr(net, "refine"):
        v, dist = net.refine(x, u, group)
    else:
        dist = torch.cat(
            [net.distance(p.float() / 255.0)[:, 1::3, 1::3].flatten(1) for p in x.flatten(0, 1).split(256)]
        ).view(len(x), -1, 81)
        v = u
    assert torch.isfinite(v).all() and torch.isfinite(dist).all()
    if cache:
        with name.with_suffix(".partial").open("wb") as fp:
            np.savez_compressed(fp, step=v.numpy(), distance=dist.numpy())
        name.with_suffix(".partial").replace(name)
    return v, dist


def ci(x):
    x = np.array(x)
    assert x.ndim == 1 and np.isfinite(x).all()
    b = np.random.default_rng(982).integers(len(x), size=(4096, len(x)))
    return [x.mean(), *np.quantile(x[b].mean(1), [0.025, 0.975])]


def score(u, d, truth, scale=1.0):
    ref, z, points, absolute = truth
    step = u.clone()
    step[..., :2] *= scale
    v = d * scale
    position = O.integrate(step.double()).float()
    rel = O.integrate(ref.double()).float()

    def avg(v):
        return v.flatten(1).mean(1)

    def valid(x, ok):
        return (x.float() * ok).flatten(1).sum(1) / ok.flatten(1).sum(1).clamp(min=1)

    ok = (z < 25) & (z > 0.05)
    diff = (v / z.clamp(min=0.01)).log()

    def angle(z):
        return torch.atan2(z.sin(), z.cos()).abs() * 180 / math.pi

    s = dict(
        visible_fraction=avg(ok.float()),
        log_abs=valid(diff.abs(), ok),
        absrel=valid((diff.exp() - 1).abs(), ok),
        within=valid(diff.abs() < math.log(1.25), ok),
        sky=valid(v >= 25, ~ok),
        step=avg((step[:, 1:, :2] - ref[:, 1:, :2]).norm(dim=-1)),
        bias=avg((step[:, 1:, 2] - ref[:, 1:, 2]) * 180 / math.pi),
        yaw=avg(angle(step[:, 1:, 2] - ref[:, 1:, 2])),
        absolute=avg((rel[..., :2] - position[..., :2]).norm(dim=-1)),
        scale_ratio=valid(diff, ok).exp(),
    )
    for n in [1, 4, 8, 32, 64, 256, 1000]:

        def movement(g):
            return O.rot(g[:, n:, :2] - g[:, :-n, :2], -g[:, :-n, 2])

        e = (movement(rel) - movement(position)).norm(dim=-1)
        turns = angle((position[:, n:, 2] - position[:, :-n, 2]) - (rel[:, n:, 2] - rel[:, :-n, 2]))
        s[f"pos{n}"] = avg(e)
        s[f"yaw{n}"] = avg(turns)
        if n == 1:
            s["large_step"] = avg((e > 0.125).float())
        if n in (1, 8, 64):
            # Where does an earlier surface appear now? Count wrong and missing
            # projections jointly. Geometry of the test never selects a response.
            y = O.rays(9, "cpu").flatten(1).T
            indices = slice(0, -n, 4)

            def back(g, x):
                src = g[:, indices]
                tgt = g[:, n::4]
                disp = O.rot(src[..., :2] - tgt[..., :2], -tgt[..., 2])
                a = src[..., 2] - tgt[..., 2]
                r = y * x[:, indices, ..., None]
                xy = O.rot(r[..., :2], a[..., None]) + disp[..., None, :]
                forward, left = xy.unbind(-1)
                h = r[..., 2]
                zed = O.C * forward - O.S * h
                px, py = (
                    (O.CENTER - O.FOCAL * left / zed.clamp(min=0.05)) / 7,
                    (O.CENTER - O.FOCAL * (O.S * forward + O.C * h) / zed.clamp(min=0.05)) / 7,
                )
                inside = (zed > 0.05) & (px >= 0) & (px < 9) & (py >= 0) & (py < 9)
                return torch.stack([px, py], -1), inside

            a, k = back(rel, z)
            b, inside = back(position, v)
            keep = k & ok[:, indices]
            dist = (b - a).norm(dim=-1)
            s[f"proj{n}"] = valid(inside & (dist < 0.5), keep)
            s[f"bin{n}"] = valid(inside & (a.floor() == b.floor()).all(-1), keep)
    return {k: q.double().numpy() for k, q in s.items()}


def calibration(net, stamp):
    truth = judge_data(0)
    _, d = infer(net, 0, cache=stamp)
    z = truth[1]
    good = (z > 0.05) & (z < 25)
    return float((z[good] / d[good]).log().mean().exp())


def mean(scores):
    return {k: ci(np.concatenate([x[k] for x in scores])) for k in scores[0]}


@torch.inference_mode()
def report(split, labels):
    out = {}
    s = D.SPLIT[split]
    for stamp in labels:
        net = fetch(stamp)
        scale = calibration(net, stamp) if net.mode in ("video", "both", "action") else 1.0
        results = []
        for group in s:
            pred, d = infer(net, group, cache=stamp)
            results.append(score(pred, d, judge_data(group), scale=scale))
        raw = {k: np.concatenate([v[k] for v in results]) for k in results[0]}
        np.savez_compressed(D.OUT / f"raw-{split}-{stamp}.npz", **raw)
        out[stamp] = dict(scale=scale, scores=mean(results))
        print(
            stamp,
            "scale",
            round(scale, 4),
            *[
                f"{k}={raw[k].mean():.3f}"
                for k in [
                    "within",
                    "absrel",
                    "log_abs",
                    "sky",
                    "step",
                    "yaw",
                    "pos8",
                    "pos64",
                    "yaw64",
                    "pos1000",
                    "yaw1000",
                    "proj1",
                    "proj8",
                    "proj64",
                ]
            ],
            flush=True,
        )
        (D.HOME / f"{split}_{stamp}.json").write_text(
            json.dumps(out[stamp], indent=1, allow_nan=False) + "\n"
        )
    return out


if __name__ == "__main__":
    report(sys.argv[1], sys.argv[2:])
