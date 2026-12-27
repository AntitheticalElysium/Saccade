"""Frozen optical cue and held-out sensor calibration. Learner sees relative displacement and coarse RGB only."""

from pathlib import Path
import json
import sys
import time
from functools import lru_cache
import numpy as np
import torch
import scale
from cross import J, extra
from expected import S
from grade import read, ci
from view_model import Range
import optics

HERE = Path(__file__).parent
OUT = HERE / "run"


@lru_cache(None)
def model():
    z = torch.load(OUT / "pilot.pt", weights_only=False, map_location="cpu", mmap=True)
    m = Range()
    stem = "sensor.dnn."
    m.load_state_dict({k[len(stem) :]: v for k, v in z["model"].items() if k.startswith(stem)})
    return m.eval()


def comparison(x, d, u):
    # Average signed change in the robust comparison, both temporal directions.
    # All hypotheses see the same frame pairs and the overlap of the masks.
    a = torch.cat([x[:-1], x[1:]], 0)
    b = torch.cat([x[1:], x[:-1]], 0)
    q = torch.cat([d[:-1], d[1:]], 0)
    v = torch.cat([optics.inverse(u), u], 0)
    errors = []
    masks = []
    for h in (-0.08, 0.0, 0.08):
        step = v.clone()
        step[:, :2] *= np.exp(h)
        y, keep = optics.warp(b, q, step)
        errors.append(((a - y).abs().mean(1) + 0.025).log())
        masks.append(keep)
    valid = torch.stack(masks).all(0)
    score = (torch.stack(errors) * valid).sum((-1, -2)) / valid.sum((-1, -2)).clamp(min=1)
    out = score.view(3, 2, len(u)).mean(1)
    return torch.stack([out[2] - out[0], out[1], out[2] + out[0] - 2 * out[1]], -1)


class data:
    @staticmethod
    def batch(kind):
        if kind == "train":
            shards = range(10, 14)
            index = np.array([(a, b) for a in shards for b in range(24)])
            accurate = torch.cat([read(a, "instrument") for a in shards]).numpy()
            amp = np.random.default_rng(142).permutation(np.tile(np.arange(8) * 0.01, 12))
            observed = scale.disturb(accurate, amp, 2061)
            lists = {"measured": observed}
        else:
            assert kind in ("first", "other")
            index = J.panel[J.INDEX]
            accurate, bad = J.motions()
            lists = {"clean": accurate, "measured": bad}
        return index, accurate, lists


@torch.inference_mode()
def emit(kind):
    to = OUT / f"gain-{kind}.npz"
    if to.is_file():
        return
    index, u0, obs = data.batch(kind)
    signals = {k: [] for k in obs}
    depth = []
    source = {}
    t = time.monotonic()
    for i, (a, b) in enumerate(index):
        if int(a) not in source:
            source[int(a)] = read(a, "rgb")
        raw = source[int(a)][int(b)].float() / 255
        d = torch.cat([model()(part) for part in raw.split(192)])
        depth.append(d[:, 1::3, 1::3].flatten(1).numpy())
        for key, v in obs.items():
            step = torch.from_numpy(v[i, 1:])
            scores = torch.cat(
                [
                    comparison(raw[j : j + 129], d[j : j + 129], step[j : j + 128])
                    for j in range(0, len(step), 128)
                ]
            )
            assert scores.shape == (1000, 3)
            signals[key].append(scores.numpy())
        if (i + 1) % 8 == 0:
            print(kind, i + 1, round(time.monotonic() - t, 2), flush=True)
    for k in signals:
        signals[k] = np.stack(signals[k])
    with to.with_suffix(".partial").open("wb") as f:
        np.savez_compressed(
            f,
            index=index,
            u=u0,
            depth=np.stack(depth),
            **obs,
            **{"vision_" + k: v for k, v in signals.items()},
        )
    to.with_suffix(".partial").replace(to)


def rolling(cue, h):
    n = np.arange(cue.shape[1]) + 1
    summed = np.pad(cue.astype(np.float64).cumsum(1), ((0, 0), (1, 0)))
    start = (n - h).clip(0)
    return (summed[:, n] - summed[:, start]) / (n - start)


def fit(h):
    with np.load(OUT / "gain-train.npz") as f:
        x = f["vision_measured"][..., 0]
        score = rolling(x, h)
        v = f["measured"][:, 1:, :2].astype(np.float64)
        base = f["u"][:, 1:, :2]
        X = np.stack([np.ones_like(score), score], axis=-1)
        columns = (v[..., None] * X[:, :, None, :]).reshape(-1, 2)
        coeff = np.linalg.lstsq(columns, (base - v).reshape(-1), rcond=None)[0]
        const = (v * (base - v)).sum() / (v * v).sum()
    return dict(line=coeff.tolist(), fixed=float(const))


def predict(u, reading):
    x = u.copy().astype(np.float64)
    x[:, 1:, :2] *= 1.0 + reading[..., None]
    post = optics.integrate(torch.from_numpy(x))
    previous = torch.cat([post[:, :1], post[:, :-1]], 1)
    prior = optics.compose(previous, torch.from_numpy(u.astype(np.float64)))
    return post.numpy(), prior.numpy()


def grade(kind, parameters):
    raw = dict(np.load(OUT / f"gain-{kind}.npz"))
    assert np.array_equal(raw["index"], J.panel[J.INDEX])
    observations = raw["u"].astype(np.float64)
    clean = optics.integrate(torch.from_numpy(observations)).numpy()
    _, ii, mi, t, s, slots, cell = J.eligible()
    rank = np.lexsort((slots, s, ii))
    newest = np.full(len(mi), -1)
    newest[ii[rank]] = rank
    valid = newest >= 0
    m = mi[valid]
    time = t[valid]
    src = s[newest[valid]]
    sample = slots[newest[valid]]
    aim = cell[valid]

    def points(hit):
        return np.bincount(m, weights=hit, minlength=J.N)

    cnt = np.bincount(m, minlength=J.N)
    ray = optics.rays(9, "cpu").flatten(1).T.numpy()[sample] * raw["depth"][m, src, sample, None]

    def metric(steps, gain):
        post, pre = predict(steps, gain)
        y = post[m, src]
        xyz = np.c_[y[:, :2] + J.drift.turn(ray[:, :2], y[:, 2]), ray[:, 2]]
        got = J.addresses.project(xyz, pre[m, time], aim)
        distance = np.linalg.norm(post[:, 200:, :2] - clean[:, 200:, :2], axis=-1)
        return points(got), distance.mean(1)

    info = dict(draws=J.N, count=int(valid.sum()))
    for key in ("clean", "measured"):
        u = raw[key].astype(np.float64)
        err = raw["vision_" + key][..., 0]
        base = metric(u, np.zeros_like(err))
        delta = u[:, 1:, :2]

        def average(m):
            return (m * delta).sum(-1) / (delta * delta).sum(-1).clip(min=0.01)

        target = average(observations[:, 1:, :2] - delta)
        tests = info[key] = dict(base=J.ratios(base[0], cnt), naive=ci(base[1]))

        def summary(g):
            r, d = metric(u, g)
            return dict(
                address=J.ratios(r, cnt),
                metric=ci(d),
                shift=J.ratios(r - base[0], cnt),
                delta=ci(d - base[1]),
                correction=ci(g.mean(1)),
                spread=ci(g.std(1)),
            )

        for h, model in parameters.items():
            signal = rolling(err, h)
            g = model["line"][0] + model["line"][1] * signal
            stats = tests[h] = summary(g)
            stats["slope"] = float(model["line"][1])
            if key == "measured":
                stats["corr"] = ci(np.array([np.corrcoef(a, b)[0, 1] for a, b in zip(target, g)]))
            if h == 32:
                for v, x in (("other", np.roll(g, 1, axis=0)), ("constant", np.full_like(g, model["fixed"]))):
                    tests[v] = summary(x)
                    tests[v]["signal_over_control"] = J.ratios(metric(u, g)[0] - metric(u, x)[0], cnt)
            print(kind, key, h, np.round(stats["shift"], 4), np.round(stats["delta"], 4), flush=True)
    return info


if __name__ == "__main__":
    torch.set_num_threads(1)
    if sys.argv[1] == "collect":
        emit("train")
        emit("first")
        with extra():
            emit("other")
    elif sys.argv[1] == "score":
        methods = {n: fit(n) for n in (1, 8, 32, 64)}
        scores = dict(fit=methods, first=grade("first", methods))
        with extra():
            scores["other"] = grade("other", methods)
        (HERE / "gain.json").write_text(json.dumps(scores, indent=1, allow_nan=False, default=float) + "\n")
