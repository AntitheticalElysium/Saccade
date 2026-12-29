"""Paired localization pressure test. The per-step decision cannot read a later code."""

from pathlib import Path
import sys
import json
import time
import numpy as np
import torch
from unittest.mock import patch

H = Path(__file__).resolve().parent
ROOT = H.parent / "20261227_spatial_belief"
sys.path.insert(0, str(ROOT))
import often as o  # noqa: E402

C = o.LIVES.parent / "often"
OUT = H / "run"
SPLIT = np.arange(5, 25)
rng = np.random.default_rng(2471)
DRAW = rng.integers(0, len(SPLIT), (6000, len(SPLIT)))
CONFIG = ("none", "every01", "eighth01", "every04", "eighth04", "block01", "future01")
getter = o.life
ask = o.ask


def data(n):
    return np.load(o.LIVES / f"maze-{n:02d}.npz")["look"].astype(np.float32)


def constants():
    base = np.concatenate([data(j) for j in range(1, 5)])
    return base.mean((0, 1)), base.std((0, 1))


def encode(x, parameters=None):
    mean, std = (x.mean((0, 1)), x.std((0, 1))) if parameters is None else parameters
    z = (x - mean) / (std + 1.0e-6)
    return z / np.linalg.norm(z, axis=-1, keepdims=True).clip(1.0e-12)


def check(time_index, n, p):
    x = data(n)
    y = x.copy()
    y[time_index + 1 :] = x[time_index]
    leak = np.max(abs(encode(x)[: time_index + 1] - encode(y)[: time_index + 1]))
    clean = np.max(abs(encode(x, p)[: time_index + 1] - encode(y, p)[: time_index + 1]))
    assert clean == 0 and leak > 0
    return leak, clean


def masks(geo):
    true, rel, solid, _ = geo
    t = np.arange(len(true))[:, None]
    same = o.before(true, rel, solid, 0.25)
    # Now exclude ANY intervening sighting of the scored 25 cm voxel.
    with patch.object(o, "OLD", 0):
        recent = o.before(true, rel, solid, 0.25)
    sample = (t >= 200) & (t % 10 == 0) & (same[0] >= 0)
    strict = sample & (recent[0] == same[0])
    assert np.all((t - same[0])[sample] >= 65)
    assert np.all((t - recent[0])[strict] >= 65)
    return same, sample, strict


def read(n, tag):
    hit = []
    for path in C.glob(f"read-poor-{n}-*.npz"):
        with np.load(path) as v:
            if tag in v:
                hit.append(v[tag])
    assert len(hit) == 1, (n, tag, len(hit))
    return hit[0]


def source(n):
    t0 = time.monotonic()
    scale = constants()
    records = getter(n)
    true, rel, solid, previous = records
    assert np.allclose(encode(data(n)), previous)
    z = encode(data(n), scale)
    judges = torch.load(C / "judges.pt", map_location="cpu", weights_only=True)
    old, ok, use = masks(records)
    events = {"sample": int(ok.sum()), "strict": int(use.sum()), "suffix": check(225, n, scale)}
    times, cells = np.where(ok)
    # Include pairs on different surfaces as a collapse control.
    control = np.random.default_rng(n + 1467)
    actual = o.lay(rel, true)
    same_early = old[0][ok]
    news = control.integers(0, 81, size=len(times))
    diff = solid[same_early, news] & (
        np.linalg.norm(actual[times, cells] - actual[same_early, news], axis=1) > 1.0
    )

    def rates(d):
        return [
            float(np.mean(d[ix] < cut)) for ix in [np.ones(len(times), bool), use[ok]] for cut in [0.25, 0.5]
        ]

    for tag in ["never", "every-answers0.1", "eighth-answers0.4", "every-doubt"]:
        b = read(n, tag)
        np.testing.assert_array_equal(b[:, 0], times)
        events["published_" + tag] = rates(b[:, 1])
    exact = np.linalg.norm(actual[ok] - actual[same_early, old[1][ok]], axis=1)
    events["exact"] = rates(exact)
    for name in CONFIG:
        if name == "none":
            way = None
        else:
            way = (8 if name.startswith("eighth") else 1, "answers0." + name[-1])

        def causal(j):
            assert j == n
            return true, rel, solid, previous if name == "future01" else z

        def shared(pose, t, seen, filed, row, cell, count, gen):
            at = (t // 64) * 64 if name == "block01" else t - 64
            capacity = np.searchsorted(row, at)
            if name != "block01":
                assert count == capacity
            return ask(pose, t, seen, filed, row, cell, capacity, np.random.default_rng([8, n, t]))

        targets = OUT / f"schedule-{n:02d}-{name}.npz"
        if not targets.is_file():
            with patch.object(o, "life", causal), patch.object(o, "ask", shared):
                path, _, trust, _ = o.walk(n, "poor", way, judges)
            with targets.with_suffix(".partial").open("wb") as f:
                np.savez_compressed(f, pose=path, trust=trust)
            targets.with_suffix(".partial").replace(targets)
        with np.load(targets) as v:
            path = v["pose"]
        places = o.lay(rel, path).astype(np.float32)
        d = np.linalg.norm(o.lay(rel, path)[ok] - places[same_early, old[1][ok]], axis=1)
        false = np.linalg.norm(places[ok][diff] - places[same_early[diff], news[diff]], axis=1)
        error = np.linalg.norm(path[:, :2] - true[:, :2], axis=1)
        angle = np.abs((path[:, 2] - true[:, 2] + np.pi) % (np.pi * 2) - np.pi)
        events[name] = rates(d) + [
            float(np.median(error[200:])),
            float(np.mean(error[200:])),
            float(np.mean(error[500:] < 0.5)),
            float(np.mean(angle[200:]) * 180 / np.pi),
            float(np.mean(false < 0.25)),
        ]
        if name == "none":
            np.testing.assert_allclose(events[name][:4], events["published_never"], rtol=0, atol=1.0e-12)
        print(n, name, np.round(events[name], 4), round(time.monotonic() - t0, 1), flush=True)
    q = OUT / f"freq-{n:02d}.json"
    q.write_text(json.dumps(events, default=lambda n: n.tolist(), allow_nan=False))


def report():
    r = [json.loads((OUT / f"freq-{i:02d}.json").read_text()) for i in SPLIT]
    names = [
        "all25",
        "all50",
        "strict25",
        "strict50",
        "median_xy",
        "mean_xy",
        "half_last",
        "mean_degrees",
        "false_close",
    ]

    def ci(vals):
        x = np.asarray(vals)
        q = np.c_[x.mean(0), np.quantile(x[DRAW].mean(1), [0.025, 0.975], axis=0).T]
        return dict(zip(names, q))

    def grab(key):
        return np.stack([q[key] for q in r])

    measured = {k: ci(grab(k)) for k in r[0] if k not in ("sample", "strict", "suffix")}
    diff = {}
    for a, b in [
        ("every01", "eighth04"),
        ("every01", "eighth01"),
        ("every04", "eighth04"),
        ("every01", "every04"),
        ("every01", "block01"),
        ("every01", "future01"),
        ("every01", "none"),
        ("published_every-answers0.1", "published_eighth-answers0.4"),
    ]:
        diff[a + "_minus_" + b] = ci(grab(a) - grab(b))
    out = dict(measured=measured, differences=diff, maze=SPLIT, summary=r)
    for k, v in {**measured, **diff}.items():
        print(k, *[np.round(v[f], 4) for f in ["all25", "strict25"]], round(v.get("mean_xy", [0])[0], 2))
    print("tested", sum(x["sample"] for x in r), "strict", sum(x["strict"] for x in r))
    (H / "frequency.json").write_text(
        json.dumps(out, default=lambda v: v.tolist(), indent=1, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    if sys.argv[1] == "report":
        report()
    else:
        for i in SPLIT[int(sys.argv[1]) :: int(sys.argv[2])]:
            source(int(i))
