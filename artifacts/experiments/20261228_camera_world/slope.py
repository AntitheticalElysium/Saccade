"""Evaluate the signed correction from one photometric derivative on the current observation."""

import sys
from pathlib import Path
import numpy as np
import torch
import json
from unittest.mock import patch
from cross import extra, J
import gain
import scale
import link
import optics as O
from grade import read
from view_model import error

HOME = Path(__file__).parent
OUT = HOME / "run"


def local(x, d, u, verify=False):
    a = torch.cat([x[:-1], x[1:]])
    b = torch.cat([x[1:], x[:-1]])
    v = torch.cat([d[:-1], d[1:]])
    z = torch.cat([O.inverse(u), u])
    delta = torch.zeros(len(u), dtype=d.dtype, requires_grad=True)
    dw = delta.repeat(2).exp()
    steps = torch.cat([z[:, :2] * dw[:, None], z[:, 2:]], 1)
    if verify:
        v = v.clone().requires_grad_()
    pred, mask = O.warp(b, v, steps)
    objective = error(a, pred, mask).sum() * 0.5
    if verify:
        ds, dd = torch.autograd.grad(objective, (delta, v))
        dr = (dd * v).sum((-1, -2)).view(2, len(u)).sum(0)
        return ds, dr
    return torch.autograd.grad(objective, delta)[0]


def check():
    x = read(10, "rgb")[0, :129].double() / 255
    v = gain.model()(x.float()).detach().double()
    u = read(10, "instrument")[0, 1:129].double()
    # Warp casts to float32 for the simulation. Use a double-precision
    # version for the identity and hold the visible region away from occlusion.
    import inspect

    text = inspect.getsource(O.grid)
    assert text.count("step.float()") == 1
    env = dict(vars(O))
    exec(text.replace("step.float()", "step.double()"), env)
    with patch.object(O, "grid", env["grid"]):
        s, d = local(x, v, u, True)
        zeros = u.clone()
        zeros[:, :2] = 0
        turn, t = local(x, v, zeros, True)
        stats = dict(
            count=len(u),
            peak=float(s.abs().max()),
            error=float((s + d).abs().max().detach()),
            stationary=float(turn.abs().max()),
            stationary_depth=float(t.abs().max().detach()),
        )
    print(stats)
    assert stats["error"] < 1e-6 and stats["stationary"] < 1e-10
    (HOME / "derivative_identity.json").write_text(json.dumps(stats, indent=1) + "\n")


def collect(kind):
    filename = OUT / ("slope-" + kind + ".npz")
    if filename.is_file():
        return
    if kind == "cal":
        data = dict(np.load(link.FILE))
        trials = J.R.D.load_split(J.R.configuration())["train"][1024:1120]
        observations = ("measured",)
    else:
        trials = None
        data = dict(np.load(OUT / ("gain-" + kind + ".npz")))
        observations = ("clean", "measured")
    loaded = {}
    measurements = {k: [] for k in observations}
    for i in range(len(data["measured"])):
        if trials is not None:
            frames = J.R.D.episode_fields(trials[i])["observations"][..., :3]
            x = torch.cat([scale.local.retina(p) for p in frames.split(256)]).float() / 255
        else:
            a, b = data["index"][i]
            if int(a) not in loaded:
                loaded[int(a)] = read(int(a), "rgb")
            x = loaded[int(a)][int(b)].float() / 255
        with torch.no_grad():
            d = torch.cat([gain.model()(part) for part in x.split(192)])
        for k in observations:
            u = torch.from_numpy(data[k][i, 1:])
            trace = torch.cat(
                [local(x[t : t + 129], d[t : t + 129], u[t : t + 128]) for t in range(0, len(u), 128)]
            )
            assert torch.isfinite(trace).all()
            measurements[k].append(trace.numpy())
        if (i + 1) % 16 == 0:
            print(kind, i + 1, flush=True)
    with filename.with_suffix(".partial").open("wb") as f:
        np.savez_compressed(f, **{k: np.stack(t) for k, t in measurements.items()})
    filename.with_suffix(".partial").replace(filename)


def assess():
    import inspect

    data = dict(np.load(link.FILE))
    old = data["x"]
    data["x"] = np.load(OUT / "slope-cal.npz")["measured"]
    row = link.learn(data, 1)
    summary = dict(line=row, similarity=float(np.corrcoef(old.flatten(), data["x"].flatten())[0, 1]))
    print("train", summary)
    for k, tag in [("first", "pilotscaled"), ("other", "pilotcue72")]:
        raw = dict(np.load(OUT / ("gain-" + k + ".npz")))
        slopes = dict(np.load(OUT / ("slope-" + k + ".npz")))
        for key, y in slopes.items():
            raw["vision_" + key] = y[..., None]
        text = inspect.getsource(link.run)
        assert text.count('np.load(OUT / f"gain-{kind}.npz")') == 1
        env = dict(vars(link), snapshot=raw)
        exec(text.replace('np.load(OUT / f"gain-{kind}.npz")', "snapshot"), env)
        from contextlib import nullcontext

        with extra() if k == "other" else nullcontext():
            summary[k] = env["run"](k, tag, [row])
    (HOME / "slope.json").write_text(json.dumps(summary, indent=1, allow_nan=False, default=float) + "\n")


if __name__ == "__main__":
    torch.set_num_threads(1)
    if sys.argv[1] == "calc":
        check()
        for name in ("cal", "first", "other"):
            collect(name)
        assess()
    elif sys.argv[1] == "score":
        assess()
    else:
        check()
