"""Import the unchanged normalized location reference from its source revision."""

import sys
from pathlib import Path
from contextlib import contextmanager
from unittest.mock import patch
import torch
import numpy as np
import walk3

HOME = Path(__file__).resolve().parent
D = HOME.parent / "20261228_sensed_place"
sys.path.insert(0, str(D))
from combined import C, records, load_model  # noqa: E402


@contextmanager
def choice(mode):
    import contextlib

    with contextlib.ExitStack() as stack:
        if mode in ("fast", "score"):
            import evidence_kernel

            stack.enter_context(patch.object(C.Where, "ask", evidence_kernel.ask))
            # This is already an analytic backward with internal recomputation.
            stack.enter_context(patch.object(C, "checkpoint", lambda f, *ar, **kw: f(*ar)))
        if mode in ("fast", "path"):
            stack.enter_context(patch.object(C.Where, "follow", walk3.follow))
        yield


@torch.no_grad()
def fixture(device, size=8, lines=2048, rays=12, at=634, t=64):
    net, eye, spread = load_model()
    data = records()
    for k in ("pose", "solid", "coarse", "stats", "rel"):
        data[k] = data[k][torch.arange(size) * 23 // max(1, size - 1)]
    m, s = spread
    data["look"] = (
        torch.stack([eye(q, z.float()).half() for q, z in zip(data["coarse"], data["stats"])]) - m.half()
    ) / s.half()
    data = {k: data[k].to(device) for k in ("look", "solid", "rel", "pose")}
    seq = data["pose"]
    torch.manual_seed(53632)
    step = C.steps(seq).float()
    sim = step + torch.randn_like(step) * 0.02
    run = C.Lives(data, torch.arange(size, device=device), seq, sim, at=at)
    run.path[:, at, :2] += 0.16
    run.P = run.P * 120
    dice = torch.Generator(device=device).manual_seed(67)
    inputs = run.stretch(net, lines, rays, t, None, True, dice)
    return net.to(device), inputs


def calc(net, x):
    return net(
        x["x0"],
        x["P0"],
        x["u"],
        (x["rel"], net.code(x["look"]), x["on"]),
        (x["m"], net.code(x["mlook"]), x["a"], x["ok"], x["bulk"]),
    )[0]


def timed(f, n=5):
    for _ in range(2):
        f()
    events = [torch.cuda.Event(enable_timing=True) for _ in range(n + 1)]
    events[0].record()
    for i in range(n):
        f()
        events[i + 1].record()
    torch.cuda.synchronize()
    times = [a.elapsed_time(b) for a, b in zip(events, events[1:])]
    return dict(ms=times, median=float(np.median(times)), peak=torch.cuda.max_memory_allocated() / 2**30)


def stats(v):
    return dict(mean=float(v.mean()), maximum=float(v.max()))


@torch.no_grad()
def probe(net, x):
    # No change to the motion or to the past of this walk. Change all
    # visual evidence at the middle moment only.
    j = x["u"].shape[1] // 2
    original = calc(net, x)[-1]
    new = {k: v.clone() for k, v in x.items()}
    for k in ("on", "rel", "look"):
        new[k][:, j] = x[k].roll(1, 0)[:, j]
    altered = calc(net, new)[-1]
    got = {}
    for label, a, b in zip(["post", "cov", "prior", "prior_cov", "gain"], original, altered):
        d = (a - b).abs()
        same = d[:, j].flatten(1).norm(dim=-1) / a[:, j].flatten(1).norm(dim=-1).clamp(min=1.0e-7)
        got[label] = dict(
            earlier=d[:, :j].max().item(),
            current=stats(d[:, j]),
            relative=stats(same),
            later=d[:, j + 1 :].max().item(),
        )
    return got
