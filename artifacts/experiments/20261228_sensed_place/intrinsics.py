"""Can a coarse video reveal its fixed camera parameters?
TRAIN opens only cached RGB. The reference instrument is used after fitting.
"""

import sys
import json
import numpy as np
import torch
from torch.nn import functional as F
from pathlib import Path
from grade import read
from optics import pixels, pixel_location
import math

HERE = Path(__file__).resolve().parent
# Pixel centers belong to the known 27x27 retina sampler before warping.
AXIS = pixels(27, "cpu") - 32.0
GET = HERE / "run" / "lens_solutions.json"


def optics(f, p, yaw):
    x = torch.cos(p) - torch.sin(p) * (AXIS[:, None] / f)
    y = -AXIS[None, :] / f
    h = -torch.sin(p) - torch.cos(p) * (AXIS[:, None] / f)
    ca, sa = torch.cos(yaw[:, None, None]), torch.sin(yaw[:, None, None])
    forward = ca * x - sa * y
    left = sa * x + ca * y
    z = forward * torch.cos(p) - h * torch.sin(p)
    a = f / z.clamp_min(0.01)
    xx = pixel_location(32.0 - a * left, 27)
    yy = pixel_location(32.0 - a * (torch.sin(p) * forward + torch.cos(p) * h), 27)
    return torch.stack([xx, yy], -1) / 13.0 - 1.0


def projection(x, y, f, p, offset):
    grid = optics(f, p, torch.atan(-offset / f))
    gx = F.grid_sample(x, grid, align_corners=True, padding_mode="border")
    mismatch = ((gx - y).square() + 0.002**2).sqrt().mean(1)
    valid = grid.abs().amax(-1) <= 1.0
    return (valid * mismatch).mean((1, 2)) / valid.float().mean((1, 2)).clamp(min=0.5)


def proposal(before, after):
    # Coarse registration by horizontal correlation, scored against copying.
    a, b = before.mean(1), after.mean(1)
    rows = []
    for k in range(-8, 9):
        left, right = max(0, -k), min(27, 27 - k)
        rows.append((a[:, :, left + k : right + k] - b[:, :, left:right]).abs().mean((1, 2)))
    m = torch.stack(rows, -1)
    cost, at = m.min(-1)
    jump = at - 8
    ratio = cost / (m[:, 8] + 0.001)
    good = (m[:, 8] > 0.025) & (jump.abs() >= 2) & (jump.abs() <= 7)
    return jump.float() * 7 / 3, ratio, good


def pick(groups):
    # Keep data unsupervised and in CPU memory. Feed individual walks to the selector.
    pairs = []
    hints = []
    quality = []
    n = 0
    for g in groups:
        x = read(g, "rgb")
        for i in range(len(x)):
            tape = x[i].float() / 255.0
            q, r, ok = proposal(tape[:-1], tape[1:])
            pairs.append(torch.stack([tape[:-1][ok], tape[1:][ok]], 1))
            hints.append(q[ok])
            quality.append(r[ok])
            n += len(ok)
    candidates = torch.cat(pairs)
    quality = torch.cat(quality)
    off = torch.cat(hints)
    return candidates, off, quality, n


def solve(z, start, lens, count, rounds=190):
    # Optimize projected shift as nuisance variable to reduce focal/rotation covariance.
    x, y = z.unbind(1)
    offset = start.clone().requires_grad_()
    distance = torch.tensor(float(lens)).log().requires_grad_(True)
    tilt = torch.tensor(0.0).requires_grad_(True)
    opt = torch.optim.Adam(
        [dict(params=[offset], lr=0.17), dict(params=[distance], lr=0.01), dict(params=[tilt], lr=0.006)]
    )
    record = []
    for i in range(rounds):
        for param, base in zip(opt.param_groups, (0.17, 0.01, 0.006)):
            param["lr"] = base * (0.03 + 0.97 * (1 + math.cos(math.pi * i / rounds)) / 2)
        subset = slice(None) if count <= 400 else torch.randperm(count)[:352]
        opt.zero_grad(set_to_none=True)
        v = projection(x[subset], y[subset], distance.exp(), tilt, offset[subset])
        loss = torch.log(v + 0.01).mean()
        loss.backward()
        opt.step()
        if i in (0, 24, 49, 99, rounds - 1):
            record.append([i + 1, distance.exp().item(), math.degrees(tilt.item()), float(v.detach().mean())])
    return record


def train():
    x, sh, err, n = pick(range(10, 14))
    count = min(1024, len(x))
    print("visually eligible", len(x), "/", n, flush=True)
    assert count >= 256
    take = err.argsort(stable=True)
    results = dict(total=n, eligible=len(x), selected=count, fit=[])
    for key, selection in [
        ("closer", take[:count]),
        ("mixed", torch.randperm(len(x), generator=torch.Generator().manual_seed(543))[:count]),
    ]:
        for initial in [25.0, 32.0, 50.0]:
            torch.manual_seed(541)
            best = solve(x[selection], sh[selection], initial, count)
            print(key, initial, best[-1], flush=True)
            results["fit"].append(dict(key=key, initial=initial, record=best))
    GET.write_text(json.dumps(results) + "\n")


def solve_angles(x, y, start, f, p):
    value = start.clone().requires_grad_()
    opt = torch.optim.Adam([value], lr=0.15)
    d = torch.tensor(f, dtype=torch.float)
    t = torch.tensor(math.radians(p), dtype=torch.float)
    for step in range(48):
        opt.param_groups[0]["lr"] = 0.15 * (1 - step / 48)
        opt.zero_grad(set_to_none=True)
        projection(x, y, d, t, value).sum().backward()
        opt.step()
    return torch.atan(-value.detach() / f)


def test():
    out = json.loads(GET.read_text())
    # Only here are physical calibration and motion loaded.
    from optics import FOCAL, PITCH

    selected = []
    quality = []
    start = []
    truth = []
    turn = []
    n = 0
    for g in range(2, 6):
        x, u = read(g, "rgb"), read(g, "instrument")
        for i in range(len(x)):
            z = x[i].float() / 255.0
            move = u[i, 1:].float()
            q, r, ok = proposal(z[:-1], z[1:])
            real = (move[:, :2].norm(dim=-1) < 0.01) & (move[:, 2].abs() > 0.05)
            selected.append(torch.stack([z[:-1][real], z[1:][real]], 1))
            quality.append(r[real])
            start.append(q[real])
            truth.append(move[:, 2][real])
            turn.append((int(real.sum()), int((real & ok).sum()), int(ok.sum())))
            n += len(real)
    turns = torch.cat(selected)
    refs = torch.cat(truth)
    guess = torch.cat(start)
    use = torch.randperm(len(turns), generator=torch.Generator().manual_seed(142))[:2048]
    out["dev"] = dict(
        total=n,
        rotations=int(len(turns)),
        used=int(len(use)),
        count=np.sum(turn, 0).tolist(),
        focal=FOCAL,
        tilt=math.degrees(PITCH),
    )
    print(out["dev"])
    assert len(use) > 50
    for trial in (
        out["fit"]
        + [dict(key="guess", initial=i, record=[[0, i, 0.0]]) for i in [25.0, 32.0, 50.0]]
        + [dict(key="correct", initial=FOCAL, record=[[0, FOCAL, math.degrees(PITCH)]])]
    ):
        _, f, p, *_ = trial["record"][-1]
        theta = torch.cat([solve_angles(*turns[idx].unbind(1), guess[idx], f, p) for idx in use.split(256)])
        e = (theta - refs[use]).rad2deg().abs()
        metrics = dict(
            mean=e.mean().item(),
            median=e.median().item(),
            p90=e.quantile(0.9).item(),
            f_error=f / FOCAL - 1,
            p_error=p - math.degrees(PITCH),
        )
        out.setdefault("scores", []).append(
            dict(name=trial["key"], initial=trial["initial"], f=f, p=p, metrics=metrics)
        )
        print(trial["key"], trial["initial"], metrics, flush=True)
    (HERE / "lens.json").write_text(json.dumps(out, indent=1, allow_nan=False) + "\n")


if __name__ == "__main__":
    torch.set_num_threads(1)
    if sys.argv[1] == "train":
        train()
    elif sys.argv[1] == "test":
        test()
    else:
        raise ValueError()
