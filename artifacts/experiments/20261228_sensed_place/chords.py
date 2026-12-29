"""The same view lesson also after composing a few movements. No new heads."""

import argparse
import time
import json

import torch
import torch.nn.functional as F

import data_view as D
from fit import dataset
import optics as O
from view_model import Local, error, smooth


def link_loss(images, depth, steps, check):
    # 0-1, 1-2, 2-3, 0-3. Fit the same inferred motion and range to different baselines.
    full = O.compose(O.compose(steps[:, 0], steps[:, 1]), steps[:, 2])
    moves = torch.cat([steps, full[:, None]], 1)
    transform = torch.cat([O.inverse(moves), moves], 1).flatten(0, 1)
    ix = [0, 1, 2, 0, 1, 2, 3, 3]
    view = images[:, ix].flatten(0, 1)
    d = depth[:, ix].flatten(0, 1)
    grid, z = O.grid(d, transform)
    ok = (z > 0.005) & (grid.abs() <= 1).all(-1)
    data = torch.cat([view, d[:, None]], 1) if check else view
    source = data.view(len(images), 2, 4, *data.shape[1:]).flip(1).flatten(0, 2)
    projected = F.grid_sample(source, grid, padding_mode="border", align_corners=True)
    loss = error(view, projected[:, :3], ok)
    if check:
        r = projected[:, 3]
        disagree = (z - r).abs() / (z + r).clamp(min=0.05)
        loss = loss + 0.3 * ((disagree * ok).sum((1, 2)) / ok.sum((1, 2)).clamp(min=1))
    cost = loss.mean() + 0.035 * smooth(images.flatten(0, 1), depth.flatten(0, 1))
    return cost


def train(mode, signal, seed=2401, steps=2400):
    torch.manual_seed(seed)
    name = f"{mode}_{signal}_{seed}_{steps}"
    path = D.OUT / (name + ".pt")
    if path.exists():
        raise RuntimeError("Fit already present")
    m = Local(mode)
    state = dataset(mode, "cpu")
    x = state["rgb"]
    gen = torch.Generator().manual_seed(seed * 1009 + 19)
    opt = torch.optim.AdamW(m.parameters(), lr=0.002, weight_decay=0.001)
    trace = []
    t0 = time.monotonic()
    for idx in range(1, steps + 1):
        a = torch.randint(len(x), (24, 1), generator=gen)
        t = torch.randint(x.shape[1] - 3, (24, 1), generator=gen) + torch.arange(4)[None]
        frames = x[a, t].float() / 255
        act = state["command"][a, t[:, :3]].flatten(0, 1) if "command" in state else None
        obs = state["instrument"][a, t[:, 1:]].flatten(0, 1) if "instrument" in state else None
        opt.zero_grad(set_to_none=True)
        d = m.distance(frames.flatten(0, 1)).view(24, 4, 27, 27)
        u = m.pair(frames[:, :3].flatten(0, 1), frames[:, 1:].flatten(0, 1), act, obs).reshape(24, 3, 3)
        cost = link_loss(frames, d, u, signal == "range")
        cost.backward()
        norm = torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0, error_if_nonfinite=True)
        opt.param_groups[0]["lr"] = 0.002 * min(1.0, (idx + 32) / 100.0, 0.2 + 2 * (1.0 - idx / steps))
        opt.step()
        if idx <= 2 or idx % 200 == 0 or idx == steps:
            r = [idx, time.monotonic() - t0, cost.item(), norm.item(), d.detach().mean().item()]
            print(name, *[round(a, 4) for a in r], flush=True)
            trace.append(r)
    meta = dict(
        args=dict(mode=mode, signal=signal, seed=seed, n=steps),
        streams=list(state),
        history=trace,
        count=sum(p.numel() for p in m.parameters()),
        elapsed=time.monotonic() - t0,
    )
    torch.save(dict(meta=meta, state=m.state_dict()), path.with_suffix(".partial"))
    path.with_suffix(".partial").replace(path)
    (D.HOME / f"{name}.json").write_text(json.dumps(meta, indent=1, allow_nan=False) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["action", "both", "video", "instrument", "noisy"])
    p.add_argument("signal", choices=["photo", "range"])
    p.add_argument("--seed", default=2401, type=int)
    train(**vars(p.parse_args()))
