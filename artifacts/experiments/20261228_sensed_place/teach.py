"""Motion teaches alignment on three sources of geometry, with the same appearance codes.
For the command condition the only files contain RGB and the executed command.
"""

import sys
import time
import math
import json
import hashlib
from pathlib import Path

import torch
import torch.nn.functional as F
import numpy as np

import optics as O
import data_view as D
from grade import read, fetch
from view_model import command_order, noisy_instrument

sys.path.insert(0, str(D.OUT))
import study_math as T

T.ROOT = D.ROOT
T.DEV = "cpu"
T.STEPS = 16


@torch.no_grad()
def image_code(x, eye):
    b, t = x.shape[:2]
    z = x.reshape(b, t, 3, 9, 3, 9, 3).permute(0, 1, 3, 5, 2, 4, 6).reshape(-1, 81, 27)
    raw = x.float() / 255
    stats = torch.cat([raw.mean((-2, -1)), raw.std((-2, -1))], -1).flatten(0, 1)
    return torch.cat(
        [eye(F.pad(z[a : a + 256], (0, 9)), stats[a : a + 256]) for a in range(0, len(z), 256)]
    ).view(b, t, 81, 16)


def measured_range(s):
    path = D.ROOT / f"artifacts/maze_v2/shard-{s:06d}.pt"
    batch = torch.load(path, map_location="cpu", weights_only=False, mmap=True)["episodes"]
    return torch.stack([e["geometry"][:, 15:336:4] for e in batch]).float()


@torch.no_grad()
def make(shard):
    x = read(shard, "rgb")
    eye = T.Eye("blank").eval()
    stored = D.OUT / f"codes{shard}.pt"
    if not stored.exists():
        q = image_code(x, eye)
        torch.save(q.half(), stored.with_suffix(".partial"))
        stored.with_suffix(".partial").replace(stored)
    for tag in ["residual", "noisy"]:
        label = f"{tag}_2401_2400"
        name = D.OUT / f"pred-{label}-{shard}.npz"
        if not name.exists():
            m = fetch(label)
            out = []
            v = (
                command_order(read(shard, "command"))
                if tag == "residual"
                else noisy_instrument(read(shard, "instrument"), 442 + shard)
            )
            for j, episode in enumerate(x):
                frames = episode.float() / 255
                u = m.pair(frames[:-1], frames[1:], v[j]) if tag == "residual" else v[j, 1:]
                rng = torch.cat([m.distance(z) for z in frames.split(256)])[:, 1::3, 1::3].flatten(1)
                out.append((u, rng))
            u, z = zip(*out)
            with name.with_suffix(".partial").open("wb") as fp:
                np.savez_compressed(
                    fp, step=F.pad(torch.stack(u), (0, 0, 1, 0)).numpy(), distance=torch.stack(z).numpy()
                )
            name.with_suffix(".partial").replace(name)
        if tag == "residual":
            m = fetch(label)
            a = command_order(read(shard, "command"))
            cmd = m.prior(a.flatten(0, 1)).view(len(a), 1000, 3)
            torch.save(F.pad(cmd, (0, 0, 1, 0)), D.OUT / f"walkprior{shard}.pt")
    print("ready", shard, flush=True)


def getrows(shards, name):
    return torch.cat(
        [torch.load(D.OUT / f"{name}{sh}.pt", weights_only=True, map_location="cpu") for sh in shards]
    )


def load(shards, condition, spread=None):
    x = getrows(shards, "codes").float()
    if spread is None:
        raw = x[:, ::20].flatten(0, 2)
        spread = (raw.mean(0), raw.std(0) + 0.01)
    command = condition == "command"
    if command:
        u = getrows(shards, "walkprior")
    else:
        u = torch.cat([noisy_instrument(read(i, "instrument"), 442 + i) for i in shards])
    if condition == "range":
        d = torch.cat([measured_range(i) for i in shards])
    else:
        name = "residual" if command else "noisy"
        d = torch.from_numpy(
            np.concatenate([np.load(D.OUT / f"pred-{name}_2401_2400-{i}.npz")["distance"] for i in shards])
        )
    z = O.integrate(u.double())
    data = dict(
        pose=z,
        rel=O.rays(9, "cpu").flatten(1).T * d[..., None],
        solid=d < 25,
        look=((x - spread[0]) / spread[1]).half(),
    )
    return data, spread


def train(tag, n=1600, batch=4, rows=512, cells=12):
    name = f"cue-{tag}"
    dst = D.OUT / (name + ".pt")
    if dst.exists():
        raise ValueError("already exists")
    assert tag in ("range", "inferred", "command")
    data, spread = load(list(D.SPLIT["fit"]), tag)
    torch.manual_seed(713)
    net = T.Where()
    opt = torch.optim.AdamW(net.parameters(), 0.003, weight_decay=0.001)
    result = {
        "camera": tag,
        "batch": batch,
        "rows": rows,
        "cells": cells,
        "steps": T.STEPS,
        "n": n,
        "source": hashlib.sha256(Path(T.__file__).read_bytes()).hexdigest(),
        "history": [],
    }
    tic = time.monotonic()
    snaps = {}
    for j in range(n):
        for group in opt.param_groups:
            group["lr"] = (
                0.003 * min(1.0, (j + 1) / 100) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * j / n)))
            )
        # "exact" here means do not introduce any *additional* corruption of
        # the teacher path, which is already a reconstruction of the local data.
        z = T.practise(data, net, batch, rows, cells, "exact")
        outs, _ = net(
            z["x0"],
            z["P0"],
            z["u"],
            (z["rel"], net.code(z["look"]), z["on"]),
            (z["m"], net.code(z["mlook"]), z["a"], z["ok"], z["bulk"]),
        )
        loss = sum(
            (T.miss(x, p, z["true"]) + T.miss(b, f, z["true"])).mean() for x, p, b, f, g in outs
        ) / len(outs)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        if j in (0, 9) or (j + 1) % 100 == 0 or j + 1 == n:
            row = [j + 1, time.monotonic() - tic, loss.item(), norm.item(), outs[-1][-1].mean().item()]
            print(name, *[round(a, 4) for a in row], flush=True)
            result["history"].append(row)
        if j + 1 in (400, n):
            snaps[j + 1] = {k: v.detach().clone() for k, v in net.state_dict().items()}
            torch.save(dict(nets=snaps, spread=spread), dst.with_suffix(".partial"))
            dst.with_suffix(".partial").replace(dst)
    (D.HOME / (name + ".json")).write_text(json.dumps(result, allow_nan=False, indent=1) + "\n")


if __name__ == "__main__":
    if sys.argv[1] == "prep":
        for i in [*D.SPLIT["fit"], *D.SPLIT["dev"]]:
            make(i)
    else:
        train(sys.argv[1], *map(int, sys.argv[2:]))
