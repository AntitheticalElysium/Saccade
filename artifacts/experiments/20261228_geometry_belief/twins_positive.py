"""A positive control using the old sensory key and the same relative motion.
Checks the color exchange has the indicated physical effect, independently of recurrent readouts.
"""

from pathlib import Path
import json, time, sys
import torch
import numpy as np
import stored
from native import network, OUT, ROOT
import paired_state as X
from unittest.mock import patch
import decode as P
from collections import defaultdict


@torch.no_grad()
def prepare(net, g):
    code, light, y = stored.cells(g)
    q = torch.load(
        ROOT / f"artifacts/maze_v2/shard-{g:06}.pt", map_location="cpu", weights_only=False, mmap=True
    )["episodes"]
    for j in range(24):
        filename = X.V.SRC / f"{g}-{j}.npz"
        if not filename.exists():
            continue
        a = np.load(filename)
        frames = q[j]["observations"][a["time"]].clone()
        frames[..., :3] = torch.from_numpy(a["image"])
        p, l = zip(*[net.perception.periphery(x) for x in frames.split(96)])
        code[j, a["time"]] = torch.cat(p).half().float()
        light[j, a["time"]] = torch.cat(l).half().float()
    return code, light, y


def run():
    tic = time.monotonic()
    torch.set_num_threads(1)
    X.DIR.mkdir(exist_ok=True)
    models = {}
    train, stop = stored.examples(P.GROUPS[:10]), stored.examples([20])
    for seed in P.SEEDS:
        path = OUT / f"object-reader-{seed}.pt"
        if path.exists():
            from torch import nn

            m = nn.Sequential(
                nn.Linear(train[0].size(-1), 64),
                nn.LayerNorm(64),
                nn.GELU(),
                nn.Linear(64, 64),
                nn.GELU(),
                nn.Linear(64, 7),
            )
            m.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
        else:
            m, _ = stored.fit(seed, train, stop)
            torch.save(m.state_dict(), path)
        models[seed] = m.eval()
    del train, stop
    net, _, _ = network(2)
    memo = defaultdict(list)
    original = X.base("stored")
    errors = []
    for i, g in enumerate((2, 3, 4, 5)):
        for z, model in enumerate(models.values()):
            native = stored.locate(g, model)[0]
            gap = float(abs(native - original[z, i * 24 : (i + 1) * 24]).max())
            errors.append(gap)
            assert gap < 0.0001, gap
        codes = prepare(net, g)
        with patch.object(stored, "cells", lambda _: codes):
            for seed, m in models.items():
                memo[seed].append(stored.locate(g, m)[0])
        print(g, round(time.monotonic() - tic, 1), flush=True)
    pred = np.stack([np.concatenate(memo[seed]) for seed in P.SEEDS])
    np.savez(X.DIR / "stored.npz", pred=pred, errors=np.array(errors))
    print(X.evaluate("stored")["never_requested"], flush=True)


if __name__ == "__main__":
    run()
