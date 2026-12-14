"""Temper the independently fitted visual likelihood on unused TRAIN episodes."""

import json
import sys

import numpy as np
import torch

from saccade import data as D
from saccade import model as M
from saccade import train as T

from .common import ORIG, OUT
from .motion import get_head
from .visual_likelihood import dataset


def main(w, seed):
    torch.set_num_threads(2)
    path = OUT / f"calibrated_{w}_{seed}.pt"
    cfg = T.load_cfg()
    m = M.M0(cfg).eval()
    m.load_state_dict(
        torch.load(ORIG / f"train_{w}_{seed}_96_16/world.pt", mmap=True, map_location="cpu", weights_only=True)
    )
    head = get_head()
    head.load_state_dict(torch.load(OUT / f"prior_{w}_{seed}.pt", map_location="cpu", weights_only=True))
    r = torch.load(OUT / f"likelihood_{w}_{seed}.pt", map_location="cpu", weights_only=True)
    split = D.load_split(cfg)
    base = np.random.default_rng(490817)
    fit = base.choice(len(split["train"]), 160, replace=False)
    dev = [split["dev"][j] for j in base.choice(len(split["dev"]), 48, replace=False)]
    excluded = set(fit.tolist())
    rng = np.random.default_rng(31481)
    ids = rng.choice([i for i in range(len(split["train"])) if i not in excluded], 48, replace=False)

    def get(eps):
        x, p, y = dataset(m.perception, head, m.denoiser, eps, rng)
        return r["strength"] * p - (x * r["precision"]).sum(-1), y, p

    z, y, _ = get([split["train"][i] for i in ids])
    temps = np.geomspace(1, 128, 129)
    nll = lambda v, t: torch.nn.functional.cross_entropy(v, t).item()
    temp = float(temps[np.argmin([nll(z / t, y) for t in temps])])
    q, dy, pr = get(dev)
    torch.save({k: v / temp for k, v in r.items()}, path)
    report = dict(
        train_validation=len(y),
        test=len(dy),
        temperature=temp,
        test_nll=nll(q / temp, dy),
        uncalibrated_nll=nll(q, dy),
        motor_only_nll=nll(pr, dy),
        accuracy=(q.argmax(1) == dy).float().mean().item(),
    )
    path.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    print(w, seed, report, flush=True)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
