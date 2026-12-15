"""Larger 15-step panel chosen by length and identity only."""

import sys
import json
import torch
from importlib import import_module
import numpy as np
from . import dream
from .lib import OUT, D, T, old, dump, BASE


def plan():
    skip = {r["ep"] for r in json.load(open(OUT / "roots.json"))["roots"]}
    skip.update(
        r["ep"]
        for r in json.load(open(OUT.parents[1] / "20261212_shared_dream_motion/run/screen_roots.json"))
    )
    for spec in json.load(open(old.ORIG / "panels.json"))["panels"].values():
        skip.update(r["key"] for r in spec["items"])
    rng = np.random.default_rng(155521)
    bank = [ep for ep in D.load_split(T.load_cfg())["dev"] if ep.T >= 110 and ep.key not in skip]
    selected = [bank[j] for j in rng.choice(len(bank), 192, False)]
    rows = [dict(key=ep.key, offset=int(rng.integers(ep.T + 2 - 111))) for ep in selected]
    dump(OUT / "extra_games.json", rows)
    print(len(bank), len(rows))


cell = import_module(BASE + "20261214_shared_motion_variable.cell_probe")


class Check:
    """Oracle arms are never fed back. Only the previous sensory input changes."""

    def __init__(self, w, c, warm, left):
        self.left = left
        with T.autocast(w.device, w.cfg):
            self.obs = tuple(x.float() for x in w.m.perception.periphery(c["frames"][:, warm - 1 : -1]))

    def __call__(self, w, st, a, h, true, put):
        marker = old.seedof("extra", self.left, 0, h, "motion")
        u = torch.rand(
            len(a),
            device="cuda",
            dtype=torch.float64,
            generator=torch.Generator(device="cuda").manual_seed(marker),
        )
        real = tuple(p[:, h] for p in self.obs)
        saved = {}
        cell.intervene(saved, w, "sub", st, real, a[:, 0], u, true[:, 0])
        for name, values in saved.items():
            put(name, values[0])


if __name__ == "__main__":
    if sys.argv[1] == "plan":
        plan()
    else:
        dream.run(int(sys.argv[1]), Check)
