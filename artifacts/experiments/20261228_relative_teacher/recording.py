"""Quantify movement error in the 512 recorded training trajectories. Reporting only."""

import json
import numpy as np
import torch
import sensors as T
from sensors import R, ROOT
import optics as O
from grade import ci
from data_view import SPLIT


def run():
    split = R.D.load_split(R.configuration())
    eps = split["train"][:512]
    names = {(e.shard, e.slot) for e in eps}
    earlier = {(shard, slot) for shard in SPLIT["fit"] for slot in range(24)}
    dev = {(e.shard, e.slot) for e in split["dev"]}
    assert len(names) == 512 and len(earlier) == 96 and not dev.intersection(names | earlier)
    assert all(T.SRC(ep)["split"] == "train" for ep in eps)
    answer = dict(
        episodes=len(names), pretraining=len(earlier), overlap=len(names & earlier), heldout=len(dev)
    )
    raw = torch.stack([T.SRC(ep)["geometry"][:, -3:] for ep in eps])
    gt = O.integrate(raw.double())
    for kind in T.KINDS:
        u = torch.stack([T.measured(ep, kind) for ep in eps])
        assert not torch.equal(raw, u)
        x = O.integrate(u.double())
        row = answer[kind] = {}
        for lag in (1, 50, 64, 256, 1000):

            def relative(y):
                d = y[:, lag:] - y[:, :-lag]
                return O.rot(d[..., :2], -y[:, :-lag, 2]), d[..., 2]

            a, b = relative(gt)
            c, d = relative(x)
            delta = d - b
            angle = torch.atan2(delta.sin(), delta.cos()).abs().rad2deg()
            row[lag] = dict(
                raw_distance=ci((a - c).norm(dim=-1).mean(1).numpy()), heading=ci(angle.mean(1).numpy())
            )
        print(kind, row[50], row[1000])
    print("overlap", answer["overlap"])
    (ROOT / "recording.json").write_text(json.dumps(answer, default=float, allow_nan=False, indent=1) + "\n")


if __name__ == "__main__":
    run()
