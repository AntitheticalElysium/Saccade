"""Local held-out reader for the same optical latents the frozen route sees."""
import argparse
import importlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

ARGS = sys.argv[1:]
sys.argv = sys.argv[:1]
Q = importlib.import_module("artifacts.experiments.20261203_past_glimpse_review.coarse")
R = importlib.import_module("artifacts.experiments.20261203_past_glimpse_route.route")
M, E, C, D = R.M, R.E, R.C, R.D
OUT = Path(__file__).resolve().parent / "run"
DEVICE = torch.device("cpu")
PATH = R.OUT / "route/chooser/model_3000.pt"


def amp():
    return torch.autocast("cpu", dtype=torch.bfloat16)


@torch.no_grad()
def load_inputs(model, cfg, split, smoke):
    tape = torch.load(Q.C.OUT / f"{split}.pt", mmap=True, weights_only=True)
    eps, _, _, _, length = Q.C.open_panel(cfg, split, 96 if split == "train" else 48)
    assert [(e.shard, e.slot) for e in eps] == tape["source"]
    ids = torch.nonzero(tape["ep"] < (4 if smoke else len(eps))).flatten()
    d = {k: tape[k][ids] for k in ("belief", "cells", "ep", "kind", "ts", "win")}
    d["history"] = torch.empty((len(ids), 8, 81, 16), dtype=torch.float16)
    d["p"] = torch.empty((len(ids), 81, 16), dtype=torch.float16)
    d["glimpses"] = torch.empty((len(ids), 2, 9, 64), dtype=torch.float16)
    d["light_at_source"] = torch.empty((len(ids), 8))
    d["action"] = torch.empty(len(ids), dtype=torch.long)
    for e in d["ep"].unique().tolist():
        idx = torch.nonzero(d["ep"] == e).flatten()
        ep = eps[e]
        data = D.RP.episode_fields(ep.shard, ep.slot)
        frames = data["observations"][:length]
        ts = d["ts"][idx]
        fix = C.CENTRES[d["win"][idx]]
        pixels = M.crop(frames[ts], fix)
        with amp():
            pp = [C.coarse(model.perception, x) for x in frames.split(64)]
            p, v = (torch.cat(items) for items in zip(*pp))
            fine = E.fovea(model.perception, pixels)
            blur = E.fovea(model.perception, E.blurred_crop(pixels, model.perception.acuity))
        d["history"][idx] = p[ts[:, None] + torch.arange(-7, 1)].half()
        d["p"][idx] = p[ts + 1].half()
        d["light_at_source"][idx] = v[ts].float()
        d["glimpses"][idx] = torch.stack((fine, blur), 1).half()
        d["action"][idx] = data["actions_taken"][ts].long()
    if split == "dev":
        d.update({k: tape[k][ids] for k in ("night", "occupied")})
    return d


def choose(dev, scores):
    coarse, a, b = scores
    target = np.maximum((a[:, 1] + b[:, 1]) / 2, 1e-6)
    gain = np.minimum(a[:, 1] - a[:, 0], b[:, 1] - b[:, 0])
    strength = np.minimum(gain, coarse[:, 0] - np.maximum(a[:, 0], b[:, 0]))
    valid = (dev["kind"].numpy() == 0)
    candidates = np.asarray(dev["cells"]) < 63
    scale = np.sqrt(np.maximum(target, .01))
    rng = np.random.default_rng(120436)
    rows = []
    for ep in dev["ep"].unique().tolist():
        keep = valid & (dev["ep"].numpy() == ep)
        i, j = np.nonzero(keep[:, None] & candidates & (strength > 0))
        order = np.argsort(-(strength / scale)[i, j])
        used = set()
        for pos in order:
            n, c = int(i[pos]), int(j[pos])
            if n in used:
                continue
            rows.append((n, c, 1))
            used.add(n)
            if len(used) == 2:
                break
        i, j = np.nonzero(keep[:, None] & candidates & (gain <= 0))
        if len(i):
            pos = int(rng.integers(len(i)))
            rows.append((int(i[pos]), int(j[pos]), 0))
    return np.array(rows)


def run(smoke):
    torch.set_num_threads(2)
    Q.DEV = DEVICE
    model, cfg = R.load(PATH, True)
    data = []
    for split in ("train", "val", "dev"):
        data.append(load_inputs(model, cfg, split, smoke))
        print("captured", split, len(data[-1]["ep"]), flush=True)
    del model
    dev = data[-1]
    if smoke:
        return
    scores, curves = [], []
    for direct, seed in ((False, 120413), (True, 120413), (True, 120414)):
        s, curve = Q.train(*data, direct, seed)
        scores.append(s)
        curves.append(curve)
    scores = np.stack(scores)
    rows = choose(dev, scores)
    OUT.mkdir(exist_ok=True)
    z = {k: dev[k].numpy() for k in ("ep", "ts", "win", "cells", "kind", "night", "occupied")}
    np.savez(OUT / "witness.npz", **z, scores=scores, chosen=rows)
    (OUT / "witness_curves.json").write_text(json.dumps(curves, indent=2) + "\n")
    print("selected", len(rows), "positive", int(rows[:, 2].sum()), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    run(parser.parse_args(ARGS).smoke)
