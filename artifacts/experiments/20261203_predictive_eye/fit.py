"""Teach Saccade's TSP readout and compare a diagnostic direct-fine read."""
import argparse
from copy import deepcopy
import importlib
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn

E = importlib.import_module("artifacts.experiments.20261202_eye_finetune.eye")
A = importlib.import_module("artifacts.experiments.20261203_eye_evidence_cpu.analyse")
M = E.M
HERE = Path(__file__).resolve().parent
OUT = HERE / "run"


class Predictor(nn.Module):
    """Full native TSP branch, with an optional same-screen direct input for diagnosis."""
    def __init__(self, model, direct=False):
        super().__init__()
        tsp = model.tsp
        self.tsp = deepcopy(tsp).requires_grad_(False)
        self.tsp.belief.requires_grad_(True)
        self.tsp.tsp.requires_grad_(True)
        self.pixels = deepcopy(model.pixels).requires_grad_(False)
        self.direct = None
        if direct:
            self.direct = nn.Linear(model.perception.fovea[-1].out_channels, self.pixels.mean[0].in_features, bias=False)
            nn.init.zeros_(self.direct.weight)

    def forward(self, book, ids):
        p, v, belief, pixels, selected = (book[k][ids] for k in ("p", "v", "belief", "pix", "cells"))
        n = len(ids)
        pv, vv, yy = tuple(x.repeat_interleave(2, 0) for x in (p.float(), v.float(), pixels))
        cells = torch.arange(81).expand(2*n, -1)
        if self.direct is not None:
            # Hold the carried representation to the same blurred branch. Any paired
            # advantage must come from the directly supplied earlier observation.
            belief = belief[:, 1:2].expand(-1, 2, -1)
        h = self.tsp.predict(belief.flatten(0, 1), pv, vv, cells)
        if self.direct is not None:
            g = book["glimpses"][ids].flatten(0, 1).float()
            loc = selected.repeat_interleave(2, 0)[..., None].expand(-1, -1, h.shape[-1])
            h = h + torch.zeros_like(h).scatter(1, loc, self.direct(g))
        mu, log_scale = self.pixels(h, vv, cells)
        nll = M.pixel_nll(mu, log_scale, yy).mean(-1)
        return nll.reshape(n, 2, 81)


@torch.no_grad()
def errors(model, data):
    model.eval()
    return torch.cat([model(data, ids) for ids in torch.arange(len(data["ep"])).split(32)]).numpy()


def report(data, loss):
    ep = data["ep"].numpy()
    panel = A.Panel(ep)
    anchor = data["kind"].numpy()
    chosen = np.zeros((len(ep), 81), bool)
    np.put_along_axis(chosen, data["cells"].numpy(), True, axis=1)
    occupied = data["occupied"].numpy() & chosen
    n_occ = occupied.sum(1)
    valid = n_occ > 0
    mask = (anchor == 2) & data["night"].numpy() & valid
    crop = np.take_along_axis(loss, data["cells"].numpy()[:, None], axis=2)
    err_occ = (loss * occupied[:, None]).sum(-1) / np.maximum(1, n_occ[:, None])
    return dict(
        uniform=panel.paired(*loss.mean(2).T, anchor == 0),
        hud_same=panel.paired(*loss[:, :, 63:66].mean(2).T, (anchor == 1) & data["hud_same"].numpy()),
        night_creatures=panel.paired(*err_occ.T, mask),
        creature_crop=panel.paired(*crop.mean(2).T, mask),
        night_creature_cells=int(n_occ[mask].sum()),
        night_creature_episodes=len(np.unique(ep[mask])),
        score_full_nats=float(loss.mean()),
    )


def fit(model, name, train, val, updates, checks):
    trainable = [p for p in model.parameters() if p.requires_grad]
    rng = torch.Generator().manual_seed(120324)
    opt = torch.optim.AdamW(trainable, lr=3e-4, weight_decay=.01)
    intervals = set(checks) | {updates}
    curve = {}
    best = float("inf")
    chosen = None
    for u in range(updates+1):
        if u:
            model.train()
            opt.zero_grad(set_to_none=True)
            opt.param_groups[0]["lr"] = 3e-4 * (0.1 + 0.9*(1+math.cos(math.pi*u/updates))/2) * min(1, u/16)
            pick = torch.randint(len(train["ep"]),(32,), generator=rng)
            loss = model(train, pick).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1, error_if_nonfinite=True)
            opt.step()
        if u == 0 or u in intervals:
            y = errors(model, val)
            value = float(y.mean())
            gain = float((y[:,1]-y[:,0]).mean())
            curve[u] = dict(validation_nll=value, validation_gain=gain)
            if value < best:
                best, chosen, selected = value, deepcopy(model.state_dict()), u
            print(name, u, json.dumps(curve[u]), flush=True)
    model.load_state_dict(chosen)
    return curve, selected


def run(updates, smoke):
    train, val, dev = (torch.load(OUT/(f"{name}.pt" if not smoke else "smoke.pt"),
                                  map_location="cpu", mmap=True, weights_only=True)
                       for name in ("train","val","dev"))
    if not smoke:
        sources = [set(x["source"]) for x in (train,val,dev)]
        assert all(not (a & b) for i, a in enumerate(sources) for b in sources[i+1:])
    model, _, _ = E.load("start")
    frozen_no_train = Predictor(model)
    baseline = report(dev, errors(frozen_no_train, dev))
    outputs = {}
    for name in ("native","direct"):
        reader = Predictor(model, direct=(name == "direct"))
        curve, chosen = fit(reader, name, train, val, updates, (100,300))
        scores = report(dev, errors(reader, dev))
        outputs[name] = dict(curve=curve, chosen=chosen, dev=scores)
        if not smoke:
            torch.save({"readout":reader.state_dict(), "update":chosen, "direct":name=="direct"},
                       OUT/f"{name}.pt")
    score = outputs["native"]["dev"]
    conditions = {
        "natural_uniform": score["uniform"]["b_minus_f"][1]>0,
        "night_creature": (score["night_creatures"] is not None
                           and score["night_creatures"]["n"]>=60
                           and score["night_creatures"]["b_minus_f"][1]>0),
    }
    rec = dict(baseline=baseline, outputs=outputs, gate=conditions, passed=all(conditions.values()))
    if not smoke:
        (HERE/"results.json").write_text(json.dumps(rec,indent=2)+"\n")
    print("native gate", json.dumps(conditions), flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--updates",type=int,default=600)
    parser.add_argument("--smoke",action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4 if not args.smoke else 2)
    run(args.updates, args.smoke)
