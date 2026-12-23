"""Is every new part connected, and used? The trainer's own losses on held-out mazes, from their start, with one part removed or given something false
at a time; everything else, noise included, equal. Not a verdict on any part: a part that changes nothing is dead or not needed yet.

    PYTHONPATH=<this folder> python -P in_use.py CHECKPOINT OUT.json [CHUNKS]
"""
import json, sys
from pathlib import Path

import numpy as np
import torch

from saccade import data as D, model as M, train as TR

DEV = torch.device("cuda")


@torch.no_grad()
def run(cfg, state, change, chunks):
    """The mean of each loss term per stream [16] over `chunks` chunks of 64 steps, both microbatches."""
    d, P = cfg["data"], cfg["data"]["context_prefix"]
    model = M.M0(cfg).to(DEV)
    model.load_state_dict(state)
    model.eval()
    change = change or {}
    if "weights" in change:
        change["weights"](model)
    streams = D.Streams(D.load_split(cfg)["monitor"], d["streams"], P, seed=5, sensor=None)
    carry, cache = model.belief.initial(d["streams"], DEV), torch.zeros(d["streams"], P + 1, cfg["belief"]["width"], device=DEV)
    record, place, out = model.record.zero(d["streams"], DEV), model.denoiser.place.store(d["streams"], 1001 + P + 64, DEV, blank=P), []
    for i in range(chunks):
        chunk = streams.next(64)
        if "chunk" in change:
            change["chunk"](chunk)
        place.room(64, P)
        for b in range(0, d["streams"], 4):
            rows = np.arange(b, b + 4)
            torch.manual_seed(1000 * i + b)
            terms, new, cache[rows], record[rows] = TR.p1_losses(model, D.select(chunk, rows), M.carry_rows(carry, rows), cache[rows], cfg, np.zeros(4, bool), 0,
                                                                record[rows], place.lanes(slice(b, b + 4)))
            M.carry_put(carry, rows, new)
            out.append([float(terms[k]) for k in TERMS])
        place.t += 64
    return np.array(out)


TERMS = ("g1", "movement", "reward", "reward_forecast", "tsp")


def zero(path, rows=slice(None)):
    def f(model):
        p = model.get_parameter(path)
        p[rows] = 0
    return {"weights": f}


def gates(model):
    for g in model.denoiser.place.gate:
        g.zero_()


def felt(columns, value):
    def f(chunk):
        chunk["felt"][..., columns] = value(chunk["felt"][..., columns])
    return {"chunk": f}


def still(model):
    was = model.movement.features
    model.movement.features = lambda tok, action, last: was(tok, action, torch.zeros_like(last))


def main():
    ck = torch.load(sys.argv[1], weights_only=False, map_location="cpu", mmap=True)
    cfg, chunks = ck["cfg"], int(sys.argv[3]) if len(sys.argv) > 3 else 14
    colours = np.unique(np.concatenate([np.unique(D.episode_fields(e)["asked"].numpy(), axis=0) for e in D.load_split(cfg)["monitor"][:8]]), axis=0)

    def another(x):                                                      # each colour becomes the next one of the palette
        i = np.abs(x[..., None, :] - colours).sum(-1).argmin(-1)
        return colours[(i + 1) % len(colours)]
    place = "denoiser.place."
    changes = {"as it is": None, "no memory of places": {"weights": gates}, "no direction in the choice": zero(place + "pair", slice(6, 8)), "no viewpoint terms at all": zero(place + "pair"),
               "what is recalled isn't turned": zero(place + "turn"), "its own motion hidden from Mamba": felt(slice(0, 3), np.zeros_like), "another object asked for": felt(slice(3, 6), another),
               "the movement head not told the last motion": {"weights": still}}
    base, out = run(cfg, ck["model"], None, chunks), {}
    for name, change in changes.items():
        x = base if change is None else run(cfg, ck["model"], change, chunks)
        out[name] = {k: [float(x[:, i].mean()), 100 * float((x[:, i] - base[:, i]).mean() / base[:, i].mean()), 196 * float((x[:, i] - base[:, i]).std() / len(x) ** 0.5 / base[:, i].mean())]
                     for i, k in enumerate(TERMS)}
        print(f"{name:46s}" + "  ".join(f"{k} {v[0]:.5f} ({v[1]:+.1f}% ±{v[2]:.1f})" for k, v in out[name].items()), flush=True)
    m, p = {k: v for k, v in ck["model"].items()}, "denoiser.place."
    size = lambda k: float(m[k].float().square().mean().sqrt())
    out["weights grown from zero"] = {"gates": [round(size(f"{p}gate.{i}"), 5) for i in range(cfg["denoiser"]["layers"])], "viewpoint terms": [round(float(v), 5) for v in m[p + "pair"].float().square().mean((1, 2)).sqrt()],
                                      "turn": [round(float(v), 5) for v in m[p + "turn"].float().square().mean((0, 2)).sqrt()]}
    print(json.dumps(out["weights grown from zero"]))
    Path(sys.argv[2]).write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
