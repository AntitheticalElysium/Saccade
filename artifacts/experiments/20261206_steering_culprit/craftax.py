"""Does the culprit generalize? The Craftax judge of pilot.py's P1.5 continuations (SOURCE p15), on the increment
audit's own banks and machinery (20261119_p15_increment_audit/frozen.py: 48 DEV histories per cohort chosen with its
seed, 8 production draws each at K = 4, its digit readers fit on each world's own tokens), plus matching negatives
(E14: a selective dose needs them): the same faced coal / stone with the tool and a non-DO action, count unchanged.
- exact:      the generated digit = the recorded successor (increments)
- first_move: the first clean estimate's projection on the recorded digit change (0 copy, 1 successor)
- false:      the generated digit differs from the previous one (negatives: a drawn increment that did not happen)
Paired across worlds: the same histories and base noise.
PYTHONPATH=. MAMBA_DETERMINISTIC=1 JAX_PLATFORMS=cpu .venv/bin/python -m artifacts.experiments.20261206_steering_culprit.craftax NAME CKPT
  ... craftax compare A B: B - A per cohort and measure, paired by history, intervals resampling parent episodes"""
import copy
import importlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
FZ = importlib.import_module("artifacts.experiments.20261119_p15_increment_audit.frozen")
CV, S = FZ.CV, FZ.S
COHORTS = ("stone_1", "stone_2", "coal_1", "wood_unlock", "coal_unlock", "iron_unlock")


def negatives(T):
    rng, ok, out = np.random.default_rng(FZ.SEED), (T["t"] >= CV.P) & ~T["asleep"] & ~T["mob_on"], {}
    for kind in ("coal", "stone"):
        block, _, cell, tool = CV.MINING[kind]
        c = T["inv"][:, CV.HUD[cell][1]]
        m = ok & (T["view"] == block) & (c <= 8) & (T["inv"][:, tool] >= 1) & (T["action"] != CV.DO)
        m &= T["true_inv"][:, CV.HUD[cell][1]] == c
        out[f"{kind}_hold"] = (np.sort(rng.choice(np.flatnonzero(m), 48, replace=False)), cell, None)
    return out


@torch.no_grad()
def draw(model, cfg, cached, labels, starts, cell, reader):
    """Per history x draw: the generated digit, the recorded previous and successor digits (read clean), and the
    first clean estimate's projection on the recorded change (frozen.py's sample, without its K8 and head checks)."""
    rng = torch.Generator(device=FZ.DEV).manual_seed(4100 + FZ.SEED)
    out = {k: [] for k in ("digit", "before", "after", "first_move")}
    with FZ.capture() as captured:
        native = CV.IF.futures(model, cached, labels, starts, FZ.K, cfg, rng)
    n = 0
    for (p, g, v), history, fix, first in captured:
        rows = [starts[i] for i in native["tuple"][np.arange(len(p)) + n]]
        n += len(p)
        take = lambda key, dt: torch.stack([cached[e][key][t + dt] for e, t in rows]).to(FZ.DEV).float()
        read = lambda tokens, vv: reader(torch.cat([tokens[:, cell], vv], -1))["y"].argmax(-1).cpu().tolist()
        prev, after = take("p", -1), take("p", 0)
        out["digit"] += read(p[:, 0].float(), v[:, 0].float())
        out["before"] += read(prev, take("v", -1))
        out["after"] += read(after, take("v", 0))
        change = after[:, cell] - prev[:, cell]
        out["first_move"] += (((first[:, cell] - prev[:, cell]) * change).sum(-1)
                              / change.square().sum(-1).clamp_min(1e-8)).cpu().tolist()
    return {k: np.asarray(x).reshape(len(starts), FZ.K) for k, x in out.items()}


def compare(a, b):
    A, B = (json.loads((HERE / "run" / f"craftax_{n}.json").read_text())["cohorts"] for n in (a, b))
    out = {}
    for cohort, row in A.items():
        assert B[cohort]["j"] == row["j"], cohort
        for key in ("exact", "first_move", "false"):
            if key in row:
                d = np.asarray(B[cohort][key]) - np.asarray(row[key])
                out[f"{cohort}.{key}"] = [float(np.mean(row[key])), float(np.mean(B[cohort][key])), *FZ.interval(d, np.asarray(row["episodes"]))]
                print(f"{cohort:12s} {key:10s} {a} {out[f'{cohort}.{key}'][0]:.3f}  {b} {out[f'{cohort}.{key}'][1]:.3f}  "
                      f"diff {out[f'{cohort}.{key}'][2]:+.3f} [{out[f'{cohort}.{key}'][3]:+.3f}, {out[f'{cohort}.{key}'][4]:+.3f}]")
    (HERE / "run" / f"craftax_compare_{a}_vs_{b}.json").write_text(json.dumps(out, indent=1) + "\n")


def main():
    if sys.argv[1] == "compare":
        return compare(sys.argv[2], sys.argv[3])
    name, path = sys.argv[1], Path(sys.argv[2]).resolve()
    model, cfg = CV.IF.load(path)
    model.requires_grad_(False)
    cfg = copy.deepcopy(cfg)
    cfg["edm"]["sampler"]["steps"] = 4
    FZ.EV.guard()
    readers = FZ.fit_readers(model, cfg)
    labels = dict(np.load(S.LABELS / "s0_dev_labels.npz"))
    T = CV.transitions(labels)
    bank = {k: v for k, v in FZ.prepare_bank(labels, T).items() if k in COHORTS} | negatives(T)
    episodes = sorted({int(T["ep"][j]) for js, *_ in bank.values() for j in js})
    local = {e: i for i, e in enumerate(episodes)}
    sub = FZ.SUB(labels, episodes)
    encoded = S.encode(model, sub, cfg)
    result = {"checkpoint": str(path), "cohorts": {}}
    for cohort, (js, cell, value) in bank.items():
        starts = [(local[int(e)], int(t)) for e, t in zip(T["ep"][js], T["t"][js])]
        r = draw(model, cfg, encoded, sub, starts, cell, readers[cell])
        row = {"j": js.tolist(), "episodes": T["ep"][js].tolist(),
               "reader_check": float((r["before"] == (r["after"] if value is None else value)).mean())}
        if value is None:
            row["false"] = (r["digit"] != r["before"]).mean(1).tolist()
        else:
            row["exact"], row["first_move"] = (r["digit"] == value + 1).mean(1).tolist(), r["first_move"].mean(1).tolist()
        result["cohorts"][cohort] = row
        print(cohort, {k: round(float(np.mean(v)), 4) for k, v in row.items() if k in ("exact", "first_move", "false", "reader_check")},
              flush=True)
    (HERE / "run" / f"craftax_{name}.json").write_text(json.dumps(result) + "\n")


if __name__ == "__main__":
    main()
