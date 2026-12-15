"""P1.5 and P1.6 on AP1's S1 place-memory cohorts and movement readout (proposed; run only after review).

Claim under test: AP1's place memory redraws returns the 8-frame window cannot reach (S1: ground 0.945, periphery MSE
0.041 vs 0.199 empty) better than a world without it. Competing: P1.5 and P1.6 already redraw them from their record
and belief. Separating control: their own generated frames on the identical cohorts.

For each world:
- the same 30,000 DEV moments as every S1 (s1.one_step's rule, seed 0);
- its own sampler (s1.one_step: real 8-frame history, seeded uniform looks, as in its own S1);
- its own checkpoint-bound ground reader (its s1/results.reader.pt);
- the cohorts from the labels (ap1_metrics.panels) on the first 4,096 moments, exactly as AP1's place panel;
- movement (ap1_metrics.movement_report) on all 30,000, from the action alone, against the recorded displacement.

Run on a free GPU:  .venv/bin/python -m artifacts.experiments.20261216_s1_dissection.baseline_panels
"""

import os

os.environ.setdefault("MAMBA_DETERMINISTIC", "1")
os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import json
import time

import numpy as np
import torch

from saccade import model as M, train as T
from saccade.eval import ap1_metrics as AM, s1 as S1

OUT = T.ROOT / "artifacts/experiments/20261216_s1_dissection/run"
WORLDS = {"P1.5": T.ROOT / "artifacts/experiments/20261116_p15/run", "P1.6": T.ROOT / "artifacts/experiments/20261120_p16/run"}
N_DRAWS, N_PANEL = 30000, 4096                                # S1's draws; AP1's paired place panel (ap1_replay.CONTROLS)


def world(name, run):
    t0 = time.monotonic()
    ckpt = run / "ckpt_10.pt"
    ck = torch.load(ckpt, weights_only=False, map_location="cpu", mmap=True)
    cfg = ck["cfg"]
    model = M.M0(cfg).to(S1.DEV)
    model.load_state_dict(ck["model"])
    model.eval()
    del ck
    Ldv = dict(np.load(S1.LABELS / "s0_dev_labels.npz"))
    enc = S1.encode(model, Ldv, cfg, None)
    ep, ts, gen = S1.one_step(model, enc, cfg, N_DRAWS, np.random.default_rng(0))
    reader = S1.load_reader(run / "s1/results.reader.pt", ckpt, S1.DEV)
    grab = lambda k, lag=0: torch.stack([enc[e][k][t - lag] for e, t in zip(ep, ts)])
    p, v, prev = grab("p"), grab("v"), grab("p", 1)
    start = np.r_[0, np.cumsum(Ldv["ep_T"] + 1)][:-1]
    pos = lambda lag: Ldv["s_pos"][start[ep] + ts - lag]
    truth, action = pos(0) - pos(1), grab("prev_action").numpy()
    res = {"world": name, "checkpoint": str(ckpt), "draws": N_DRAWS, "panel": N_PANEL,
           "movement": AM.movement_report(ep, action, truth, prev, dict(real=p, generated=gen["p"]))}
    ids, n = ep[:N_PANEL], N_PANEL
    target, masks = AM.panels(Ldv, ids, ts[:n])
    real_ok = AM.terrain(reader, p[:n], v[:n], S1.DEV) == target
    gen_ok = AM.terrain(reader, gen["p"][:n], gen["v"][:n], S1.DEV) == target
    mse = (gen["p"][:n, :63].float() - p[:n, :63].float()).square().mean(-1).numpy()
    res["place"] = {k: dict(ground_from_real=AM.measure(real_ok, m, ids), ground_from_generated=AM.measure(gen_ok, m, ids),
                            periphery_mse=AM.measure(np.broadcast_to(mse[:, None], m.shape).copy(), m, ids))
                    for k, m in masks.items()}
    res["seconds"] = time.monotonic() - t0
    return res


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    out = {name: world(name, run) for name, run in WORLDS.items()}
    (OUT / "baseline_panels.json").write_text(json.dumps(out, indent=1, default=float))
    for name, r in out.items():
        print(name, {k: (r["place"][k]["ground_from_generated"] or {}).get("mean") for k in ("recent", "archive",
              "gap_257_plus", "archive_after_seen_change", "unseen")},
              {k: r["movement"]["generated"][k]["mean"] for k in ("exact", "open", "blocked")}, flush=True)


if __name__ == "__main__":
    main()
