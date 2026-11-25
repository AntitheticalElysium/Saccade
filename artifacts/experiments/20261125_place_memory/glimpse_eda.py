"""Does the read's retrieval keep a sighting the eye looked at? (11-26, the user's question; scoring only, CPU.) On the
first 400 frames of the coverage gate's first 4 TRAIN and first 4 panel episodes (the sense present, the panel's own
fixations), for each revisit cell (as the gate counts them):
- the earlier sightings of its place, and those whose glimpse window covered it (a fine token for that place);
- the read's candidates for that drawn cell: right-place ones, and right-place ones with the glimpse.
If retrieval ignored the glimpse, the glimpsed share among kept right-place candidates would equal its share among the
available sightings.
    LOC_DEVICE=cpu JAX_PLATFORMS=cpu PYTHONPATH=$PWD .venv/bin/python artifacts/experiments/20261125_place_memory/glimpse_eda.py
"""
import importlib, json, time
import numpy as np
import torch

torch.set_num_threads(6)
PL = importlib.import_module("artifacts.experiments.20261125_place_memory.place")
LM, MAP = PL.LM, PL.MAP
FRAMES = 400


def main():
    t0 = time.time()
    parts = PL.load()
    data, panel = PL.train_data(), torch.load(LM.DATA / "tokens_panel.pt")
    eps = data[270:274] + panel[:4]
    grp = [{k: (v[:FRAMES + 1] if torch.is_tensor(v) and len(v) > FRAMES + 1 else v) for k, v in e.items()} | {"T": min(e["T"], FRAMES)} for e in eps]
    for e in grp:
        e["pos"] = e["pos"][:e["T"] + 1]
    K = np.stack([LM.KR[:MAP].numpy(), LM.KC[:MAP].numpy()], -1).astype(np.int64)
    world = parts["calib"].world[:MAP].cpu().numpy().astype(bool)
    B = len(grp)
    X = [torch.cumsum(PL.sensed(e), 0).round().long().numpy() for e in grp]
    reads = {}

    def hook(mem, tt, x, active):
        t = int(tt[0])
        if t == 0:
            return
        mem.read(tt, x)
        f_, c_, ok = mem.last_read
        reads[t] = (f_.numpy().copy(), c_.numpy().copy(), ok.numpy().copy(), active.numpy().copy())
    mem, _ = PL.run_lanes(parts, grp, hook=hook)
    win = mem.win.numpy()
    acc = {"revisit_cells": 0, "with_glimpsed_sighting": 0, "kept_a_glimpsed_right": 0, "kept_any_right": 0,
           "available": 0, "available_glimpsed": 0, "kept_right": 0, "kept_right_glimpsed": 0}
    for b in range(B):
        T = grp[b]["T"]
        seen_all, seenw, glimpsed = set(), {}, {}
        for t in range(T + 1):
            pall = [tuple(v) for v in X[b][t] + K]
            if t > 0 and reads[t][3][b]:
                prev = {tuple(v) for v in X[b][t - 1] + K}
                f_, c_, ok, _ = reads[t]
                for kk, pc in enumerate(pall):
                    if not (world[kk] and pc not in prev and pc in seen_all):
                        continue
                    acc["revisit_cells"] += 1
                    av, ag = seenw.get(pc, set()), glimpsed.get(pc, set())
                    acc["available"] += len(av); acc["available_glimpsed"] += len(ag)
                    if ag:
                        acc["with_glimpsed_sighting"] += 1
                    right, right_g = 0, 0
                    for j in range(f_.shape[-1]):
                        if not ok[b, kk, j]:
                            continue
                        f, c = int(f_[b, kk, j]), int(c_[b, kk, j])
                        if c < MAP and tuple(X[b][f] + K[c]) == pc:
                            right += 1
                            right_g += int(c in set(win[b, f].tolist()))
                    acc["kept_right"] += right; acc["kept_right_glimpsed"] += right_g
                    acc["kept_any_right"] += int(right > 0)
                    if ag:
                        acc["kept_a_glimpsed_right"] += int(right_g > 0)
            wset = set(win[b, t].tolist())
            for kk, pc in enumerate(pall):
                if world[kk]:
                    seenw.setdefault(pc, set()).add(t)
                    if kk in wset:
                        glimpsed.setdefault(pc, set()).add(t)
            seen_all.update(pall)
    n = acc["revisit_cells"]
    res = {"counts": acc,
           "share_with_a_glimpsed_sighting": acc["with_glimpsed_sighting"] / n,
           "of_those_a_glimpsed_right_candidate_kept": acc["kept_a_glimpsed_right"] / max(acc["with_glimpsed_sighting"], 1),
           "glimpsed_share_of_available_sightings": acc["available_glimpsed"] / max(acc["available"], 1),
           "glimpsed_share_of_kept_right_candidates": acc["kept_right_glimpsed"] / max(acc["kept_right"], 1),
           "right_candidates_kept_per_cell": acc["kept_right"] / n, "sightings_available_per_cell": acc["available"] / n,
           "seconds": time.time() - t0}
    print(json.dumps(res, indent=1), flush=True)
    (PL.HERE / "glimpse_eda.json").write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
