"""Are the read's training features the ones the readings compute? (11-26, diagnosis.) The 11-24 code trained without
outages still reads memory as well as the 11-24 run (+0.521 / +0.499, no_outage_1124.py), while this code's two runs
read it less (+0.440 / +0.435 at 2-16), and either trained denoiser reads either memory alike at reading time
(swap_check.py). So the difference lies in what training gives the denoiser. This check takes the memory phase first:
stage B's own streams (the same checkpoint state, chunks and perception) through StreamBatch as training ran it (CUDA
graphs, 16 lanes, the prefix cache), against the readings' path (place.run_lanes through capture, no graphs) on the
same per-frame inputs, for every lane whose episode starts inside the window (so both begin from an empty memory at
t = 0). No denoiser is involved: the features do not depend on it.

    MAMBA_DETERMINISTIC=1 LOC_DEVICE=cuda JAX_PLATFORMS=cpu PYTHONPATH=$PWD .venv/bin/python \
        artifacts/experiments/20261125_place_memory/train_path_check.py [chunks]
"""
import importlib, json, os, sys, time

import numpy as np
import torch

W = importlib.import_module("artifacts.experiments.20261125_place_memory.world")
PL, PR, S2, D, TR = W.PL, W.PR, W.S2, W.D, W.TR
DEV, MAP = W.DEV, W.MAP
CAP, LANES = 400, 8                                                   # frames per episode compared, lanes compared
GRAPHS = os.environ.get("CHECK_GRAPHS", "1") == "1"                    # the training path as run (CUDA graphs), or without
OLD = os.environ.get("CHECK_CODE") == "1124"                            # the 11-24 code (oldloc, its outages removed as in
TIE = os.environ.get("CHECK_TIE") == "frames"                          # the 11-24 tie-break (1e-6 x frame / frames so far)
if TIE:                                                                  # in place of / capacity, in both paths (no graphs)
    GRAPHS = False
    _read = PL.READ
    PL.READ = lambda *a: _read(*a[:17], max(int(a[13].max()), 1), *a[18:])
if OLD:                                                                  # no_outage_1124.py) on the same chunks
    OW = importlib.import_module("oldloc.world")
    OW.LOC.outage_mask = lambda T, rng: np.zeros(T + 1, bool)


def main(chunks):
    t0 = time.time()
    parts = OW.LOC.load(W.HERE.parent / "20261124_learned_location" / "run" / "location_v2.pt") if OLD else PL.load()
    ck = torch.load(S2.P15, map_location=DEV, weights_only=False)
    model, cfg = S2.AI.load(S2.P15)
    model.eval()
    d, P = cfg["data"], cfg["data"]["context_prefix"]
    split = D.load_split(cfg)
    streams = PR.PosStreams(split["train"], d["streams"], P, seed=ck["world_seed"], targets_offsets=D.frame_offsets(split["train"]))
    streams.load_state(ck["streams"])
    spos, start = PR.label_positions(split["train"])
    n = d["streams"]
    seen = [dict() for _ in range(n)]                                    # pass 1: which lanes start an episode inside the window
    for u in range(chunks):
        chunk = streams.next(64)
        for b in range(n):
            for j in range(chunk["ep_index"].shape[1]):
                if chunk["valid"][b, j] and chunk["ep_index"][b, j] >= 0:
                    seen[b].setdefault(int(chunk["ep_index"][b, j]), set()).add(int(chunk["ts"][b, j]))
    target = {}
    for b in range(n):
        for e, tset in seen[b].items():
            if 0 in tset:
                T = 0
                while T + 1 in tset and T + 1 <= CAP:
                    T += 1
                if T >= 64:
                    target[b] = (e, T)
                break
    target = dict(list(target.items())[:LANES])
    print("targets", target, flush=True)
    streams.load_state(ck["streams"])                                     # pass 2: the same chunks, as training ran them
    sb = (OW if OLD else W).StreamBatch(parts, n, split["train"], spos, start)
    if not GRAPHS and not OLD:                                                       # the same training path without CUDA graphs
        sb.mem = PL.PlaceMemory(parts, n, sb.C, graphs=False)
    rec = [dict() for _ in range(n)]
    again = []
    for u in range(chunks):
        chunk = streams.next(64)
        fr = torch.as_tensor(chunk["frames"], device=DEV)
        fx = torch.as_tensor(chunk["fixation"], device=DEV)
        with torch.no_grad(), TR.autocast(DEV, cfg):
            Pc = model.perception(fr, fx)
        feats = sb.feats(chunk, Pc)
        feats = feats if OLD else feats[0]
        ei, ts, valid = chunk["ep_index"], chunk["ts"], chunk["valid"]
        for b, (e0, T0) in target.items():
            for j in range(ei.shape[1]):
                if not valid[b, j] or int(ei[b, j]) != e0 or int(ts[b, j]) > T0:
                    continue
                key = (e0, int(ts[b, j]))
                row = {"p": Pc.p[b, j].float().cpu(), "v": Pc.v[b, j].float().cpu(), "g": Pc.g[b, j].float().cpu(),
                       "fix": torch.as_tensor(chunk["fixation"][b, j]).long(), "prev_action": int(chunk["prev_action"][b, j]),
                       "feat": feats[b, j].cpu()}
                if key in rec[b]:                                        # delivered again (a prefix frame): from the cache, or
                    dd = float((rec[b][key]["feat"].float() - row["feat"].float()).abs().max())   # recomputed after a reset
                    again.append(dd)
                    continue
                rec[b][key] = row
    print("chunks", chunks, "seconds", round(time.time() - t0), flush=True)
    res = {"chunks": chunks, "lanes": [], "delivered_again": {"frames": len(again), "differ": int(np.sum(np.array(again) > 1e-2)),
                                                       "max_abs_diff": max(again, default=0.0)}}
    print(json.dumps(res["delivered_again"]), flush=True)
    eps_d, keys = [], []
    for b, (e, T) in target.items():
        assert sorted(t for (ee, t) in rec[b]) == list(range(T + 1))
        rows = [rec[b][(e, t)] for t in range(T + 1)]
        ed = {k: torch.stack([torch.as_tensor(r[k]) for r in rows]) for k in ("p", "v", "g", "fix")}
        ed["prev_action"] = torch.tensor([r["prev_action"] for r in rows])
        ed["pos"] = spos[start[e]:start[e] + T + 1].astype(np.int64)
        eps_d.append(ed); keys.append((b, e, T))
    want = [set(range(1, T + 1)) for (_, _, T) in keys]
    _, caps = OW.capture(parts, eps_d, "full", None, want=want) if OLD else W.capture(parts, eps_d, want=want)
    SIM = W.REL.stop                                                     # the similarity column (after the code difference)
    tot = {"frames": 0, "cells": 0, "count_differs": 0, "sims_differ": 0, "rows_differ": 0}

    def canon(x):
        """Rows present, ordered by similarity then age: invariant to the order among exact ties."""
        x = x[x[:, 0] > 0]
        o = np.lexsort((x[:, 1], -x[:, SIM]))
        return x[o]
    for (b, e, T), c in zip(keys, caps):
        cnt = sims = rows = 0; na = nr_ = 0; first = None; aa = ar = 0.0
        dage = lambda x: np.expm1(x[..., 1] * np.log(1000.0)) * (x[..., 0] > 0)
        for t in range(1, T + 1):
            A_, R_ = rec[b][(e, t)]["feat"].float().numpy(), c["feat"][t].float().numpy()
            ca, cr = (A_[..., 0] > 0).sum(-1), (R_[..., 0] > 0).sum(-1)
            na += int(ca.sum()); nr_ += int(cr.sum()); aa += float(dage(A_).sum()); ar += float(dage(R_).sum())
            if first is None and (ca != cr).any():
                k0 = int(np.argmax(ca != cr))
                age = lambda x: sorted(int(round(np.expm1(r[1] * np.log(1000.0)))) for r in x if r[0] > 0)
                first = {"t": t, "train": ca.tolist(), "readings": cr.tolist(), "cell": k0,
                         "ages_train": age(A_[k0]), "ages_readings": age(R_[k0])}
            for k in range(MAP):
                a_, r_ = canon(A_[k]), canon(R_[k])
                if len(a_) != len(r_):
                    cnt += 1; continue
                if len(a_) and np.abs(np.sort(a_[:, SIM]) - np.sort(r_[:, SIM])).max() > 1e-3:
                    sims += 1; continue
                if len(a_) and np.abs(a_ - r_).max() > 1e-2:
                    rows += 1
        tot["frames"] += T; tot["cells"] += T * MAP
        tot["count_differs"] += cnt; tot["sims_differ"] += sims; tot["rows_differ"] += rows
        res["lanes"].append({"lane": b, "episode": e, "frames": T, "count_differs": cnt, "sims_differ": sims, "rows_differ": rows,
                             "present_per_cell": {"train": na / (T * MAP), "readings": nr_ / (T * MAP)},
                             "mean_age": {"train": aa / max(na, 1), "readings": ar / max(nr_, 1)}, "first_count_difference": first})
        print(json.dumps(res["lanes"][-1]), flush=True)
    res["total"] = tot | {k + "_share": tot[k] / max(tot["cells"], 1) for k in ("count_differs", "sims_differ", "rows_differ")} | {"seconds": time.time() - t0}
    print(json.dumps(res["total"]), flush=True)
    (W.HERE / f"train_path_check{'_1124' if OLD else ''}{'_tie_frames' if TIE else ('' if GRAPHS else '_no_graphs')}.json").write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 60)
