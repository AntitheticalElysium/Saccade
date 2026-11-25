"""Discussion support (11-25 night, scoring only, CPU; no model trained or changed). On the coverage gate's episodes
(TRAIN 270-279 + 12 panel), with the sense present:
A. the committed read's redundancy: per frame and per 16-frame tile (the denoiser read's tile), valid candidate slots
   against distinct stored sightings (frame, cell) and distinct frames;
B. whole-frame retrieval: on the gate's revisit cells, the share whose place is in at least one of the top-k earlier
   frames, ranked by (i) true overlap with the view, (ii) overlap with the part of the view the last 8 frames (the
   denoiser's temporal reach) did not see, then overlap, (iii) the location code's similarity (the code cue's frame
   score), (iv) recency, newest first on ties; and a greedy set cover by true positions (near the best k frames can do);
C. repeats at write: for every world cell re-sighted, whether its coarse token equals the newest stored sighting's of
   that place exactly, and the L1 distance between them.
    LOC_DEVICE=cpu JAX_PLATFORMS=cpu PYTHONPATH=$PWD .venv/bin/python artifacts/experiments/20261125_place_memory/retrieval_eda.py 400 artifacts/experiments/20261125_place_memory/retrieval_eda.json
"""
import importlib, json, sys, time
import numpy as np
import torch

torch.set_num_threads(6)
PL = importlib.import_module("artifacts.experiments.20261125_place_memory.place")
LM, MAP = PL.LM, PL.MAP
KS = [1, 2, 4, 8, 16, 32, 64]
A_FRAMES = int(sys.argv[1]) if len(sys.argv) > 1 else 400
OUT = sys.argv[2] if len(sys.argv) > 2 else "retrieval_eda.json"


def main():
    t0 = time.time()
    parts = PL.load()
    data, panel = PL.train_data(), torch.load(LM.DATA / "tokens_panel.pt")
    eps = data[270:280] + panel[:12]
    K = np.stack([LM.KR[:MAP].numpy(), LM.KC[:MAP].numpy()], -1).astype(np.int64)
    world = parts["calib"].world[:MAP].cpu().numpy().astype(bool)
    wc = np.nonzero(world)[0]
    Kw = K[wc]
    kset = {tuple(v) for v in Kw}
    mask_cache = {}

    def cover_mask(dx):
        """Bitmask of the current view's world cells that a frame displaced by dx (now minus then) also saw."""
        key = (int(dx[0]), int(dx[1]))
        if key not in mask_cache:
            m = 0
            for i, (a, b) in enumerate(Kw):
                if (int(a) + key[0], int(b) + key[1]) in kset:
                    m |= 1 << i
            mask_cache[key] = m
        return mask_cache[key]

    # ---- A: the committed read's redundancy (first A_FRAMES frames of 8 episodes, lanes together)
    grpA = [{k: (v[:A_FRAMES + 1] if torch.is_tensor(v) and len(v) > A_FRAMES + 1 else v) for k, v in e.items()} | {"T": min(e["T"], A_FRAMES)}
            for e in eps[:4] + eps[10:14]]
    for e in grpA:
        e["pos"] = e["pos"][:e["T"] + 1]
    reads = {}

    def hookA(mem, tt, x, active):
        t = int(tt[0])
        if t == 0:
            return
        mem.read(tt, x)
        f_, c_, ok = mem.last_read
        reads[t] = (f_.numpy().copy(), c_.numpy().copy(), ok.numpy().copy(), active.numpy().copy())
    PL.run_lanes(parts, grpA, hook=hookA)
    per_frame, per_tile = [], []
    for b in range(len(grpA)):
        T = grpA[b]["T"]
        for a in range(1, T + 1, 16):
            ent, frs, slots = set(), set(), 0
            for t in range(a, min(a + 16, T + 1)):
                f_, c_, ok, act = reads[t]
                if not act[b]:
                    continue
                m = ok[b]
                e1 = set(zip(f_[b][m].tolist(), c_[b][m].tolist()))
                per_frame.append((int(m.sum()), len(e1), len({f for f, _ in e1})))
                ent |= e1; frs |= {f for f, _ in e1}; slots += int(m.sum())
            if slots:
                per_tile.append((slots, len(ent), len(frs)))
    pf, pt = np.array(per_frame), np.array(per_tile)
    resA = {"frames": int(len(pf)), "per_frame": {"valid_slots_mean": float(pf[:, 0].mean()), "distinct_sightings_mean": float(pf[:, 1].mean()),
                                                   "distinct_frames_mean": float(pf[:, 2].mean()), "distinct_frames_max": int(pf[:, 2].max())},
            "per_16_frame_tile": {"tiles": int(len(pt)), "valid_slots_mean": float(pt[:, 0].mean()), "distinct_sightings_mean": float(pt[:, 1].mean()),
                                  "slots_per_distinct_sighting": float(pt[:, 0].sum() / pt[:, 1].sum()), "distinct_frames_mean": float(pt[:, 2].mean())},
            "seconds": time.time() - t0}
    print("A", json.dumps(resA), flush=True)

    # ---- B and C: positions, codes and tokens only (full episodes)
    cov = {r: np.zeros(len(KS)) for r in ("overlap", "beyond_window", "code", "recent", "greedy")}
    ncells, nframes, need = 0, 0, []
    dup = {"resighted": 0, "exact_equal_to_newest": 0, "entries_all": 0, "l1_to_newest_quantiles": None}
    l1s = []
    for e in eps:
        T = e["T"]
        X = torch.cumsum(PL.sensed(e), 0).round().long().numpy()
        mem, xpre = PL.run_lanes(parts, [e])
        TH = xpre[0].numpy()
        tok = e["p"].float().numpy()[:, :MAP]
        seen_all, seenw, last_tok = set(), {}, {}
        for t in range(T + 1):
            pall = [tuple(v) for v in X[t] + K]
            pw = [tuple(v) for v in X[t] + Kw]
            if t > 0:
                prev = {tuple(v) for v in X[t - 1] + K}
                rev = [pc for i, pc in enumerate(pall) if world[i] and pc not in prev and pc in seen_all]
                if rev:
                    ncells += len(rev); nframes += 1
                    fr = np.arange(t)
                    masks = [cover_mask(X[t] - X[f]) for f in fr]
                    win = 0
                    for f in range(max(0, t - 8), t):
                        win |= masks[f]
                    ovl = np.array([bin(m).count("1") for m in masks])
                    beyond = np.array([bin(m & ~win).count("1") for m in masks])
                    csim = np.cos(TH[:t] - TH[t]).mean(-1)
                    ranks = {"overlap": np.lexsort((-fr, -ovl)), "beyond_window": np.lexsort((-fr, -ovl, -beyond)),
                             "code": np.lexsort((-fr, -csim)), "recent": fr[::-1]}
                    for name, order in ranks.items():
                        for j, k in enumerate(KS):
                            top = set(order[:k].tolist())
                            cov[name][j] += sum(bool(top & seenw.get(pc, set())) for pc in rev)
                    left = {pc for pc in rev if pc in seenw}
                    cand = {}
                    for pc in left:
                        for f in seenw[pc]:
                            cand.setdefault(f, set()).add(pc)
                    got, picks, covered_at = 0, 0, []
                    while left and picks < KS[-1]:
                        f = max(cand, key=lambda z: (len(cand[z] & left), z))
                        g = cand[f] & left
                        left -= g; got += len(g); picks += 1
                        covered_at.append(got)
                    need.append(picks)
                    for j, k in enumerate(KS):
                        cov["greedy"][j] += covered_at[min(k, len(covered_at)) - 1] if covered_at else 0
            for i, pc in enumerate(pw):
                c = wc[i]
                dup["entries_all"] += 1
                if pc in last_tok:
                    dup["resighted"] += 1
                    d = float(np.abs(tok[t, c] - last_tok[pc]).sum())
                    l1s.append(d)
                    dup["exact_equal_to_newest"] += int(d == 0.0)
                last_tok[pc] = tok[t, c]
                seenw.setdefault(pc, set()).add(t)
            seen_all.update(pall)
        print("episode", T, round(time.time() - t0), flush=True)
    l1 = np.array(l1s)
    dup["l1_to_newest_quantiles"] = {q: float(np.quantile(l1, q)) for q in (0.1, 0.25, 0.5, 0.75, 0.9)}
    resB = {"revisit_cells": ncells, "frames_with_revisits": nframes, "k": KS, "coverage": {r: (v / ncells).round(4).tolist() for r, v in cov.items()},
            "greedy_frames_for_full_cover": {"median": float(np.median(need)), "p90": float(np.quantile(need, 0.9)), "max": int(max(need))}}
    res = {"A_read_redundancy": resA, "B_frame_retrieval": resB, "C_duplicates_at_write": dup, "seconds": time.time() - t0}
    print(json.dumps(res, indent=1), flush=True)
    open(OUT, "w").write(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
