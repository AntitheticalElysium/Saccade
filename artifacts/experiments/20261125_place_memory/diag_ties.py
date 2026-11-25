"""Does the read keep the newest sighting of a place? (11-25, engineering diagnostic, scoring only.) The read ranks
sightings by code similarity, and sightings of the same place reached by different paths differ only by float noise in
their codes; its tie-break (newest first) is 1e-6 x frame / capacity. On the coverage gate's revisit cells (held-out TRAIN
270-279 and 12 panel episodes), by hindsight from the sense:
- coverage: some candidate shows the right world place (the gate's measure);
- newest kept: the newest earlier frame that saw that place is among the candidates at that place;
- the age gap: the newest right-place candidate's age minus the newest available sighting's age;
- the spread of similarity among right-place candidates (the size of the near-ties);
- how many earlier frames saw the place, and how many right-place candidates the read kept."""
import importlib, json

import numpy as np
import torch

PL = importlib.import_module("artifacts.experiments.20261125_place_memory.place")
LM, DEV, MAP = PL.LM, PL.DEV, PL.MAP
SIM = 5 + 16 + 1 + 8 + 64 + 1 + 9 + PL.PH                # the similarity's index in the read's features


def measure(parts, eps):
    K = torch.stack([LM.KR[:MAP].float(), LM.KC[:MAP].float()], -1).to(DEV)
    Kn = K.cpu().numpy().astype(np.int64)
    world = parts["calib"].world[:MAP].cpu().numpy().astype(bool)
    acc = {"cells": 0, "covered": 0, "newest_kept": 0, "gap": [], "spread": [], "avail": [], "kept": []}
    order = sorted(range(len(eps)), key=lambda i: eps[i]["T"])
    for g0 in range(0, len(order), PL.LANES):
        grp = [eps[i] for i in order[g0:g0 + PL.LANES]]
        B, C = len(grp), max(e["T"] for e in grp) + 1
        XT = torch.zeros(B, C, 2, device=DEV)
        for b, e in enumerate(grp):
            XT[b, :e["T"] + 1] = torch.cumsum(PL.sensed(e), 0).to(DEV)
        XTn = XT.round().long().cpu().numpy()
        seen = [dict() for _ in range(B)]                              # place -> frames that saw it
        bi = torch.arange(B, device=DEV)

        def hook(mem, tt, x, active):
            t = int(tt[0])
            if t == 0:
                return
            ac = active.cpu().numpy()
            rev = []
            for b in range(B):
                if not ac[b]:
                    continue
                now = XTn[b, t] + Kn; prev = {tuple(v) for v in XTn[b, t - 1] + Kn}
                for c in range(MAP):
                    pc = tuple(now[c])
                    if world[c] and pc not in prev and pc in seen[b]:
                        rev.append((b, c, seen[b][pc]))
            if not rev:
                return
            f, _ = mem.read(tt, x)
            fr, ce, ok = mem.last_read
            pe = XT[bi[:, None, None], fr] + K[ce.clamp(max=MAP - 1)]
            pq = XT[:, t][:, None, None] + K[None, :, None]
            right = (((pe - pq).abs().amax(-1) < 0.5) & ok).cpu().numpy()
            frn, simn = fr.cpu().numpy(), f[..., SIM].cpu().numpy()
            for b, c, frames in rev:
                acc["cells"] += 1
                acc["avail"].append(len(frames))
                r = right[b, c]
                acc["kept"].append(int(r.sum()))
                if not r.any():
                    continue
                acc["covered"] += 1
                newest = max(frames)
                kept = frn[b, c][r]
                acc["newest_kept"] += int(newest in set(kept.tolist()))
                acc["gap"].append(int(newest - kept.max()))
                s = simn[b, c][:r.shape[-1]][r]
                if len(s) > 1:
                    acc["spread"].append(float(s.max() - s.min()))

        def post(mem, tt, active):
            t = int(tt[0]); ac = active.cpu().numpy()
            for b in range(B):
                if ac[b]:
                    for v in XTn[b, t] + Kn:
                        seen[b].setdefault(tuple(v), []).append(t)
        PL.run_lanes(parts, grp, hook=hook, post_hook=post)
        torch.cuda.empty_cache()
    gap = np.array(acc["gap"]); sp = np.array(acc["spread"])
    return {"cells": acc["cells"], "coverage": acc["covered"] / acc["cells"],
            "newest_kept_of_covered": acc["newest_kept"] / acc["covered"],
            "age_gap_frames": {"mean": float(gap.mean()), "median": float(np.median(gap)), "share_above_0": float((gap > 0).mean()),
                               "share_above_50": float((gap > 50).mean())},
            "sightings_available_median": float(np.median(acc["avail"])), "share_more_than_12_available": float((np.array(acc["avail"]) > 12).mean()),
            "right_candidates_kept_mean": float(np.mean(acc["kept"])),
            "similarity_spread_right_place": {"median": float(np.median(sp)), "p90": float(np.quantile(sp, 0.9)), "max": float(sp.max())}}


if __name__ == "__main__":
    parts = PL.load()
    data, panel = PL.train_data(), torch.load(LM.DATA / "tokens_panel.pt")
    res = measure(parts, data[270:280] + panel[:12])
    print(json.dumps(res, indent=1))
    (PL.HERE / "diag_ties.json").write_text(json.dumps(res, indent=1) + "\n")
