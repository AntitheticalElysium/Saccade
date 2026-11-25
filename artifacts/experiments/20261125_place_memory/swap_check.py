"""Reading 1 with the denoiser and the memory swapped (11-26, diagnosis; the user agreed). This stage B's revisit gain
(+0.440 / +0.355) fell short of the 11-24 run's (+0.516 / +0.494), with the read's best candidate equally right (0.973).
Does the shortfall follow the trained denoiser or the memory that feeds it?

Arms, in one process with the same panel, encodings and draws (common random numbers per batch, as reading 1):
- the 11-24 denoiser (20261124_learned_location/run/denoiser_2000.pt) or this one (run/denoiser_2000.pt);
- the 11-24 memory (its code at commit 9f70d3de, imports renamed, parts location_v2.pt = the ninth stage A, mode
  "full", the sense present, as its reading 1 ran) or this one (place.py), each with its own run's calibration;
- this denoiser on this memory, with no motion told (the motion input competing at inference?).
The 11-24 denoiser has no motion input (trained before it existed): its zero-initialised layer adds exactly zero.
The diagonal arms must reproduce the committed readings (+0.516 and +0.440 at 2-16): the harness check.
Readings per arm: reading 1's class-matched revisit-minus-first gains, first sightings, the identity swap, per read.

    MAMBA_DETERMINISTIC=1 LOC_DEVICE=cuda JAX_PLATFORMS=cpu PYTHONPATH=$PWD:<oldloc package dir> .venv/bin/python \
        artifacts/experiments/20261125_place_memory/swap_check.py [smoke]
"""
import importlib, json, os, sys, time

import numpy as np
import torch

W = importlib.import_module("artifacts.experiments.20261125_place_memory.world")
PL, LM, PR, S2, PM = W.PL, W.LM, W.PR, W.S2, W.PM
OW = importlib.import_module("oldloc.world")                         # the 11-24 memory at 9f70d3de
OLOC = OW.LOC
DEV, MAP, LANES, HERE = W.DEV, W.MAP, W.LANES, W.HERE
OLD_RUN = HERE.parent / "20261124_learned_location" / "run"
CKPT = {"old": OLD_RUN / "denoiser_2000.pt", "new": W.RUN / "denoiser_2000.pt"}
ARMS = [("old", "old", True), ("new", "new", True), ("old", "new", True), ("new", "old", True), ("new", "new", False)]
VARIANTS = ("correct", "empty", "wrong")


def main(smoke):
    t0 = time.time()
    model, cfg = S2.load(); S2.EV.guard()
    den = model.denoiser
    W.install(den)
    for prm in model.parameters():
        prm.requires_grad_(False)
    model.eval()
    states, keys = {}, {}
    for ck, path in CKPT.items():
        st = torch.load(path, map_location=DEV, weights_only=False)
        states[ck] = st
        miss, unexp = den.load_state_dict(st["read"], strict=False)
        keys[ck] = {"missing": sorted(miss), "unexpected": sorted(unexp)}
    print("state keys", json.dumps(keys), flush=True)
    assert all(k.startswith("mem_motion") for k in keys["old"]["missing"]) and not keys["new"]["missing"]
    assert not keys["old"]["unexpected"] and not keys["new"]["unexpected"]
    mems = {}
    parts_new = PL.load(); parts_new["calib"].load(states["new"]["calib"])
    mems["new"] = lambda ed, want, shifted: W.capture(parts_new, ed, want=want, shifted=shifted)[1]
    parts_old = OLOC.load(OLD_RUN / "location_v2.pt"); parts_old["calib"].load(states["old"]["calib"])
    mems["old"] = lambda ed, want, shifted: OW.capture(parts_old, ed, "full", None, want=want, shifted=shifted)[1]

    R = S2.load_readers(model, cfg)
    L, so, eps, rows, sub, enc = LM.panel(model, cfg, smoke)
    P = cfg["data"]["context_prefix"]
    rterr = {e: PM.real_terrain(R, enc[sub[e]]) for e in eps}
    new = {(e, t): LM.entering(L, so, e, t) for e, t in rows}
    motion_of = lambda e, t: (L["s_pos"][so[e] + t] - L["s_pos"][so[e] + t - 1]) if t > 0 else np.zeros(2)
    cur = {}

    def feat_of(v, e, t, drawn):
        f = cur[e]["feat"][t].to(DEV).float()
        if v == "correct" or not drawn:
            return f
        m = new[(e, t - 1)][:, None, None]
        if v == "empty":
            return torch.where(m, torch.zeros_like(f), f)
        return torch.where(m, cur[e]["wrong"][t].to(DEV).float(), f)

    name = lambda a: f"denoiser_{a[0]}/memory_{a[1]}" + ("" if a[2] else "/no_motion_told")
    drawn = {name(a): {v: {} for v in VARIANTS} for a in ARMS}
    donors = {m: {} for m in mems}; tops = {m: {} for m in mems}
    eps_r = [e for e in eps if any(r[0] == e for r in rows)]
    for k0 in range(0, len(eps_r), LANES):
        grp = eps_r[k0:k0 + LANES]
        ed = [W.episode_dict(L, so, e, enc[sub[e]]) for e in grp]
        want, shifted = [], []
        for e in grp:
            T = int(L["ep_T"][e]); ts_ = [t for ee, t in rows if ee == e]
            want.append({t + dt for t in ts_ for dt in range(-P, 2) if 0 <= t + dt <= T}); shifted.append({t + 1 for t in ts_})
        caps = {m: f(ed, want, shifted) for m, f in mems.items()}
        for m in mems:
            for e, c in zip(grp, caps[m]):
                for t, lg in c["donor"].items():
                    donors[m][(e, t)] = lg
                for t, lg in c["top"].items():
                    tops[m][(e, t)] = lg
        rows_g = [r for r in rows if r[0] in set(grp)]
        for a in ARMS:
            ck, mm, told = a
            den.load_state_dict(states[ck]["read"], strict=False)
            if ck == "old":                                             # its motion input: the zero-initialised layer
                torch.nn.init.zeros_(den.mem_motion[-1].weight); torch.nn.init.zeros_(den.mem_motion[-1].bias)
            cur.clear(); cur.update(dict(zip(grp, caps[mm])))
            if told:
                dr = W.one_step(model, cfg, R, enc, sub, rows_g, feat_of, motion_of, VARIANTS, seed=20261123 + 1009 * k0)
            else:
                den.motion_input = None
                dr = LM.one_step(model, cfg, R, enc, sub, rows_g, feat_of, VARIANTS, seed=20261123 + 1009 * k0)
            for v in VARIANTS:
                drawn[name(a)][v].update(dr[v])
        del caps
        torch.cuda.empty_cache()
        print("episodes", k0 + len(grp), "of", len(eps_r), round(time.time() - t0), flush=True)

    keys_ = W.cell_keys(L, so, rows, rterr)
    res = {"state_keys": keys, "arms": {}}
    for a in ARMS:
        zs = {v: PR.cells(L, so, rows, drawn[name(a)][v], rterr) for v in VARIANTS}
        out = {v: PM.summarise(zs[v], np.random.default_rng(0), reps=300 if smoke else 1000) for v in VARIANTS}
        c = zs["correct"]
        assert len(keys_) == len(c["agree"])
        m = a[1]
        wcls = np.full(len(keys_), -1); right_top = np.zeros(len(keys_), bool)
        for i, (e, t, kk) in enumerate(keys_):
            dn = donors[m].get((e, t))
            if dn is not None and bool(dn[2][kk]):
                fr, ce = int(dn[0][kk]), int(dn[1][kk])
                if ce < MAP:
                    wcls[i] = int(rterr[e][fr][ce // 9, ce % 9])
            tp = tops[m].get((e, t))
            if tp is not None and bool(tp[2][kk]) and int(tp[1][kk]) < MAP:
                right_top[i] = W.true_cell(L, so, e, int(tp[0][kk]), int(tp[1][kk])) == W.true_cell(L, so, e, t, kk)
        base = (c["context"] == "surprising") & (c["group"] != "first") & (wcls >= 0) & (wcls != c["cls"])
        takes = {v: float((zs[v]["drawn"][base] == wcls[base][:, None]).mean()) for v in VARIANTS}
        rev = (c["context"] == "surprising") & (c["group"] != "first")
        gain = zs["correct"]["agree"] - zs["empty"]["agree"]
        res["arms"][name(a)] = {
            "gain": {k: x for k, x in out["correct"]["matched_minus_first"].items()},
            "agreement": {k: x["mean"] for k, x in out["correct"]["agreement"].items()},
            "empty_gain": {k: x["mean"] for k, x in out["empty"]["matched_minus_first"].items()},
            "identity": {"cells": int(base.sum()), "takes_donor_class": takes, "wrong_minus_empty": takes["wrong"] - takes["empty"]},
            "per_read": {"best_candidate_is_the_cell_share": float(right_top[rev].mean()),
                         "gain_when_right": float(gain[rev & right_top].mean()), "gain_when_wrong": float(gain[rev & ~right_top].mean()),
                         "cells_wrong": int((rev & ~right_top).sum())}}
        g = res["arms"][name(a)]["gain"]
        print(name(a), json.dumps({k: round(g[k]["mean"], 3) for k in g if k.startswith("surprising")}),
              json.dumps(res["arms"][name(a)]["per_read"]), round(res["arms"][name(a)]["identity"]["wrong_minus_empty"], 3), flush=True)
    res["seconds"] = time.time() - t0
    (HERE / f"swap_check{'_smoke' if smoke else ''}.json").write_text(json.dumps(res, indent=1, default=float) + "\n")


if __name__ == "__main__":
    main(len(sys.argv) > 1 and sys.argv[1] == "smoke")
