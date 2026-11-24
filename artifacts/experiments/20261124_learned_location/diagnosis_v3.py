"""Where the third stage A's wrong corrections come from (11-24; diagnosis, no change to the design).

The panel with the gates' events, the estimator as gated (full mode, gate on). For every accepted correction:
- relative: did the alignment equal the true displacement between the two views (the gate's label)?
- absolute: did the corrected place agree with the simulator's?
- the matched view's own stored position before the step: right or wrong, and how it became an anchor (written while
  anchored, or re-anchored by an earlier accepted correction and its repair);
- first return, later return, or outside any return window; day or dark; the gain and the error left after the step;
- for the provisional views each accepted correction repairs: their error after repair against their bridge variance
  (a random walk pinned at both ends: V_τ (V_t - V_τ) / V_t, with V the accumulated motion variance).
Simulator positions score only.

    LOC_DEVICE=cuda JAX_PLATFORMS=cpu .venv/bin/python -m artifacts.experiments.20261124_learned_location.diagnosis_v3
"""
import importlib, json, os

import numpy as np
import torch

LOC = importlib.import_module("artifacts.experiments.20261124_learned_location.location")
BT = importlib.import_module("artifacts.experiments.20261124_learned_location.batch")
DEV, WIDTH = LOC.DEV, LOC.WIDTH


def main():
    parts = LOC.load()
    panel = torch.load(LOC.LM.DATA / "tokens_panel.pt")
    rows, repaired = [], []
    order = sorted(range(len(panel)), key=lambda i: panel[i]["T"])
    for g0 in range(0, len(order), LOC.LANES):
        idx = order[g0:g0 + LOC.LANES]
        grp = [panel[i] for i in idx]
        B, C = len(grp), max(e["T"] for e in grp) + 1
        XT = torch.zeros(B, C, 2, device=DEV); light = torch.zeros(B, C, device=DEV)
        kind = torch.zeros(B, C, dtype=torch.long, device=DEV)          # 0 outside, 1 first return window, 2 later
        masks = []
        for b, e in enumerate(grp):
            XT[b, :e["T"] + 1] = torch.cumsum(LOC.sensed(e), 0).to(DEV); light[b, :e["T"] + 1] = e["light"].to(DEV)
            evs, _ = LOC.return_events(e)
            m = np.zeros(e["T"] + 1, bool)
            for j, (a, L, s) in enumerate(evs):
                m[a:a + L] = True
                kind[b, a:min(e["T"] + 1, s + 17)] = 1 if j == 0 else 2
            masks.append(m)
        bi = torch.arange(B, device=DEV)
        st = {"Xprev": None, "anch_prev": None, "x": None, "reanch": torch.zeros(B, C, dtype=torch.bool, device=DEV)}

        def pre(mem, tt, x, active):
            st["Xprev"] = mem.X.clone(); st["anch_prev"] = mem.anch.clone(); st["x"] = x.clone(); st["anchor"] = mem.anchor.clone()

        def post(mem, tt, active):
            t = int(tt[0])
            acc = active & (mem.anchor == tt) & (tt > 0)                 # a correction was accepted at this step
            new = mem.anch & ~st["anch_prev"]
            new[:, t] = acc
            st["reanch"] |= new & acc[:, None]
            for b in torch.nonzero(acc)[:, 0].tolist():                  # the repaired stretch: error against its bridge variance
                a0 = int(st["anchor"][b])
                if t - a0 > 1:
                    V = torch.cumsum(mem.var[b, a0 + 1:t + 1], 0)
                    bridge = (V[:-1] * (V[-1] - V[:-1]) / V[-1].clamp(min=1e-12)).cpu()
                    err = (mem.X[b, a0 + 1:t] - XT[b, a0 + 1:t]).abs().amax(-1).cpu()
                    was_prov = (~st["anch_prev"][b, a0 + 1:t]).cpu()
                    repaired.extend(zip(bridge[was_prov].tolist(), err[was_prov].tolist()))
                tl, f, dl, ac, ok, gn, bf, bd = mem.log[b][-1]
                assert ok and tl == t
                xt = XT[b, t].cpu(); xp = st["x"][b].cpu()                   # x before correction (the step's input)
                rows.append({"t": t, "kind": int(kind[b, t]), "dark": bool(light[b, t] < 0.5),
                             "relative_right": float((bd - (xt - XT[b, bf].cpu())).abs().max()) < WIDTH,
                             "absolute_right": float((xp + dl - xt).abs().max()) < WIDTH,
                             "toward": float((xp + gn * dl - xt).norm()) < float((xp - xt).norm()),
                             "view_stored_right": float((st["Xprev"][b, bf] - XT[b, bf]).abs().max()) < WIDTH,
                             "view_reanchored": bool(st["reanch"][b, bf]), "view_age": t - bf,
                             "light_gap": float((light[b, t] - light[b, bf]).abs()), "gain": gn,
                             "accept": ac, "error_before": float((xp - xt).abs().max()), "error_before_sq": float(((xp - xt) ** 2).sum()),
                             "var_path": gn * LOC.VAR_MATCH / max(1 - gn, 1e-9),
                             "error_after": float((mem.X[b, t].cpu() - xt).abs().max()), "delta": float(dl.abs().max())})
        BT.run_lanes(parts, grp, "full", masks, hook=pre, keep_log=True, post_hook=post)
        print("group", g0, "accepted", len(rows), flush=True)
    A = lambda k, rr: np.array([r[k] for r in rr], float)
    def summ(rr):
        if not rr:
            return {"n": 0}
        out = {"n": len(rr), "relative_right": float(A("relative_right", rr).mean()), "absolute_right": float(A("absolute_right", rr).mean()),
               "toward": float(A("toward", rr).mean()), "view_stored_right": float(A("view_stored_right", rr).mean()),
               "view_reanchored": float(A("view_reanchored", rr).mean()), "gain_median": float(np.median(A("gain", rr))),
               "error_after_median": float(np.median(A("error_after", rr))), "big_share": float((A("delta", rr) > WIDTH).mean())}
        bigr = [r for r in rr if r["delta"] > WIDTH and r["relative_right"] and r["view_stored_right"]]
        if bigr:
            out["big_right_matches_to_right_views"] = {"n": len(bigr), "error_before_median": float(np.median(A("error_before", bigr))),
                                                        "error_after_median": float(np.median(A("error_after", bigr))),
                                                        "recovered_share": float((A("error_after", bigr) < WIDTH).mean()),
                                                        "gain_median": float(np.median(A("gain", bigr))),
                                                        "squared_error_over_path_variance_median": float(np.median(A("error_before_sq", bigr) / np.maximum(A("var_path", bigr), 1e-9)))}
        wrong = [r for r in rr if not r["absolute_right"]]
        if wrong:
            out["absolute_wrong"] = {"n": len(wrong), "relative_right_but_view_wrong": float(np.mean([r["relative_right"] and not r["view_stored_right"] for r in wrong])),
                                     "relative_wrong": float(np.mean([not r["relative_right"] for r in wrong])),
                                     "relative_right_view_right": float(np.mean([r["relative_right"] and r["view_stored_right"] for r in wrong]))}
        return out
    res = {"all": summ(rows), "first_return_windows": summ([r for r in rows if r["kind"] == 1]),
           "later_return_windows": summ([r for r in rows if r["kind"] == 2]), "outside_windows": summ([r for r in rows if r["kind"] == 0]),
           "day": summ([r for r in rows if not r["dark"]]), "dark": summ([r for r in rows if r["dark"]]),
           "views_written_anchored": summ([r for r in rows if not r["view_reanchored"]]), "views_reanchored": summ([r for r in rows if r["view_reanchored"]])}
    rp = np.array(repaired) if repaired else np.zeros((0, 2))
    res["repaired_provisional_views"] = {"n": len(rp), "by_bridge_variance": {
        lab: {"n": int(m.sum()), "stored_right_share": float((rp[m, 1] < WIDTH).mean()) if m.any() else None,
              "error_median": float(np.median(rp[m, 1])) if m.any() else None}
        for lab, m in (("<= var_match", rp[:, 0] <= LOC.VAR_MATCH), ("var_match-0.25", (rp[:, 0] > LOC.VAR_MATCH) & (rp[:, 0] <= 0.25)),
                       ("0.25-1", (rp[:, 0] > 0.25) & (rp[:, 0] <= 1)), ("> 1", rp[:, 0] > 1))}}
    print(json.dumps(res, indent=1))
    (LOC.HERE / os.environ.get("DIAG_OUT", "diagnosis_v3.json")).write_text(json.dumps({"summary": res, "rows": rows}, indent=1) + "\n")


if __name__ == "__main__":
    main()
