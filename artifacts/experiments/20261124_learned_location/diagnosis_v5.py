"""Where the evidence mechanism loses recovery and precision (11-24; diagnosis, no change to the design).

The panel with the gates' events, the estimator as gated (full mode). At every drifted frame of each return window
(simulator positions scoring only):
- the verifier's best alignment: at the true place? admitted by the gate? the pose provisional (forward evidence)?
- for admitted forward measurements at the true offset: rejected by the motion-history check, a new hypothesis, an
  independent support, or consistent but not independent (the viewpoint or the stored view within a cell of the last
  support's); and whether any new measurement evicted a hypothesis at the true offset;
- every commit: landed or not, and whether its supporting views had been verified by the reverse path.

    LOC_PARTS=... LOC_DEVICE=cuda JAX_PLATFORMS=cpu .venv/bin/python -m artifacts.experiments.20261124_learned_location.diagnosis_v5 out.json
"""
import importlib, json, sys
from collections import Counter

import numpy as np
import torch

LOC = importlib.import_module("artifacts.experiments.20261124_learned_location.location")
BT = importlib.import_module("artifacts.experiments.20261124_learned_location.batch")
DEV, WIDTH = LOC.DEV, LOC.WIDTH


def main(out):
    parts = LOC.load()
    if parts.get("tau") is None:
        parts["tau"] = LOC.calibrate_tau(parts, LOC.train_data()[120:240], np.random.default_rng(20261126))
    tau = parts["tau"]
    panel = torch.load(LOC.LM.DATA / "tokens_panel.pt")
    frames, meas, commits = Counter(), Counter(), []
    order = sorted(range(len(panel)), key=lambda i: panel[i]["T"])
    for g0 in range(0, len(order), LOC.LANES):
        grp = [panel[i] for i in order[g0:g0 + LOC.LANES]]
        B, C = len(grp), max(e["T"] for e in grp) + 1
        XT = torch.zeros(B, C, 2, device=DEV); kind = torch.zeros(B, C, dtype=torch.long, device=DEV)
        masks = []
        for b, e in enumerate(grp):
            XT[b, :e["T"] + 1] = torch.cumsum(LOC.sensed(e), 0).to(DEV)
            evs, _ = LOC.return_events(e); m = np.zeros(e["T"] + 1, bool)
            for j, (a, L, s) in enumerate(evs):
                m[a:a + L] = True; kind[b, s:min(e["T"] + 1, s + 17)] = 1 if j == 0 else 2
            masks.append(m)
        bi = torch.arange(B, device=DEV)
        orig = BT.BatchMemory.forward

        def fwd(self, t, m, xb, bf, trl):
            d, V = xb - self.path, self.var_since
            true_off = XT[bi, t] - self.path
            win = (kind[bi, t] > 0) & ((self.X[bi, t] - XT[bi, t]).abs().amax(-1) > WIDTH)
            at = (d - true_off).abs().amax(-1) < WIDTH
            prior = d.abs().amax(-1) <= tau * (V + LOC.VAR_MATCH).sqrt()
            live = self.hn > 0
            cons = live & ((d[:, None] - self.hd).abs().amax(-1) <= WIDTH + tau * (V[:, None] - self.hV).clamp(min=0).sqrt())
            key = self.hn.float() * 1e7 + self.ht.float()
            j = torch.where(cons, key, torch.full_like(key, -float("inf"))).argmax(-1)
            r = torch.where(live, key, torch.full_like(key, -1.0)).argmin(-1)
            indep_v = (self.path - self.hx[bi, j]).abs().amax(-1) >= 1.0
            indep_s = (self.X[bi, bf] - self.hxf[bi, j]).abs().amax(-1) >= 1.0
            anyc = cons.any(-1)
            sel = m & win & at
            for name, c in (("at_truth_admitted", sel), ("prior_rejected", sel & ~prior), ("new_hypothesis", sel & prior & ~anyc),
                            ("independent_support", sel & prior & anyc & indep_v & indep_s),
                            ("repeat_same_viewpoint", sel & prior & anyc & ~indep_v), ("repeat_same_stored_view", sel & prior & anyc & indep_v & ~indep_s)):
                meas[name] += int(c.sum())
            true_r = live[bi, r] & ((self.hd[bi, r] - true_off).abs().amax(-1) < WIDTH)
            meas["evicted_a_true_hypothesis"] += int((m & win & prior & ~anyc & true_r).sum())
            return orig(self, t, m, xb, bf, trl)

        def post(mem, tt, active):
            t = int(tt[0])
            if getattr(mem, "last_ev", None) is None:
                return
            has, acc, adm, prov, xb, bfv = mem.last_ev
            win = active & (kind[:, t] > 0) & ((mem.X[:, t] - XT[:, t]).abs().amax(-1) > WIDTH)
            at = has & ((xb - XT[:, t]).abs().amax(-1) < WIDTH)
            for name, c in (("drifted_window_frames", win), ("best_at_truth", win & at), ("best_at_truth_admitted", win & at & adm),
                            ("best_at_truth_provisional", win & at & prov), ("best_at_truth_admitted_provisional", win & at & adm & prov)):
                frames[name] += int(c.sum())
            mem.last_ev = None
        BT.BatchMemory.forward = fwd
        mem, _ = BT.run_lanes(parts, grp, "full", masks, keep_log=True, post_hook=post, ref=True)
        BT.BatchMemory.forward = orig
        for b in range(B):
            for c in mem.commits[b]:
                k_, t, f, before, after, sups = c
                xt = XT[b, f].cpu()
                commits.append({"kind": k_, "landed": float((after - xt).abs().max()) < WIDTH,
                                "supports_reverse_verified": any(rv for _, _, rv in sups), "supports_rooted_in_a_commit": any(rt > 0 for _, rt, _ in sups),
                                "supports_stored_right": all(float((mem.X[b, sf] - XT[b, sf]).abs().max()) < WIDTH for sf, _, _ in sups) if sups else None})
        print("group", g0, flush=True)
    fw = [c for c in commits if c["kind"] == "forward"]
    wrong = [c for c in fw if not c["landed"]]
    res = {"tau": tau, "theta": parts["theta"], "frames": dict(frames), "forward_measurements_at_truth": dict(meas),
           "forward_commits": len(fw), "forward_landed": float(np.mean([c["landed"] for c in fw])) if fw else None,
           "reverse_commits": sum(c["kind"] == "reverse" for c in commits),
           "wrong_forward_commits": {"n": len(wrong), "supports_reverse_verified": float(np.mean([c["supports_reverse_verified"] for c in wrong])) if wrong else None,
                                     "supports_rooted_in_a_commit": float(np.mean([c["supports_rooted_in_a_commit"] for c in wrong])) if wrong else None},
           "right_forward_commits": {"n": len(fw) - len(wrong), "supports_reverse_verified": float(np.mean([c["supports_reverse_verified"] for c in fw if c["landed"]])) if len(fw) > len(wrong) else None,
                                     "supports_rooted_in_a_commit": float(np.mean([c["supports_rooted_in_a_commit"] for c in fw if c["landed"]])) if len(fw) > len(wrong) else None}}
    if wrong:
        res["wrong_forward_commits"]["all_supports_stored_right"] = float(np.mean([bool(c["supports_stored_right"]) for c in wrong]))
    rv = [c for c in commits if c["kind"] == "reverse"]
    res["reverse_landed"] = float(np.mean([c["landed"] for c in rv])) if rv else None
    print(json.dumps(res, indent=1))
    (LOC.HERE / out).write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main(sys.argv[1])
