"""Why the amended recognition accepted nothing (stage A v2's gates, 11-24; diagnosis, no change to the design).

Panel episodes with the gates' events, run with corrections off (the verifier's choices unchanged by earlier
corrections), at every frame of each drifted return's window [return, return + 16] while the code is drifted.
Simulator positions score only. With "first", only each episode's first return is scored: with corrections off, every
outage leaves its drift in all later stored positions, so after the first return an old view's correct alignment
places the agent in the map's drifted frame, not at the simulator's position.
- Was the true place among the alignments scored? What won: the true place, the current (drifted) estimate, or a third
  place? Was the winner's stored view written before the outage began, or during or after it (sharing its drift)?
- The best true alignment's score against the winner's; its overlap; the stored views' ages and lighting gaps.
- The final gate's acceptance against the threshold: precision and count of large proposals accepted at each
  threshold (the operating point the training rule could not find).

    LOC_DEVICE=cuda JAX_PLATFORMS=cpu .venv/bin/python -m artifacts.experiments.20261124_learned_location.diagnosis_v2 [n_eps]
"""
import importlib, json, sys

import numpy as np
import torch

LOC = importlib.import_module("artifacts.experiments.20261124_learned_location.location")
BT = importlib.import_module("artifacts.experiments.20261124_learned_location.batch")
DEV, WIDTH = LOC.DEV, LOC.WIDTH
FIRST_ONLY = False          # first_only: score only each episode's first return, while the stored map is still exact


def main(n_eps=120):
    parts = LOC.load()
    panel = torch.load(LOC.LM.DATA / "tokens_panel.pt")[:n_eps]
    rows = []
    order = sorted(range(len(panel)), key=lambda i: panel[i]["T"])
    for g0 in range(0, len(order), LOC.LANES):
        idx = order[g0:g0 + LOC.LANES]
        grp = [panel[i] for i in idx]
        B, C = len(grp), max(e["T"] for e in grp) + 1
        XT = torch.zeros(B, C, 2, device=DEV)
        start = torch.full((B, C), -1, dtype=torch.long, device=DEV)    # the outage start for frames in a return window
        masks = []
        for b, e in enumerate(grp):
            XT[b, :e["T"] + 1] = torch.cumsum(LOC.sensed(e), 0).to(DEV)
            evs, _ = LOC.return_events(e)
            m = np.zeros(e["T"] + 1, bool)
            for j, (a, L, s) in enumerate(evs):
                m[a:a + L] = True
                if j == 0 or not FIRST_ONLY:
                    start[b, s:min(e["T"] + 1, s + 17)] = a
            masks.append(m)
        light = torch.zeros(B, C, device=DEV)
        for b, e in enumerate(grp):
            light[b, :e["T"] + 1] = e["light"].to(DEV)
        bi = torch.arange(B, device=DEV)

        def post(mem, tt, active):
            t = int(tt[0])
            if mem.last is None:
                return
            xf, ov, xb, has, sc, fr, f = mem.last["learned"]
            xt, x_now = XT[:, t], mem.X[bi, tt]
            drifted = (x_now - xt).abs().amax(-1) > WIDTH
            sel = active & has & (start[:, t] >= 0) & drifted
            if not bool(sel.any()):
                return
            at = ((xf - xt[:, None]).abs().amax(-1) < WIDTH) & (ov > 0)
            lg = sc.masked_fill(ov == 0, -float("inf"))
            bw = lg.argmax(-1)
            bt = lg.masked_fill(~at, -float("inf")).argmax(-1)
            acc = parts["gate"](f, mem.light[bi, tt])
            for b in torch.nonzero(sel)[:, 0].tolist():
                a = int(start[b, t])
                wf, tf = int(fr[b, bw[b]]), int(fr[b, bt[b]])
                rows.append({"t": t, "proposed": bool(at[b].any()), "won_true": bool(at[b, bw[b]]),
                             "won_current": float((xb[b] - x_now[b]).abs().max()) < WIDTH,
                             "winner_view_before_outage": wf < a, "winner_age": t - wf,
                             "winner_light_gap": float((light[b, t] - light[b, wf]).abs()),
                             "winner_score": float(lg[b, bw[b]]), "winner_overlap": float(ov[b, bw[b]]),
                             "true_score": float(lg[b, bt[b]]) if bool(at[b].any()) else None,
                             "true_overlap": float(ov[b, bt[b]]) if bool(at[b].any()) else None,
                             "true_view_before_outage": (tf < a) if bool(at[b].any()) else None,
                             "true_light_gap": float((light[b, t] - light[b, tf]).abs()) if bool(at[b].any()) else None,
                             "drift": float((x_now[b] - xt[b]).abs().max()), "accept": float(acc[b]),
                             "big": float((xb[b] - x_now[b]).abs().max()) > WIDTH,
                             "right_place": float((xb[b] - xt[b]).abs().max()) < WIDTH})
        BT.run_lanes(parts, grp, "full", masks, post_hook=post, gate=False, ref=True)
        print("group", g0, "rows", len(rows), flush=True)
    A = lambda k, rr=None: np.array([r[k] for r in (rr if rr is not None else rows)], float)
    prop = [r for r in rows if r["proposed"]]
    res = {"episodes": n_eps, "drifted_window_frames": len(rows), "true_proposed": float(A("proposed").mean()),
           "given_proposed": {"won_true": float(A("won_true", prop).mean()), "won_current_estimate": float(A("won_current", prop).mean()),
                              "won_third_place": float(np.mean([not r["won_true"] and not r["won_current"] for r in prop])),
                              "winner_view_before_outage": float(A("winner_view_before_outage", prop).mean()),
                              "true_view_before_outage": float(np.mean([r["true_view_before_outage"] for r in prop])),
                              "score_gap_winner_minus_true_median": float(np.median(A("winner_score", prop) - A("true_score", prop))),
                              "true_overlap_median": float(np.median(A("true_overlap", prop))), "winner_overlap_median": float(np.median(A("winner_overlap", prop))),
                              "winner_age_median": float(np.median(A("winner_age", prop))),
                              "winner_light_gap_median": float(np.median(A("winner_light_gap", prop))), "true_light_gap_median": float(np.median(A("true_light_gap", prop)))},
           "lost_to_current": {}, "gate_curve_big_proposals": {}}
    cur = [r for r in prop if r["won_current"]]
    if cur:
        res["lost_to_current"] = {"n": len(cur), "winner_view_before_outage": float(A("winner_view_before_outage", cur).mean()),
                                  "score_gap_median": float(np.median(A("winner_score", cur) - A("true_score", cur)))}
    big = [r for r in rows if r["big"]]
    for th in (0.5, 0.6, 0.7, 0.79, 0.9, 0.95, 0.99):
        acc = [r for r in big if r["accept"] > th]
        res["gate_curve_big_proposals"][str(th)] = {"accepted": len(acc), "right_place": float(np.mean([r["right_place"] for r in acc])) if acc else None}
    res["big_proposals"] = len(big); res["big_right_place_share"] = float(np.mean([r["right_place"] for r in big])) if big else None
    print(json.dumps(res, indent=1))
    (LOC.HERE / ("diagnosis_v2_first.json" if FIRST_ONLY else "diagnosis_v2.json")).write_text(json.dumps({"summary": res, "rows": rows}, indent=1) + "\n")


if __name__ == "__main__":
    FIRST_ONLY = "first" in sys.argv[1:]
    main(*(int(x) for x in sys.argv[1:] if x != "first"))
