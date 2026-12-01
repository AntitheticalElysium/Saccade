"""The noise ceiling for gradient_alignment.py (the user, 11-26: run it). The question: is the near-zero transfer between
consecutive drinks' error gradients (cos 0.027 under rule B) because the drinks' gradients really differ, or because a
4-draw estimate of the diffusion loss's gradient is too noisy to agree even with itself?

- **Claim:** occurrences of the same changed event have instance-specific gradients.
- **Competing explanation:** gradient noise.
- **Separating measurement:** at each drink event k, two independent 4-draw estimates of the same gradient, g1(k) and
  g2(k), giving the self-agreement cos(g1(k), g2(k)).

If the self-agreement is high, the transfer is genuinely low. If it is about as low as the transfer, the transfer was
noise-bound. The attenuation-corrected transfer is cos(g1(k), g2(k+1)) / sqrt(self(k) self(k+1)) (Spearman's correction
for an unreliable measure).

Same episodes, seeds and estimator as gradient_alignment.py: g1 reproduces its g_ev, and g2 uses new seeds.

    MAMBA_DETERMINISTIC=1 JAX_PLATFORMS=cpu PYTHONPATH=$PWD .venv/bin/python -m \
        artifacts.experiments.20261126_surprise_evidence.gradient_noise_ceiling [episodes]
"""
import os
os.environ.setdefault("JAX_PLATFORMS", "cpu")
import importlib, json, sys, time

import numpy as np
import torch

GA = importlib.import_module("artifacts.experiments.20261126_surprise_evidence.gradient_alignment")
EV, FC, AI, C5, S = GA.EV, GA.FC, GA.AI, GA.C5, GA.S
HERE, DRINK_CELL = GA.HERE, GA.DRINK_CELL


def main(n_eps=20):
    model, cfg = AI.load(C5.CK); model.requires_grad_(False).eval()
    EV._MEM["model"] = model
    den = model.denoiser
    for prm in den.parameters():
        prm.requires_grad_(True)
    G = GA.groups(den)
    L = dict(np.load(S.LABELS / "s0_dev_labels.npz"))
    so = np.r_[0, np.cumsum(L["ep_T"] + 1)]
    dl = S.episodes(L)
    rises = [int((np.diff(L["s_body"][so[e]:so[e + 1], FC.DRINK].astype(int)) > 0).sum()) for e in range(len(dl))]
    eps = [e for e in range(len(dl)) if rises[e] >= 3][:n_eps]
    rec, t0 = [], time.time()
    for ne, e in enumerate(eps):
        ep = dl[e]
        for rule, extra in (("A", 0), ("B", 1)):
            frames, drink, rew, term, acts = FC.replay(ep.shard, ep.slot, extra)
            units, _ = EV.drink_events(drink, rule)
            st = FC.episode_state(model, cfg, frames, rew, term, acts, e)
            prev = None
            for t in units:
                seed = 1_000_003 * (e + 1) + 7919 * t                    # gradient_alignment's g_ev seed
                g = []
                for s_ in (seed, seed + 104_729):                        # the second: independent draws
                    lev = EV.frame_losses(den, cfg, st, e, [t], s_, NOISE=4)
                    g.append(GA.grad_of(den, lev[0, DRINK_CELL]))
                self_cos = GA.cos_by_group(g[0], g[1], G)
                if prev is not None:
                    tp, gp, selfp = prev
                    rec.append({"e": e, "rule": rule, "t": tp, "t_next": t, "inc": int(drink[tp] - drink[tp - 1]),
                                "inc_next": int(drink[t] - drink[t - 1]), "self_cos": selfp, "self_cos_next": self_cos,
                                "transfer_cos_same_set": GA.cos_by_group(gp[0], g[0], G),
                                "transfer_cos_cross_set": GA.cos_by_group(gp[0], g[1], G)})
                prev = (t, g, self_cos)
            del prev
            torch.cuda.empty_cache()
        print(ne, e, f"{(time.time() - t0) / (ne + 1):.1f} s/episode", flush=True)
    (HERE / "gradient_noise_ceiling_units.json").write_text(json.dumps(rec) + "\n")
    out = {}
    for rule in ("A", "B"):
        r = [x for x in rec if x["rule"] == rule]
        keys = list(r[0]["self_cos"])
        o = {"pairs": len(r)}
        for k in keys:
            self_ = np.array([x["self_cos"][k] for x in r]); tr = np.array([x["transfer_cos_cross_set"][k] for x in r])
            rel = np.sqrt(np.clip(self_ * np.array([x["self_cos_next"][k] for x in r]), 1e-12, None))
            o[k] = {"self_cos_median": float(np.median(self_)), "transfer_cos_cross_set_median": float(np.median(tr)),
                    "transfer_cos_same_set_median": float(np.median([x["transfer_cos_same_set"][k] for x in r])),
                    "corrected_transfer_median": float(np.median(tr / rel)),
                    "corrected_transfer_of_medians": float(np.median(tr) / max(np.median(self_), 1e-12))}
        out[rule] = o
    (HERE / "gradient_noise_ceiling.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({r: {k: (round(v["self_cos_median"], 3), round(v["transfer_cos_cross_set_median"], 3), round(v["corrected_transfer_of_medians"], 3))
                          for k, v in o.items() if k != "pairs"} for r, o in out.items()}, indent=1))


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 20)
