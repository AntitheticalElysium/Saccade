"""Why did the fast copy fail? (the user, 11-26: understand before discarding fast weights). Sun et al. (2020) state the
condition for a test-time step on one loss to help another: their gradients must be correlated. Here the inner loss
and the target are the world's own loss, so the question is which loss's gradient points where.

On P1.5 and the rule-change panel's episodes (rule B: water gives +2; rule A: the stored game), at every drink event k:
- g_ev(k): the gradient of the drink cell's loss on the drink frame (the event's own error);
- g_blk(k): the gradient of the 8-frame block's loss on all cells (the step the fast copy took);
- all with evidence.frame_losses (4 noise draws).

**Read per parameter group** (the denoiser's input layers, each block, the output head):
1. **Transfer:** cos(g_ev(k), g_ev(k+1)). Does learning from one drink's error move the next drink?
2. **Drowning:** cos(g_blk(k), g_ev(k+1)) (Sun et al.'s condition for the step actually taken), and the drink cell's share
   of the block gradient's norm.
3. **Noise:** cos(g_blk(b), g_blk(b+1)) over consecutive blocks.

**An oracle-focused step.** One normalised step along g_ev(k) alone, the event-focused plasticity an ideal modulator
would choose, at three sizes. Measured afterwards on the next drink frame k+1:
- the change in the drink cell's loss;
- the change on the other cells of that block (collateral);
- the change in the +2 share of 8 draws.

    MAMBA_DETERMINISTIC=1 JAX_PLATFORMS=cpu PYTHONPATH=$PWD .venv/bin/python -m \
        artifacts.experiments.20261126_surprise_evidence.gradient_alignment [episodes]
"""
import os
os.environ.setdefault("JAX_PLATFORMS", "cpu")
import importlib, json, sys, time
from pathlib import Path

import numpy as np
import torch

EV = importlib.import_module("artifacts.experiments.20261126_surprise_evidence.evidence")
FC, AI, C4, C5, S2, S = EV.FC, EV.AI, EV.C4, EV.C5, EV.S2, EV.S
HERE, DEV, P = EV.HERE, EV.DEV, EV.P
STEPS = (1e-4, 1e-3, 1e-2)                 # the oracle step's size, as a fraction of the weights' norm per group
DRINK_CELL = 65


def groups(den):
    """Parameter groups: the input side (embeddings, input projections, conditioning), each block, the output head."""
    g = {}
    for n, prm in den.named_parameters():
        if n.startswith("blocks."):
            key = "block" + n.split(".")[1]
        elif n.startswith(("out", "final")):
            key = "head"
        else:
            key = "input"
        g.setdefault(key, []).append((n, prm))
    return g


def grad_of(den, loss):
    den.zero_grad(set_to_none=True)
    loss.backward()
    return {n: (p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p)) for n, p in den.named_parameters()}


def block_grad(den, cfg, st, e, ts, seed):
    """The block loss's gradient (all cells, 4 noise draws accumulated one at a time, for GPU memory) and its mean
    per-frame loss."""
    den.zero_grad(set_to_none=True)
    tot = 0.0
    for r in range(4):
        lb = EV.frame_losses(den, cfg, st, e, ts, seed * 4 + r, NOISE=1)
        (lb.sum(-1).mean() / (81 * 16 + 8) / 4).backward()
        tot += float(lb.sum(-1).mean().detach()) / 4
    return {n: (p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p)) for n, p in den.named_parameters()}, tot


def cos_by_group(a, b, G):
    out = {}
    for k, items in list(G.items()) + [("all", [x for v in G.values() for x in v])]:
        dot = sum(float((a[n] * b[n]).sum()) for n, _ in items)
        na = sum(float((a[n] ** 2).sum()) for n, _ in items) ** 0.5
        nb = sum(float((b[n] ** 2).sum()) for n, _ in items) ** 0.5
        out[k] = dot / (na * nb + 1e-30)
    return out


def main(n_eps=20):
    model, cfg = AI.load(C5.CK); model.requires_grad_(False).eval()
    EV._MEM["model"] = model
    R = S2.load_readers(model, cfg)
    den = model.denoiser
    for prm in den.parameters():
        prm.requires_grad_(True)
    G = groups(den)
    start = {k: v.clone() for k, v in den.state_dict().items()}
    L = dict(np.load(S.LABELS / "s0_dev_labels.npz"))
    so = np.r_[0, np.cumsum(L["ep_T"] + 1)]
    dl = S.episodes(L)
    rises = [int((np.diff(L["s_body"][so[e]:so[e + 1], FC.DRINK].astype(int)) > 0).sum()) for e in range(len(dl))]
    eps = [e for e in range(len(dl)) if rises[e] >= 3][:n_eps]
    rec = []
    t0 = time.time()
    for ne, e in enumerate(eps):
        ep = dl[e]
        for rule, extra in (("A", 0), ("B", 1)):
            frames, drink, rew, term, acts = FC.replay(ep.shard, ep.slot, extra)
            units, ups = EV.drink_events(drink, rule)
            st = FC.episode_state(model, cfg, frames, rew, term, acts, e)
            T = len(frames) - 1
            den.load_state_dict(start)
            prev = None                                                  # only consecutive events are kept (GPU memory)
            for k, t in enumerate(units):
                seed = 1_000_003 * (e + 1) + 7919 * t
                lev = EV.frame_losses(den, cfg, st, e, [t], seed, NOISE=4)                     # [1, 82]
                l_ev = float(lev[0, DRINK_CELL].detach())
                gev = grad_of(den, lev[0, DRINK_CELL])
                a = P + ((t - P) // EV.BLOCK) * EV.BLOCK
                ts = list(range(a, min(a + EV.BLOCK, T + 1)))
                gblk, lbm = block_grad(den, cfg, st, e, ts, seed + 1)
                share = l_ev / (lbm + 1e-12)
                ts2 = list(range(a + EV.BLOCK, min(a + 2 * EV.BLOCK, T + 1)))
                c_noise = None
                if ts2:                                                  # do consecutive blocks' gradients agree?
                    gblk2, _ = block_grad(den, cfg, st, e, ts2, seed + 2)
                    c_noise = cos_by_group(gblk, gblk2, G)
                    del gblk2
                if prev is not None:
                    tp, gevp, l_evp, gblkp, sharep, c_noisep = prev
                    row = {"e": e, "rule": rule, "t": tp, "t_next": t, "inc": int(drink[tp] - drink[tp - 1]),
                           "inc_next": int(drink[t] - drink[t - 1]), "drink_loss": l_evp, "drink_loss_next": l_ev,
                           "drink_share_of_block_loss": sharep,
                           "transfer_cos": cos_by_group(gevp, gev, G), "block_to_next_event_cos": cos_by_group(gblkp, gev, G),
                           "block_to_block_cos": c_noisep}
                    steps = {}                                           # the oracle-focused step along g_ev(previous event) alone
                    with torch.no_grad():
                        sn, sb_ = 1_000_003 * (e + 1) + 7919 * t + 5, 1_000_003 * (e + 1) + 7919 * t + 6
                        base_next = EV.frame_losses(den, cfg, st, e, [t], sn, NOISE=4)[0]
                        tsn = [x for x in ts if x != t]
                        base_blk = EV.frame_losses(den, cfg, st, e, tsn, sb_, NOISE=4) if tsn else None
                        for sz in STEPS:
                            for gk, items in G.items():
                                wn = sum(float((q ** 2).sum()) for _, q in items) ** 0.5
                                gn = sum(float((gevp[n] ** 2).sum()) for n, _ in items) ** 0.5
                                for n, q in items:
                                    q.sub_(sz * wn / (gn + 1e-30) * gevp[n])
                            nxt = EV.frame_losses(den, cfg, st, e, [t], sn, NOISE=4)[0]
                            blk = EV.frame_losses(den, cfg, st, e, tsn, sb_, NOISE=4) if tsn else None
                            drawn = np.stack([FC.drink_digit(R, *C4.samples(model, cfg, st, e, [t], dr)) for dr in range(FC.DRAWS)], 1)[0]
                            steps[str(sz)] = {"next_drink_loss_change": float(nxt[DRINK_CELL] - base_next[DRINK_CELL]),
                                              "next_other_cells_change": float((nxt[:81].sum() - nxt[DRINK_CELL]) - (base_next[:81].sum() - base_next[DRINK_CELL])) / 80,
                                              "next_block_cells_change": float((blk[:, :81] - base_blk[:, :81]).mean()) if blk is not None else None,
                                              "next_increments_drawn": [int(x) - int(drink[t - 1]) for x in drawn]}
                            den.load_state_dict(start)
                    row["oracle_step"] = steps
                    rec.append(row)
                    del gevp, gblkp
                prev = (t, gev, l_ev, gblk, share, c_noise)
            del prev
            torch.cuda.empty_cache()
        print(ne, e, f"{(time.time() - t0) / (ne + 1):.1f} s/episode", flush=True)
    (HERE / "gradient_alignment_units.json").write_text(json.dumps(rec) + "\n")
    summarise(rec)


def summarise(rec):
    out = {}
    for rule in ("A", "B"):
        r = [x for x in rec if x["rule"] == rule]
        if not r:
            continue
        keys = list(r[0]["transfer_cos"])
        med = lambda f: {k: float(np.median([f(x)[k] for x in r if f(x) is not None])) for k in keys}
        o = {"pairs": len(r), "transfer_cos_median": med(lambda x: x["transfer_cos"]),
             "block_to_next_event_cos_median": med(lambda x: x["block_to_next_event_cos"]),
             "block_to_block_cos_median": med(lambda x: x["block_to_block_cos"]),
             "drink_share_of_block_loss_median": float(np.median([x["drink_share_of_block_loss"] for x in r])),
             "transfer_cos_positive_share": float(np.mean([x["transfer_cos"]["all"] > 0 for x in r]))}
        for sz in r[0]["oracle_step"]:
            o[f"oracle_step_{sz}"] = {
                "next_drink_loss_change_median": float(np.median([x["oracle_step"][sz]["next_drink_loss_change"] for x in r])),
                "next_drink_loss_falls_share": float(np.mean([x["oracle_step"][sz]["next_drink_loss_change"] < 0 for x in r])),
                "next_other_cells_change_median": float(np.median([x["oracle_step"][sz]["next_other_cells_change"] for x in r])),
                "next_block_cells_change_median": float(np.median([x["oracle_step"][sz]["next_block_cells_change"] for x in r if x["oracle_step"][sz]["next_block_cells_change"] is not None])),
                "next_true_increment_drawn_share": float(np.mean([np.mean(np.array(x["oracle_step"][sz]["next_increments_drawn"]) == x["inc_next"]) for x in r]))}
        slow = {(x["e"], r_, u["t"]): (u["drawn"], u["prev"]) for x in json.loads((FC.HERE / "fast_channel_units.json").read_text())
                for r_ in ("A", "B") for u in x.get(r_, [])}
        sh = [np.mean(np.array(slow[(x["e"], rule, x["t_next"])][0]) - slow[(x["e"], rule, x["t_next"])][1] == x["inc_next"])
              for x in r if (x["e"], rule, x["t_next"]) in slow]
        o["no_step_true_increment_drawn_share"] = float(np.mean(sh)) if sh else None   # the slow world's own draws, same seeds
        out[rule] = o
    (HERE / "gradient_alignment.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 20)
