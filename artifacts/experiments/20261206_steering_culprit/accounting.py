"""The steering decision's share of the world's training signal (as the 10-29 Craftax accounting, m0 P1 H): v2's real
G1 (saccade's p1_losses, shortcut levels drawn as in training, flow rows) on TRAIN windows, per periphery cell, split
into Pac-Man's cells (the cells his position at t-1 and t falls in, corpus positions) and the rest; at decision frames
(key perpendicular to his motion, as info_probe) and at all play frames. Then the gradient of each part into the
denoiser: norms and cosine to the total. Checkpoints 2, 5, 10.
PYTHONPATH=. MAMBA_DETERMINISTIC=1 .venv/bin/python -m artifacts.experiments.20261206_steering_culprit.accounting"""
import json
from pathlib import Path

import numpy as np
import torch

from saccade import data as D, model as M, train as T

HERE = Path(__file__).resolve().parent
RUN = HERE.parent / "20261204_ap1_pacman_v2" / "run" / "world"
DEV = torch.device("cuda")
DIRS = np.array([[0, -1], [-1, 0], [0, 1], [1, 0]], float)
CAPTURE = {}
NATIVE = M.shortcut_loss


def capture(den, x0, prev_action, memory, fix, episode, valid, sc, bootstrap, start, levels=None, noise=None, place=None):
    """M.shortcut_loss's flow term per periphery cell (ramp-weighted squared x-space error), kept for the accounting."""
    k = sc["k_max"]
    B, Tn = x0[0].shape[:2]
    levels = levels or [M.shortcut_levels((B, Tn), k, torch.zeros(B, dtype=torch.bool, device=x0[0].device), x0[0].device) for _ in range(2)]
    noise = noise or tuple(torch.randn_like(t) for t in x0)
    tau = [s.float() / k for s in M._parts(tuple(l[0] for l in levels))]
    code = lambda s_, e_: tuple(M.shortcut_code(a, b, k) for a, b in zip(s_, e_))
    zt = tuple((1 - M._bcast(t, x)) * n + M._bcast(t, x) * x for x, n, t in zip(x0, noise, tau))
    w = [sc["ramp"][0] * t + sc["ramp"][1] for t in tau]
    out = den(zt, code(*zip(*levels)), prev_action, memory, fix, episode, valid)
    n_scalars = sum(t[0, 0].numel() for t in x0)
    per = [M._bcast(wt, x) * (o.float() - x) ** 2 for o, x, wt in zip(out, x0, w)]
    CAPTURE["cells"] = per[0].sum(-1) / n_scalars                         # [B, T, 81]: each cell's part of the frame loss
    CAPTURE["frame"] = sum(e.flatten(2).sum(-1) for e in per) / n_scalars  # [B, T]
    return CAPTURE["frame"]


def windows(n, length, rng):
    eps = D.load_split({"data": {"corpus": "artifacts/pacman_v2", "monitor_fraction": .05}})["train"]
    p = np.load(HERE.parent / "20261204_pacman_corpus_v2" / "run" / "positions_v2.npz")
    off = np.r_[0, np.cumsum(p["lengths"])]
    kix = {str(k): i for i, k in enumerate(p["keys"])}
    out = []
    while len(out) < n:
        e = int(rng.integers(len(eps)))
        if eps[e].T < length + 8:
            continue
        a = int(rng.integers(0, eps[e].T - length))
        f = D.episode_fields(eps[e])
        out.append((e, a, p["pos"][off[kix[eps[e].key]]:][:eps[e].T + 1], f["actions_taken"].numpy(), f["game_state"].numpy()))
    return eps, out


def masks(pos, acts, gs, a, L, P):
    """Per new frame t (chunk index P..L-1): Pac-Man's cells (t-1 and t), play frame, decision frame."""
    cells = np.zeros((L, 81), bool)
    play, decision = np.zeros(L, bool), np.zeros(L, bool)
    for j in range(P, L):
        t = a + j
        if t < 2 or not (gs[t - 2:t + 1] == 0).all() or not np.isfinite(pos[t - 2:t + 1]).all():
            continue
        play[j] = True
        for q in (pos[t - 1], pos[t]):
            cells[j, int(q[1] // 32) * 9 + int(q[0] // 32)] = True
        v1 = pos[t - 1] - pos[t - 2]
        v1[0] = (v1[0] + 112) % 224 - 112
        key = int(acts[t - 1])
        if key and np.linalg.norm(v1) >= 2 and abs(DIRS[key - 1] @ v1) <= 0.3 * np.linalg.norm(v1):
            decision[j] = True
    return cells, play, decision


def main():
    rng = np.random.default_rng(1206)
    P, steps, B = 8, 64, 2
    eps, wins = windows(48, P + steps, rng)
    M.shortcut_loss = capture
    report = {}
    for ckpt in ("ckpt_02", "ckpt_05", "ckpt_10"):
        ck = torch.load(RUN / f"{ckpt}.pt", map_location="cpu", weights_only=False)
        cfg = ck["cfg"]
        model = M.M0(cfg).to(DEV)
        model.load_state_dict(ck["model"])
        model.train()
        den_params = [q for q in model.denoiser.parameters() if q.requires_grad]
        sums = {k: 0.0 for k in ("pac_all", "all", "pac_dec", "dec", "n_play", "n_dec")}
        cos, norms = [], []
        torch.manual_seed(1206)
        for b in range(0, len(wins), B):
            group = wins[b:b + B]
            recs = [[(e, 1, a + j, *D.fixation_prior(rng, ())) for j in range(P + steps)] for e, a, *_ in group]
            chunk = D.gather(eps, recs)
            carry = model.belief.initial(B, DEV)
            cache = torch.zeros(B, P + 1, cfg["belief"]["width"], device=DEV)
            record = model.record.zero(B, DEV)
            terms = T.p1_losses(model, chunk, carry, cache, None, cfg, np.zeros(B, bool), 0, None, record)[0]
            cells = CAPTURE["cells"][:, P:].float()
            mk = [masks(pos, acts, gs, a, P + steps, P) for (e, a, pos, acts, gs) in group]
            pac = torch.as_tensor(np.stack([m[0] for m in mk])[:, P:], device=DEV)
            play = torch.as_tensor(np.stack([m[1] for m in mk])[:, P:], device=DEV)
            dec = torch.as_tensor(np.stack([m[2] for m in mk])[:, P:], device=DEV)
            frame = cells.sum(-1)
            pac_loss = (cells * pac).sum(-1)
            sums["pac_all"] += float(pac_loss[play].sum()); sums["all"] += float(frame[play].sum())
            sums["pac_dec"] += float(pac_loss[dec].sum()); sums["dec"] += float(frame[dec].sum())
            sums["n_play"] += int(play.sum()); sums["n_dec"] += int(dec.sum())
            total = terms["g1"]
            g_total = torch.autograd.grad(total, den_params, retain_graph=True, allow_unused=True)
            part = (pac_loss * dec).sum() / max(int(dec.sum()), 1) * dec.float().mean()   # the decision cells' part of g1
            g_part = torch.autograd.grad(part, den_params, allow_unused=True)
            vec = lambda g: torch.cat([(x if x is not None else torch.zeros_like(q)).flatten() for x, q in zip(g, den_params)])
            a_, b_ = vec(g_total), vec(g_part)
            cos.append(float((a_ @ b_) / (a_.norm() * b_.norm() + 1e-12)))
            norms.append((float(a_.norm()), float(b_.norm())))
        lr = None
        report[ckpt] = {"pacman_cells_share_of_g1_play_frames": sums["pac_all"] / sums["all"],
                        "pacman_cells_share_of_g1_decision_frames": sums["pac_dec"] / sums["dec"],
                        "decision_frames_share_of_play_frames": sums["n_dec"] / sums["n_play"],
                        "decision_pacman_share_of_all_g1": sums["pac_dec"] / sums["all"],
                        "grad_cosine_decision_cells_to_total": float(np.mean(cos)),
                        "grad_norm_total": float(np.mean([n[0] for n in norms])), "grad_norm_decision_cells": float(np.mean([n[1] for n in norms]))}
        print(ckpt, json.dumps({k: round(v, 5) for k, v in report[ckpt].items()}), flush=True)
        del model
        torch.cuda.empty_cache()
    (HERE / "run" / "accounting.json").write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
