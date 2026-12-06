"""Matched continuations of v2 (ckpt_10: weights, optimizer moments, streams, carried states), 500 updates of 64-step
chunks at a constant learning rate 5e-5 (half the peak), both through the same copy of the shortcut loss:
- control: the native loss (weight 1 everywhere)
- dose:    the periphery's per-cell error on Pac-Man's cells (his position at t-1 and t, corpus positions) x4 on play
           frames, straight frames included as their matching negatives. A diagnostic dose with labels, not a design.
- noise:   training allocated toward high noise ("Most of the Way There", 2611.34435 sec. 3.3: shift the timestep
           distribution toward high noise, uniform loss weighting): flow rows' signal index on the finest grid drawn
           from SD3's shift s = 3 on sigma = 1 - tau rounded to the grid (Esser et al.), ramp weight replaced by 1.
- caer:    CAER (2608.30897 sec. 2.2-2.3, Eq. 2-7): per periphery cell the norm of the x-prediction change when the
           action is removed (prev_action -1, the model's zero action embedding), at tau_S 0.5 with shared noise, no
           gradient; normalised to mean 1 per stream, recall floor 0.9 rho + 0.1; actions dropped on 10% of streams
           (weight 1 there). Softer than the paper: its floor is only the average over dropout (Eq. 5).
- caer_paper: CAER as the paper writes it (sec. 2.3, Eq. 4-5): rho itself on streams that keep the action, 1 on
           dropped streams (the floor (1 - p) rho + p is the average over dropout, not applied twice).
- frames:  the frequency analogue of a turn-rich corpus: the whole loss of decision frames (the key held on the step
           into frame t perpendicular to Pac-Man's motion at t-1, turn or straight outcome, as info_probe) x4; the
           allocation within a frame unchanged. Data or allocation? (the user, 12-06)
Judged by probe_key.py on the sealed panel (the conditional mean's turn-straight projection under each key).
SOURCE p15: the same continuation of Craftax's P1.5 (ckpt_10, its chooser), control and caer only (label-free), judged
by craftax.py. Does the culprit generalize? (the user, 12-06)
PYTHONPATH=. MAMBA_DETERMINISTIC=1 .venv/bin/python -m artifacts.experiments.20261206_steering_culprit.pilot ARM [SOURCE]"""
import copy
import shutil
import sys
from pathlib import Path

import numpy as np
import torch

from saccade import data as D, model as M, train as T

HERE = Path(__file__).resolve().parent
SOURCE = sys.argv[2] if len(sys.argv) > 2 else "v2"
SRC = {"v2": HERE.parent / "20261204_ap1_pacman_v2" / "run" / "world", "p15": HERE.parent / "20261116_p15" / "run"}[SOURCE]
POS = dict(np.load(HERE.parent / "20261204_pacman_corpus_v2" / "run" / "positions_v2.npz"))   # in memory: an npz
                                                                         # re-reads an array on every access
OFF = np.r_[0, np.cumsum(POS["lengths"])]
KIX = {str(k): i for i, k in enumerate(POS["keys"])}
ARM = sys.argv[1]
WEIGHT = {"control": 1.0, "dose": 4.0, "noise": 1.0, "caer": 1.0, "caer_paper": 1.0, "frames": 1.0}[ARM]
FRAME_WEIGHT = 4.0 if ARM == "frames" else 1.0
ACTS = {}                                                                # actions_taken per episode key
DIRS = np.array([[0, -1], [-1, 0], [0, 1], [1, 0]], float)
SHIFT = torch.tensor([2., 2., 1., 1., 1., 0., 1., 0.]) / 8              # j = 0..7 (tau = j / 8) under SD3's shift s = 3
NOW = {}
GATHER = D.gather
STATES = {}                                                              # game_state per episode key


def gather(episodes, recs, offsets=None, sensor=None):
    """saccade's gather, plus Pac-Man's cells per frame (t-1 and t) on play frames: [n, L, 81] bool."""
    c = GATHER(episodes, recs, offsets, sensor)
    cells = np.zeros((len(recs), len(recs[0]), 81), bool)
    decision = np.zeros((len(recs), len(recs[0])), bool)
    for i, row in enumerate(recs):
        for j, r in enumerate(row):
            if r is None:
                continue
            ep, t = episodes[r[0]], r[2]
            if t < 1 or not ep.store.endswith("pacman_v2"):
                continue
            if t >= 2:
                q = POS["pos"][OFF[KIX[ep.key]] + t - 2:OFF[KIX[ep.key]] + t]
                key = int(ACTS.setdefault(ep.key, D.episode_fields(ep)["actions_taken"].numpy())[t - 1])
                g2 = STATES.setdefault(ep.key, D.episode_fields(ep)["game_state"].numpy())
                if key and np.isfinite(q).all() and (g2[t - 2:t + 1] == 0).all():
                    v1 = q[1] - q[0]
                    v1[0] = (v1[0] + 112) % 224 - 112
                    decision[i, j] = np.linalg.norm(v1) >= 2 and abs(DIRS[key - 1] @ v1) <= 0.3 * np.linalg.norm(v1)
            p = POS["pos"][OFF[KIX[ep.key]] + t - 1:OFF[KIX[ep.key]] + t + 1]
            gs = STATES.setdefault(ep.key, D.episode_fields(ep)["game_state"].numpy())
            if not np.isfinite(p).all() or gs[t] != 0:
                continue
            for q in p:
                cells[i, j, int(q[1] // 32) * 9 + int(q[0] // 32)] = True
    c["pacman_cells"], c["decision_frame"] = cells, decision
    return c


def p1_losses(model, chunk, *args, **kw):
    NOW["cells"] = torch.as_tensor(chunk["pacman_cells"], device=next(model.parameters()).device)
    NOW["frames"] = torch.as_tensor(chunk["decision_frame"], device=next(model.parameters()).device)
    return ORIGINAL(model, chunk, *args, **kw)


def shortcut_loss(den, x0, prev_action, memory, fix, episode, valid, sc, bootstrap, start, levels=None, noise=None, place=None):
    """M.shortcut_loss with the periphery's per-cell squared error weighted (1 + (WEIGHT - 1) * Pac-Man's cells)."""
    k = sc["k_max"]
    B, Tn = x0[0].shape[:2]
    levels = levels or [M.shortcut_levels((B, Tn), k, bootstrap, x0[0].device) for _ in range(2)]
    if ARM == "noise":                                                   # flow rows: the shifted signal index
        flow = ~bootstrap[:, None].expand(B, Tn)
        levels = [(torch.where(flow, torch.multinomial(SHIFT.to(s_.device), B * Tn, replacement=True).reshape(B, Tn), s_), e_)
                  for s_, e_ in levels]
    noise = noise or tuple(torch.randn_like(t) for t in x0)
    tau = [s.float() / k for s in M._parts(tuple(l[0] for l in levels))]
    code = lambda s_, e_: tuple(M.shortcut_code(a, b, k) for a, b in zip(s_, e_))
    zt = tuple((1 - M._bcast(t, x)) * n + M._bcast(t, x) * x for x, n, t in zip(x0, noise, tau))
    w = [torch.ones_like(t) if ARM == "noise" else sc["ramp"][0] * t + sc["ramp"][1] for t in tau]
    cellw = (1 + (WEIGHT - 1) * NOW["cells"].float())[..., None] if "cells" in NOW else 1.0
    if ARM.startswith("caer"):
        with torch.no_grad():
            zs = tuple(0.5 * torch.randn_like(x) + 0.5 * x for x in x0)  # tau_S = 0.5, shared noise
            cs = torch.full_like(prev_action, M.shortcut_code(k // 2, k.bit_length() - 1, k))
            with_a = den(zs, cs, prev_action, memory, fix, episode, valid)[0].float()
            without = den(zs, cs, torch.full_like(prev_action, -1), memory, fix, episode, valid)[0].float()
            S = (with_a - without).norm(dim=-1)                          # [B, T, 81]
            rho = S / S.mean((1, 2), keepdim=True).clamp(min=1e-6)
            dropped = torch.rand(B, device=S.device) < 0.1
            kept = rho if ARM == "caer_paper" else 0.9 * rho + 0.1
            cellw = torch.where(dropped[:, None, None], torch.ones_like(rho), kept)[..., None]
        prev_action = torch.where(dropped[:, None], torch.full_like(prev_action, -1), prev_action)
    scale = [cellw, 1.0, 1.0]
    out = den(zt, code(*zip(*levels)), prev_action, memory, fix, episode, valid)
    per_frame = lambda terms: sum(e.flatten(2).sum(-1) for e in terms) / sum(t[0, 0].numel() for t in x0)
    flow = per_frame([M._bcast(wt, x) * (o.float() - x) ** 2 * s for o, x, wt, s in zip(out, x0, w, scale)])
    fw = 1 + (FRAME_WEIGHT - 1) * NOW["frames"].float() if "frames" in NOW else 1.0
    flow = flow * fw
    loss = torch.where(bootstrap[:, None], torch.zeros_like(flow), flow)
    if start and bootstrap.any():
        r = bootstrap
        sub = lambda a: a[r]
        zr, tr, wr = tuple(sub(z).float() for z in zt), [sub(t) for t in tau], [sub(t) for t in w]
        half = [(sub(l[0]), sub(l[1]) + 1) for l in levels]
        plus = [(s_ + k // 2 ** e_, e_) for s_, e_ in half]
        mem = tuple(sub(m).detach() for m in memory) if isinstance(memory, tuple) else sub(memory).detach()
        args = (sub(prev_action), mem, sub(fix), sub(episode), sub(valid))
        with torch.no_grad():
            h1 = den(tuple(z.to(t.dtype) for z, t in zip(zr, zt)), code(*zip(*half)), *args)
            b1 = tuple((h.float() - z) / M._bcast(1 - t, z) for h, z, t in zip(h1, zr, tr))
            dh = M._parts(tuple(2.0 ** -(l[1].float()) for l in half))
            z1 = tuple(z + b * M._bcast(d, z) for z, b, d in zip(zr, b1, dh))
            h2 = den(tuple(z.to(t.dtype) for z, t in zip(z1, zt)), code(*zip(*plus)), *args)
            b2 = tuple((h.float() - z) / M._bcast(1 - t - d, z) for h, z, t, d in zip(h2, z1, tr, dh))
            target = tuple((a + b) / 2 for a, b in zip(b1, b2))
        vhat = tuple((sub(o).float() - z) / M._bcast(1 - t, z) for o, z, t in zip(out, zr, tr))
        sb = [sub(cellw) if torch.is_tensor(cellw) else 1.0, 1.0, 1.0]
        boot = per_frame([M._bcast(wt * (1 - t) ** 2, z) * (v - g) ** 2 * s for v, g, z, t, wt, s in zip(vhat, target, zr, tr, wr, sb)])
        boot = boot * (sub(fw) if torch.is_tensor(fw) else 1.0)
        loss = loss.index_put((r.nonzero()[:, 0],), boot)
    return loss


ORIGINAL = T.p1_losses


def main():
    arm = sys.argv[1]
    name = f"pilot_{arm}" if SOURCE == "v2" else f"{SOURCE}_{arm}"
    out = HERE / "run" / name
    out.mkdir(parents=True, exist_ok=True)
    if not (out / "latest.pt").exists():
        shutil.copy(SRC / "ckpt_10.pt", out / "latest.pt")
        shutil.copy(SRC / "log.jsonl", out / "log.jsonl")
    ck = torch.load(out / "latest.pt", map_location="cpu", weights_only=False)
    cfg, seed, start = ck["cfg"], ck["world_seed"], ck["state"]["update"]
    cfg = copy.deepcopy(cfg)
    cfg["p1"]["frames"] = 40_000_000                                     # no checkpoint inside the 500 updates
    M.shortcut_loss = shortcut_loss
    if SOURCE == "v2":                                                  # Pac-Man's labels (dose, frames)
        D.gather, T.p1_losses = gather, p1_losses
    T.validate_resume = lambda *a: None                                  # the budget key differs on purpose
    T.lr_factor = lambda frames, cfg: 0.5
    model = T.p1(cfg, seed, out, updates=start + 500, steps=64, checkpoints=False, log_every=50)
    torch.save({"model": model.state_dict(), "cfg": ck["cfg"], "world_seed": seed}, out / f"{name}.pt")
    (out / "latest.pt").unlink()
    print("saved", out / f"{name}.pt", flush=True)


if __name__ == "__main__":
    main()
