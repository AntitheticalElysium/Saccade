"""Which fetch does the world's own loss prefer, at each noise level? (11-27, after the Gumbel-trained fetch score learned
view share and recency at update 1000, while Codex's high-noise counterfactual bank prefers entering share.)

**The claim to separate.** G1 weights each frame by the ramp 0.9 tau + 0.1, so high-signal levels count about 9 times
more than pure noise. If recent, view-sharing frames help at high signal and frames entering the view help at high
noise, the ramp alone would make the world's loss prefer recency.
- **Competing explanation:** recency is preferred at every level (the read's dependence on recent frames, from
  fine-tuning).
- **Separating control:** the same streams and noise, fetch rule swapped, error split by level.

**The world** is the score split's at update 2000, frozen, on stage B's training streams. The fetch is the hard top 4
(no sampled frames, as in readings), by:
- the read's own score ("shared");
- the entering share ("entering");
- the Gumbel-trained fetch score ("gumbel_<update>").

The read and its own score are unchanged. Per frame, the unweighted squared error of the flow term over the
periphery's world cells, all cells and memory cells (`pin["memcell"]`), is recorded with its periphery signal level.

Output run/level_split.json: per level and rule, the mean error and its paired difference from "shared" (bootstrap
over chunks), and the ramp-weighted and unweighted totals.

    MAMBA_DETERMINISTIC=1 LOC_DEVICE=cuda JAX_PLATFORMS=cpu PYTHONPATH=$PWD .venv/bin/python -m \
        artifacts.experiments.20261127_gumbel_fetch.level_split [gumbel update]
"""
import importlib, json, os, sys, time
from pathlib import Path

import numpy as np
import torch

W = importlib.import_module("artifacts.experiments.20261126_frame_read.world")
EV = importlib.import_module("artifacts.experiments.20261127_gumbel_fetch.evaluate")
FR, PL, PR, S2, D, M, TR = W.FR, W.PL, W.PR, W.S2, W.D, W.M, W.TR
DEV, SB = W.DEV, W.SB
HERE = Path(__file__).resolve().parent
RUN = HERE / "run"
SPLIT = HERE.parent / "20261126_score_split" / "run"
CHUNKS, WARM = int(os.environ.get("LS_CHUNKS", 40)), int(os.environ.get("LS_WARM", 12))
_REC = {}


def flow_by_level(d, x0, prev_action, memory, fix, episode, valid, sc, bootstrap, start, levels=None, noise=None):
    """M.shortcut_loss's flow term for every row, keeping the periphery's unweighted error [B, T, 81] and level [B, T]."""
    k = sc["k_max"]
    B, T = x0[0].shape[:2]
    levels = levels or [M.shortcut_levels((B, T), k, bootstrap, x0[0].device) for _ in range(2)]
    noise = noise or tuple(torch.randn_like(t) for t in x0)
    tau = [s.float() / k for s in M._parts(tuple(l[0] for l in levels))]
    code = lambda s_, e_: tuple(M.shortcut_code(a, b, k) for a, b in zip(s_, e_))
    zt = tuple((1 - M._bcast(t, x)) * n + M._bcast(t, x) * x for x, n, t in zip(x0, noise, tau))
    if getattr(d, "place_input", None) is not None:
        d.place_sub = W.select(d.place_input, bootstrap)
        d.motion_sub = d.motion_input[bootstrap] if d.motion_input is not None else None
    out = d(zt, code(*zip(*levels)), prev_action, memory, fix, episode, valid)
    _REC["err"] = ((out[0].float() - x0[0].float()) ** 2).sum(-1)       # [B, T, 81]
    _REC["tau"] = tau[0].reshape(B, T) if tau[0].numel() == B * T else tau[0].reshape(B, T, -1)[..., 0]
    return torch.zeros(B, T, device=x0[0].device)


def run(rule, gumbel_update):
    W.RUN = SPLIT
    model, cfg, parts = W.load_world(2000)
    if rule == "entering":
        parts["selector"] = lambda f, _: f[..., 0].float()
    elif rule.startswith("gumbel"):
        parts["selector"] = EV.load_selector(gumbel_update)
    M.shortcut_loss = flow_by_level
    ck = torch.load(S2.P15, map_location=DEV, weights_only=False)
    d, P = cfg["data"], cfg["data"]["context_prefix"]
    den = model.denoiser
    Bd = W.belief_dim(cfg)
    model.gaze_forecast = None
    model.train()
    split = D.load_split(cfg)
    streams = PR.PosStreams(split["train"], d["streams"], P, seed=ck["world_seed"], targets_offsets=D.frame_offsets(split["train"]))
    streams.load_state(ck["streams"])
    spos, start = PR.label_positions(split["train"])
    carry, cache, record = ck["carry"], ck["cache"].to(DEV), ck["record"].to(DEV)
    sb = FR.ChunkMemory(parts, d["streams"], split["train"], spos, start, Bd)
    K = FR.RD["frames"]
    sb.K = K
    sb.cache = FR.empty_pin((d["streams"], 16), K, FR.relations(parts)["nW"], Bd)
    cells = FR.relations(parts)["cells"]
    base, micro = ck["state"]["update"], SB["micro_batches_at_64"]
    gen = torch.Generator(device=DEV)
    per_chunk = []
    t0 = time.time()
    for u in range(1, CHUNKS + 1):
        chunk = streams.next(64)
        valid = torch.as_tensor(chunk["valid"], device=DEV) & (torch.as_tensor(chunk["ep_index"], device=DEV) >= 0)
        acc = np.zeros((8, 4))                                           # per level: all-cell sum, count, memory-cell sum, count
        with torch.no_grad():
            with TR.autocast(DEV, cfg):
                Pc = model.perception(torch.as_tensor(chunk["frames"], device=DEV), torch.as_tensor(chunk["fixation"], device=DEV))
            bel = W.beliefs(model, chunk, carry, cache, record, cfg, np.array_split(np.arange(d["streams"]), W.BELIEF_GROUPS), Pc)
            gen.manual_seed(SB["explore_seed"] + base + u)
            pin, motion = sb.feats(chunk, Pc, bel, den.mem_score, gen, k=K, explore=0)
            del Pc, bel
            boot = TR.bootstrap_rows(cfg, ck["world_seed"], base + u)
            for mi, rows in enumerate(np.array_split(np.arange(d["streams"]), micro)):
                rr = torch.as_tensor(rows, device=DEV)
                den.place_input = W.select(pin, rr)
                den.motion_input = motion[rows]
                torch.manual_seed(7_000_003 * u + mi)                    # shared noise and levels across rules
                terms, c_new, cache_new, rec_new = TR.p1_losses(model, D.select(chunk, rows), M.carry_rows(carry, rows), cache[rows],
                                                                None, cfg, boot[rows], base + u, None, record[rows], None)
                M.carry_put(carry, rows, c_new)
                cache[rows], record[rows] = cache_new, rec_new
                if u <= WARM:
                    continue
                err = _REC["err"][:, :, cells]                           # [r, L', nW]
                tau = _REC["tau"]
                L_ = err.shape[1]
                off = pin["memcell"].shape[1] - L_
                mc = pin["memcell"][rr][:, off:]
                ok = valid[rr][:, off:].clone(); ok[:, :max(P - off, 0)] = False
                lev = (tau * 8).round().long().clamp(0, 7)
                for s in range(8):
                    m = ok & (lev == s)
                    if not bool(m.any()):
                        continue
                    e_ = err[m]; c_ = mc[m]
                    acc[s] += [float(e_.sum()), e_.numel(), float(e_[c_].sum()), int(c_.sum())]
        den.place_input = den.place_sub = None
        if u > WARM:
            per_chunk.append(acc)
        if u % 10 == 0:
            print(rule, u, f"{(time.time() - t0) / u:.2f} s/chunk", flush=True)
    return np.array(per_chunk)


def main(gumbel_update=2000):
    rules = ("shared", "entering", f"gumbel_{gumbel_update}")
    raw = {r: run(r, gumbel_update) for r in rules}
    ramp = 0.9 * np.arange(8) / 8 + 0.1
    rng = np.random.default_rng(0)
    out = {"world": "score split, update 2000", "chunks": CHUNKS, "warm": WARM, "rules": {}}
    for r in rules:
        a = raw[r].sum(0)
        out["rules"][r] = {"all_cells_by_level": (a[:, 0] / np.maximum(a[:, 1], 1)).tolist(),
                           "memory_cells_by_level": (a[:, 2] / np.maximum(a[:, 3], 1)).tolist(),
                           "cells_per_level": a[:, 1].tolist(), "memory_cells_per_level": a[:, 3].tolist(),
                           "ramp_weighted_all": float((a[:, 0] * ramp).sum() / a[:, 1].sum()),
                           "unweighted_all": float(a[:, 0].sum() / a[:, 1].sum())}
    for r in rules[1:]:
        diff = {}
        for col, name in ((0, "all"), (2, "memory")):
            x, y = raw[r][:, :, col], raw["shared"][:, :, col]
            n = raw["shared"][:, :, col + 1]
            per_level, ci = [], []
            for s in range(8):
                dd = (x[:, s] - y[:, s]) / max(n[:, s].sum(), 1) * len(n)
                base_ = y[:, s].sum() / max(n[:, s].sum(), 1)
                bs = [dd[rng.integers(0, len(dd), len(dd))].mean() / base_ for _ in range(2000)]
                per_level.append(float(dd.mean() / base_)); ci.append([float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))])
            diff[f"{name}_relative_by_level"] = per_level; diff[f"{name}_ci95_by_level"] = ci
            wx, wy = (x * ramp).sum(1), (y * ramp).sum(1)
            dd = wx - wy
            bs = [dd[rng.integers(0, len(dd), len(dd))].sum() / wy.sum() for _ in range(2000)]
            diff[f"{name}_ramp_weighted_relative"] = float(dd.sum() / wy.sum())
            diff[f"{name}_ramp_weighted_ci95"] = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
        out[f"{r}_minus_shared"] = diff
    (RUN / "level_split.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "rules"}, indent=1))


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 2000)
