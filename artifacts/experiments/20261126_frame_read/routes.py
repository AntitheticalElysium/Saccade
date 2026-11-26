"""Diagnosis 4 (the user, 11-26, cardinal): what do the denoiser's context window (the cache), its spatial record and the
frame read each contribute, and why did stage B's fine-tune give up the route that already worked?

**The world.**
- `p15`: P1.5, no read installed.
- `stageB:<u>`: the stage B world at update u.
- `noread:<u>`: the control fine-tune at update u (control_no_read.py: stage B's recipe with the read never used).
- `continued:<u>`: stage B continuing P1.5's optimizer (continued_stage_b.py).

**The routes, each switched off with nothing else changed:**
- window: the temporal attention to earlier frames. Every frame gets its own episode id, so it attends only to itself
  (Denoiser._window).
- record: the spatial record's content. Each stream is given another stream's real record at the same chunk position
  (rolled by one within the micro-batch), so the input stays in distribution and only its content is wrong. Zeroing the
  record's read was tried first: it wrecks P1.5 entirely, the HUD included (HUD error 1.5 against 0.008), so it
  measures the departure from training, not the route.
- read: the frame read (the all-null input, reading 1's empty variant).

**The measurement.** For each combination: the per-cell flow error on stage B's training streams, with no update, the
streams and every noise draw shared (fetch_value.py's setup). It is split by the cell's kind (score_diag: previous,
memory, new), the HUD, and whether the camera moved. Memory cells are split into those a frame within the window shows
(the newest frame showing the place at most 8 back, so the window holds it) and those only older frames show.

Output: routes_<world>.json.

    MAMBA_DETERMINISTIC=1 LOC_DEVICE=cuda JAX_PLATFORMS=cpu PYTHONPATH=$PWD .venv/bin/python \
        -m artifacts.experiments.20261126_frame_read.routes p15 stageB:2000 ...
"""
import importlib, itertools, json, os, sys, time

import numpy as np
import torch

FV = importlib.import_module("artifacts.experiments.20261126_frame_read.fetch_value")
SD, W, FR, PL, PR, S2, D, M, TR = FV.SD, FV.W, FV.FR, FV.PL, FV.PR, FV.S2, FV.D, FV.M, FV.TR
DEV, MAP, RD, SB, HERE = FV.DEV, FV.MAP, FV.RD, FV.SB, FV.HERE
CHUNKS, WARM = int(os.environ.get("ROUTES_CHUNKS", 60)), int(os.environ.get("ROUTES_WARM", 20))
# ROUTES_DYNAMIC=1: only the window and read combinations (record on), with the previous cells of still-camera frames
# split by whether their real token changed from the previous frame (the chunk's top tenth of change: creatures moving,
# things changing), the window's candidate unique job.
DYNAMIC = os.environ.get("ROUTES_DYNAMIC") == "1"
ROUTES = ("window", "record", "read")


class Zero(torch.nn.Module):
    def forward(self, x):
        return torch.zeros((), device=x.device, dtype=x.dtype)


def build(world):
    """The model for a world spec, with switches for the three routes."""
    parts = PL.load()
    model, cfg = S2.AI.load(S2.P15)
    for prm in model.parameters():
        prm.requires_grad_(False)
    den = model.denoiser
    Bd = W.belief_dim(cfg)
    st = torch.load(W.RUN / "denoiser_2000.pt", map_location=DEV, weights_only=False)
    parts["calib"].load(st["calib"])                                     # the same calibration (cell kinds) everywhere
    has_read = world != "p15"
    if has_read:
        kind, u = world.split(":")
        W.install(den, parts, Bd)
        src = {"stageB": W.RUN, "noread": HERE / "run_no_read", "continued": HERE / "run_continued"}[kind] / f"denoiser_{u}.pt"
        den.load_state_dict(torch.load(src, map_location=DEV, weights_only=False)["read"], strict=False)
        score = den.mem_score
    else:
        score = FR.FrameScore(Bd).to(DEV)                                # only for the memory side (the kinds)
    rr = den.record_read
    win_fn = den._window
    sw = {"window": True, "record": True, "read": True}

    def _window(T, episode, valid, device):
        if not sw["window"]:
            episode = torch.arange(T, device=device)[None].expand_as(episode)    # each frame its own episode: itself only
        return win_fn(T, episode, valid, device)
    den._window = _window

    def set_routes(window, record, read):
        sw.update(window=window, record=record, read=read)
    return model, cfg, parts, den, Bd, score, has_read, set_routes, sw


def flow(sw):
    def f(d, x0, prev_action, memory, fix, episode, valid, sc, bootstrap, start, levels=None, noise=None):
        if not sw["record"] and isinstance(memory, tuple):              # another stream's record (rows rolled by one)
            memory = (memory[0], memory[1].roll(1, 0))
        return FV.per_cell_flow(d, x0, prev_action, memory, fix, episode, valid, sc, bootstrap, start, levels, noise)
    return f


def run(world):
    model, cfg, parts, den, Bd, score, has_read, set_routes, sw = build(world)
    M.shortcut_loss = flow(sw)
    model.gaze_forecast = None
    model.train()
    d, P = cfg["data"], cfg["data"]["context_prefix"]
    ck = torch.load(S2.P15, map_location="cpu", weights_only=False)
    combos = [c for c in itertools.product((True, False), repeat=3) if (has_read or c[2]) and (not DYNAMIC or c[1])]   # (window, record, read)
    res = {}
    for combo in combos:
        set_routes(*combo)
        split = D.load_split(cfg)
        streams = PR.PosStreams(split["train"], d["streams"], P, seed=ck["world_seed"], targets_offsets=D.frame_offsets(split["train"]))
        streams.load_state(ck["streams"])
        spos, start = PR.label_positions(split["train"])
        ck = torch.load(S2.P15, map_location=DEV, weights_only=False)       # a fresh carried state for each combination
        carry, cache, record = ck["carry"], ck["cache"].to(DEV), ck["record"].to(DEV)
        sb = FR.ChunkMemory(parts, d["streams"], split["train"], spos, start, Bd)
        mem = sb.mem
        rel = FR.relations(parts)
        cells = rel["cells"].cpu().numpy()
        side = {}
        orig_fetch = mem.fetch

        def fetch(score_, b, t, xq, belief, k, explore=0, gen=None, unc_now=None):
            out = orig_fetch(score_, b, t, xq, belief, k, explore, gen, unc_now)
            with torch.no_grad():
                cov, ok = SD.cover_of(mem, b, t, xq, max(int(t.max()), 1))
                kind, mlag = SD.kinds_of(cov, t)
                for i in range(len(b)):
                    side[(int(b[i]), int(t[i]))] = (kind[i].cpu().numpy(), mlag[i].cpu().numpy())
            return out
        mem.fetch = fetch
        gen = torch.Generator(device=DEV)
        base, micro = ck["state"]["update"], SB["micro_batches_at_64"]
        KN = ("previous", "memory_within_window", "memory_beyond_window", "new", "hud", "still_previous_changed", "still_previous_unchanged")
        S_ = np.zeros((len(KN), 2, 2))                                   # [kind, moved, (sum, count)]
        t0 = time.time()
        for u in range(1, CHUNKS + 1):
            chunk = streams.next(64)
            ei, ts, valid = chunk["ep_index"], chunk["ts"], chunk["valid"]
            side.clear()
            fr = torch.as_tensor(chunk["frames"], device=DEV)
            fx = torch.as_tensor(chunk["fixation"], device=DEV)
            with torch.no_grad():
                with TR.autocast(DEV, cfg):
                    Pc = model.perception(fr, fx)
                bel = W.beliefs(model, chunk, carry, cache, record, cfg, np.array_split(np.arange(d["streams"]), W.BELIEF_GROUPS), Pc)
                gen.manual_seed(SB["explore_seed"] + base + u)
                pin, motion = sb.feats(chunk, Pc, bel, score, gen)
                if DYNAMIC:                                              # real token change from the previous frame, per cell
                    dch = torch.zeros(Pc.p.shape[:3], device=DEV)
                    dch[:, 1:] = (Pc.p[:, 1:].float() - Pc.p[:, :-1].float()).abs().mean(-1)
                    dch = dch.cpu().numpy()
                    dyn_thr = [float(np.percentile(dch[:, P:][:, :, cells], 90))]   # the chunk's top tenth of change
                if has_read and not sw["read"]:
                    n_, L_ = pin["kok"].shape[:2]
                    pin = FR.empty_pin((n_, L_), pin["kok"].shape[2], rel["nW"], Bd)
                del Pc, bel
                boot = TR.bootstrap_rows(cfg, ck["world_seed"], base + u)
                for mi, rows in enumerate(np.array_split(np.arange(d["streams"]), micro)):
                    den.place_input = W.select(pin, torch.as_tensor(rows, device=DEV)) if has_read else None
                    den.motion_input = motion[rows] if has_read else None
                    torch.manual_seed(7_000_003 * u + mi)
                    terms, c_new, cache_new, rec_new = TR.p1_losses(model, D.select(chunk, rows), M.carry_rows(carry, rows), cache[rows],
                                                                    None, cfg, boot[rows], base + u, None, record[rows], None)
                    M.carry_put(carry, rows, c_new)
                    cache[rows], record[rows] = cache_new, rec_new
                    if u <= WARM:
                        continue
                    e_ = FV._CELL["p"].float().cpu().numpy()
                    mv = (motion[rows].abs().sum(-1) > 0).cpu().numpy()
                    for ri, b in enumerate(rows):
                        for j in range(P, e_.shape[1]):
                            if not valid[b, j] or ei[b, j] < 0 or (int(b), int(ts[b, j])) not in side:
                                continue
                            kind, mlag = side[(int(b), int(ts[b, j]))]
                            ew = e_[ri, j][cells]
                            m_ = int(mv[ri, j])
                            # the memory cells split by whether a frame the window holds (within the last 8) shows the place
                            for kk, sel in enumerate((kind == 0, (kind == 1) & (mlag <= 8), (kind == 1) & (mlag > 8), kind == 2)):
                                S_[kk, m_, 0] += ew[sel].sum(); S_[kk, m_, 1] += sel.sum()
                            S_[4, m_, 0] += e_[ri, j][63:].sum(); S_[4, m_, 1] += 18
                            if DYNAMIC and m_ == 0:
                                dc = dch[b, j][cells]
                                thr = dyn_thr[0]
                                for kk, sel in ((5, (kind == 0) & (dc > thr)), (6, (kind == 0) & (dc <= thr))):
                                    S_[kk, 0, 0] += ew[sel].sum(); S_[kk, 0, 1] += sel.sum()
            den.place_input = den.place_sub = None
        name = "+".join(r for r, on in zip(ROUTES, combo) if on) or "none"
        res[name] = {kn: {"still": S_[kk, 0, 0] / max(S_[kk, 0, 1], 1), "moved": S_[kk, 1, 0] / max(S_[kk, 1, 1], 1),
                          "all": S_[kk, :, 0].sum() / max(S_[kk, :, 1].sum(), 1), "cells": int(S_[kk, :, 1].sum())}
                     for kk, kn in enumerate(KN)}
        print(world, name, json.dumps({k: [round(v["still"], 4), round(v["moved"], 4)] for k, v in res[name].items()}),
              f"{time.time() - t0:.0f} s", flush=True)
        torch.cuda.empty_cache()
    (HERE / f"routes_{world.replace(':', '_')}{'_dynamic' if DYNAMIC else ''}.json").write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    for w in sys.argv[1:]:
        run(w)
