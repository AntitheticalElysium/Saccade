"""What would a score trained only through memory cells give up? (the user, 11-26: "we would be losing on coverage for
existing cells... averages could conceal important failures", and "how this would [handle] places with terrain
Saccade has never seen")

**The world:** the continued-optimizer world at update 2000 (continued_stage_b.py), on stage B's training streams,
with no update. The settings share streams and every noise draw:
- "trained": its trained score, which has become a recency score;
- "prior_ranking_trained_level": the prior's ranking with the trained level. The prior is the share of the view a
  frame shows that the previous frame doesn't (memory's job), so this is the fetch a score trained only through memory
  cells aims for;
- "prior": the prior alone, with the learned part zeroed, so the level against the null is untrained;
- "read_off": the all-null read.

**The cells.** A drawn world cell's kind comes from the learned location code (score_diag: previous, memory, new), and
memory cells are split by whether the window holds them. The previous cells, which the previous frame shows, are split
on frames whose camera hasn't moved for 8 steps (so a screen cell is a place for the whole window), by the real token's
change:
- **unchanged:** within the chunk's ordinary change (below its top tenth, as in routes.py);
- **changed, reappearing:** changed from the previous frame, but back to what the place showed 2-8 frames ago (at
  most the chunk's median change from that frame). For example, a creature walks off and the ground it hid
  reappears. This is a memory job the location code can't see, because the previous frame shows the place.
- **changed, novel:** changed and unlike anything the window showed there (a creature arriving, something new).
- **on recently moved frames:** the camera moved within the last 8 steps.

Output: memory_job.json, the per-cell error per setting and kind, each kind's share of the error, and paired
differences against "trained" with bootstrap intervals over chunks.

    MAMBA_DETERMINISTIC=1 LOC_DEVICE=cuda JAX_PLATFORMS=cpu PYTHONPATH=$PWD .venv/bin/python \
        -m artifacts.experiments.20261126_frame_read.memory_job
"""
import importlib, json, os, sys, time

import numpy as np
import torch

FV = importlib.import_module("artifacts.experiments.20261126_frame_read.fetch_value")
SD, W, FR, PL, PR, S2, D, M, TR = FV.SD, FV.W, FV.FR, FV.PL, FV.PR, FV.S2, FV.D, FV.M, FV.TR
DEV, SB, HERE = FV.DEV, FV.SB, FV.HERE
RUNDIR = HERE / os.environ.get("MJ_RUN", "run_continued")
OUT_JSON = RUNDIR / "memory_job.json" if os.path.isabs(os.environ.get("MJ_RUN", "run_continued")) else HERE / "memory_job.json"   # an absolute run: its own folder
CHUNKS, WARM = int(os.environ.get("MJ_CHUNKS", 60)), int(os.environ.get("MJ_WARM", 20))
SETTINGS = ("trained", "prior_ranking_trained_level", "prior", "read_off")
KN = ("previous_unchanged", "previous_changed_reappearing", "previous_changed_novel", "previous_recently_moved",
      "memory_within_window", "memory_beyond_window", "new", "hud")


def run(setting):
    parts = PL.load()
    ck = torch.load(S2.P15, map_location=DEV, weights_only=False)
    model, cfg = S2.AI.load(S2.P15)
    d, P = cfg["data"], cfg["data"]["context_prefix"]
    for prm in model.parameters():
        prm.requires_grad_(False)
    den = model.denoiser
    Bd = W.belief_dim(cfg)
    W.install(den, parts, Bd)
    st = torch.load(RUNDIR / "denoiser_2000.pt", map_location=DEV, weights_only=False)
    den.load_state_dict(st["read"], strict=False); parts["calib"].load(st["calib"])
    if setting != "read_off":
        FV.patch_score(den, setting)
    M.shortcut_loss = FV.per_cell_flow
    model.gaze_forecast = None
    model.train()
    split = D.load_split(cfg)
    streams = PR.PosStreams(split["train"], d["streams"], P, seed=ck["world_seed"], targets_offsets=D.frame_offsets(split["train"]))
    streams.load_state(ck["streams"])
    spos, start = PR.label_positions(split["train"])
    carry, cache, record = ck["carry"], ck["cache"].to(DEV), ck["record"].to(DEV)
    sb = FR.ChunkMemory(parts, d["streams"], split["train"], spos, start, Bd)
    mem = sb.mem
    rel = FR.relations(parts)
    cells = rel["cells"].cpu().numpy()
    side = {}
    orig_fetch = mem.fetch

    def fetch(score, b, t, xq, belief, k, explore=0, gen=None, unc_now=None):
        out = orig_fetch(score, b, t, xq, belief, k, explore, gen, unc_now)
        with torch.no_grad():
            cov, ok = SD.cover_of(mem, b, t, xq, max(int(t.max()), 1))
            kind, mlag = SD.kinds_of(cov, t)
            for i in range(len(b)):
                side[(int(b[i]), int(t[i]))] = (kind[i].cpu().numpy(), mlag[i].cpu().numpy())
        return out
    mem.fetch = fetch
    gen = torch.Generator(device=DEV)
    base, micro = ck["state"]["update"], SB["micro_batches_at_64"]
    per_chunk = []                                                       # [chunk] -> {kind: [sum, count]}
    t0 = time.time()
    for u in range(1, CHUNKS + 1):
        chunk = streams.next(64)
        ei, ts, valid = chunk["ep_index"], chunk["ts"], chunk["valid"]
        side.clear()
        fr = torch.as_tensor(chunk["frames"], device=DEV)
        fx = torch.as_tensor(chunk["fixation"], device=DEV)
        acc = {k: [0.0, 0] for k in KN}
        with torch.no_grad():
            with TR.autocast(DEV, cfg):
                Pc = model.perception(fr, fx)
            bel = W.beliefs(model, chunk, carry, cache, record, cfg, np.array_split(np.arange(d["streams"]), W.BELIEF_GROUPS), Pc)
            gen.manual_seed(SB["explore_seed"] + base + u)
            pin, motion = sb.feats(chunk, Pc, bel, den.mem_score, gen)
            # the real tokens' change per world cell: from the previous frame, and the least from frames 2-8 back
            p = Pc.p.float()[:, :, cells]                               # [B, L, nW, C]
            L_ = p.shape[1]
            d1 = torch.full(p.shape[:3], float("inf"), device=DEV)
            d1[:, 1:] = (p[:, 1:] - p[:, :-1]).abs().mean(-1)
            dk = torch.full(p.shape[:3], float("inf"), device=DEV)
            for k in range(2, 9):
                dk[:, k:] = torch.minimum(dk[:, k:], (p[:, k:] - p[:, :-k]).abs().mean(-1))
            fin = d1[:, P:][torch.isfinite(d1[:, P:])]
            thr_change, thr_same = float(torch.quantile(fin, 0.9)), float(torch.quantile(fin, 0.5))
            moved = (motion.abs().sum(-1) > 0).cpu().numpy()             # [B, L]
            d1, dk = d1.cpu().numpy(), dk.cpu().numpy()
            if setting == "read_off":
                n_, Lp = pin["kok"].shape[:2]
                pin = FR.empty_pin((n_, Lp), pin["kok"].shape[2], rel["nW"], Bd)
            del Pc, bel, p
            boot = TR.bootstrap_rows(cfg, ck["world_seed"], base + u)
            for mi, rows in enumerate(np.array_split(np.arange(d["streams"]), micro)):
                den.place_input = W.select(pin, torch.as_tensor(rows, device=DEV))
                den.motion_input = motion[rows]
                torch.manual_seed(7_000_003 * u + mi)                    # shared noise across settings
                terms, c_new, cache_new, rec_new = TR.p1_losses(model, D.select(chunk, rows), M.carry_rows(carry, rows), cache[rows],
                                                                None, cfg, boot[rows], base + u, None, record[rows], None)
                M.carry_put(carry, rows, c_new)
                cache[rows], record[rows] = cache_new, rec_new
                if u <= WARM:
                    continue
                e_ = FV._CELL["p"].float().cpu().numpy()                  # [r, L, 81]
                for ri, b in enumerate(rows):
                    for j in range(P, e_.shape[1]):
                        if not valid[b, j] or ei[b, j] < 0 or (int(b), int(ts[b, j])) not in side:
                            continue
                        kind, mlag = side[(int(b), int(ts[b, j]))]
                        ew = e_[ri, j][cells]
                        still8 = not moved[b, j - 7:j + 1].any()
                        prev = kind == 0
                        if still8:
                            ch = d1[b, j] > thr_change
                            re = ch & (dk[b, j] <= thr_same)
                            sel = {"previous_unchanged": prev & ~ch, "previous_changed_reappearing": prev & re,
                                   "previous_changed_novel": prev & ch & ~re}
                        else:
                            sel = {"previous_recently_moved": prev}
                        sel.update({"memory_within_window": (kind == 1) & (mlag <= 8), "memory_beyond_window": (kind == 1) & (mlag > 8),
                                    "new": kind == 2})
                        for kn, m_ in sel.items():
                            acc[kn][0] += float(ew[m_].sum()); acc[kn][1] += int(m_.sum())
                        acc["hud"][0] += float(e_[ri, j][63:].sum()); acc["hud"][1] += 18
            if u > WARM:
                per_chunk.append(acc)
        den.place_input = den.place_sub = None
        if u % 10 == 0:
            print(setting, u, f"{(time.time() - t0) / u:.2f} s/chunk", flush=True)
    return per_chunk


def main():
    res = {"world": str(RUNDIR.name), "chunks": CHUNKS, "warm": WARM, "settings": {}}
    raw = {}
    for s in SETTINGS:
        raw[s] = run(s)
        torch.cuda.empty_cache()
        tot = {k: [sum(c[k][0] for c in raw[s]), sum(c[k][1] for c in raw[s])] for k in KN}
        world_mass = sum(tot[k][0] for k in KN if k != "hud")
        res["settings"][s] = {"per_cell_error": {k: v[0] / max(v[1], 1) for k, v in tot.items()}, "cells": {k: v[1] for k, v in tot.items()},
                              "share_of_world_cell_error": {k: tot[k][0] / world_mass for k in KN if k != "hud"}}
        print(s, json.dumps({k: round(v, 4) for k, v in res["settings"][s]["per_cell_error"].items()}), flush=True)
    rng = np.random.default_rng(0)
    for s in SETTINGS[1:]:                                               # paired against "trained", over chunks
        res[f"{s}_minus_trained"] = {}
        for k in KN:
            a = np.array([c[k][0] for c in raw[s]]); b = np.array([c[k][0] for c in raw["trained"]]); n = np.array([c[k][1] for c in raw["trained"]])
            if n.sum() == 0:
                continue
            dd = (a - b) / n.sum() * len(n)
            bs = [dd[rng.integers(0, len(dd), len(dd))].mean() for _ in range(2000)]
            base_ = b.sum() / n.sum()
            res[f"{s}_minus_trained"][k] = {"difference": float(dd.mean()), "relative": float(dd.mean() / base_),
                                            "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]}
    OUT_JSON.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({k: v for k, v in res.items() if k != "settings"}, indent=1))


if __name__ == "__main__":
    main()
