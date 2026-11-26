"""Diagnosis (after score_diag.py): does the world's loss itself prefer the trained score's recent-frame fetch, or does
it prefer the prior's fetch?

The trained world at update 2000 runs on stage B's training streams (the first CHUNKS chunks from P1.5's stream state;
statistics after WARM). Its loss is computed with no update, under three frame scores that differ only in the score:
- "trained": the trained score (its ranking and its level);
- "prior_ranking_trained_level": the prior's ranking. Each fetched frame gets the prior plus the mean of the trained
  learned part over the fetched frames, so the level against the null is the trained one;
- "prior": the prior alone (the learned part zeroed).

The settings share their streams and every noise draw (seeded per chunk and micro-batch), so their losses are paired.
The flow term is computed per cell for every row; training's bootstrap rows also take the flow term here. It is split
by the drawn world cell's kind (score_diag: previous, memory, new) and the HUD.
- If "trained" has the lower loss on all cells, the objective itself prefers recency.
- If "prior_ranking_trained_level" has the lower loss, the drift was not what the loss wants.

Output: fetch_value.json.

    MAMBA_DETERMINISTIC=1 LOC_DEVICE=cuda JAX_PLATFORMS=cpu PYTHONPATH=$PWD .venv/bin/python \
        -m artifacts.experiments.20261126_frame_read.fetch_value
"""
import importlib, json, sys, time

import numpy as np
import torch
import torch.nn.functional as F

SD = importlib.import_module("artifacts.experiments.20261126_frame_read.score_diag")
W, FR, PL, PR, S2, D, M, TR = SD.W, SD.FR, SD.PL, SD.PR, SD.S2, SD.D, SD.M, SD.TR
DEV, MAP, RD, SB, HERE = SD.DEV, SD.MAP, SD.RD, SD.SB, SD.HERE
CHUNKS, WARM = (int(sys.argv[1]), int(sys.argv[2])) if len(sys.argv) > 2 and sys.argv[1].isdigit() else (60, 20)
SETTINGS = ("trained", "prior_ranking_trained_level", "prior")
SLOT_SETTINGS = ("trained_prev_slot", "prior_ranking_trained_level_prev_slot")   # run with argument prev_slot
_CELL = {}


def per_cell_flow(d, x0, prev_action, memory, fix, episode, valid, sc, bootstrap, start, levels=None, noise=None):
    """M.shortcut_loss's flow term for every row (bootstrap rows included), per frame [B, T]; the periphery's per-cell
    error [B, T, 81] is kept in _CELL."""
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
    w = [sc["ramp"][0] * t + sc["ramp"][1] for t in tau]
    err = [M._bcast(wt, x) * (o.float() - x) ** 2 for o, x, wt in zip(out, x0, w)]
    _CELL["p"] = err[0].sum(-1)                                          # [B, T, 81]
    return sum(e.flatten(2).sum(-1) for e in err) / sum(t[0, 0].numel() for t in x0)


def patch_score(den, setting):
    sc = den.mem_score
    fwd = type(sc).forward

    def forward(f, belief):
        s = fwd(sc, f, belief)
        if setting.startswith("trained"):
            return s
        prior = sc.prior * f[..., 0].float()
        if setting == "prior":
            return prior
        valid = f[..., 6] > 0                                            # age0: the frame is present
        lrn = (s - prior).masked_fill(~valid, 0)
        lvl = lrn.sum(-1, keepdim=True) / valid.sum(-1, keepdim=True).clamp(min=1)
        return prior + lvl
    sc.forward = forward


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
    st = torch.load(W.RUN / "denoiser_2000.pt", map_location=DEV, weights_only=False)
    den.load_state_dict(st["read"], strict=False); parts["calib"].load(st["calib"])
    patch_score(den, setting.replace("_prev_slot", ""))
    M.shortcut_loss = per_cell_flow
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
    cells = rel["cells"]
    side = {}
    orig_fetch = mem.fetch

    def fetch(score, b, t, xq, belief, k, explore=0, gen=None, unc_now=None):
        out = orig_fetch(score, b, t, xq, belief, k, explore, gen, unc_now)
        if setting.endswith("_prev_slot"):                               # the previous frame always read: it takes the last sampled slot
            with torch.no_grad():
                Fm = max(int(t.max()), 1)
                pf = (t - 1).clamp(min=0)
                have = ((out["frames"] == pf[:, None]) & out["fok"]).any(1) | (t == 0)
                fr2, fok2 = out["frames"].clone(), out["fok"].clone()
                fr2[~have, -1] = pf[~have]; fok2[~have, -1] = True
                f_, _ = mem.facts(b, t, xq, Fm, unc_now)
                c, fth, kok = mem.content(b, fr2, fok2)
                out.update({"frames": fr2, "fok": fok2, "content": c.half(), "fth": fth.float(), "kok": kok,
                            "facts": (torch.gather(f_, 1, fr2[..., None].expand(-1, -1, FR.NF)) * fok2[..., None]).float()})
        with torch.no_grad():
            cov, ok = SD.cover_of(mem, b, t, xq, max(int(t.max()), 1))
            kind, _ = SD.kinds_of(cov, t)
            for i in range(len(b)):
                side[(int(b[i]), int(t[i]))] = kind[i]
        return out
    mem.fetch = fetch
    gen = torch.Generator(device=DEV)
    base, micro = ck["state"]["update"], SB["micro_batches_at_64"]
    sums = {}
    per_chunk = []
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
            pin, motion = sb.feats(chunk, Pc, bel, den.mem_score, gen)
            del Pc, bel
            boot = TR.bootstrap_rows(cfg, ck["world_seed"], base + u)
            tot = 0.0
            for mi, rows in enumerate(np.array_split(np.arange(d["streams"]), micro)):
                den.place_input = W.select(pin, torch.as_tensor(rows, device=DEV))
                den.motion_input = motion[rows]
                torch.manual_seed(7_000_003 * u + mi)                    # shared noise across settings
                terms, c_new, cache_new, rec_new = TR.p1_losses(model, D.select(chunk, rows), M.carry_rows(carry, rows), cache[rows],
                                                                None, cfg, boot[rows], base + u, None, record[rows], None)
                M.carry_put(carry, rows, c_new)
                cache[rows], record[rows] = cache_new, rec_new
                tot += float(terms["g1"])
                if u <= WARM:
                    continue
                e_ = _CELL["p"]                                          # [r, L, 81]; the loss trains frames P..L-1
                for ri, b in enumerate(rows):
                    for j in range(P, e_.shape[1]):
                        jj = j
                        if not valid[b, j] or ei[b, j] < 0 or (int(b), int(ts[b, j])) not in side:
                            continue
                        kind = side[(int(b), int(ts[b, j]))]
                        ew = e_[ri, jj][cells]
                        for kk, kn in enumerate(SD.KINDS):
                            m_ = kind == kk
                            a = sums.setdefault(kn, [0.0, 0]); a[0] += float(ew[m_].sum()); a[1] += int(m_.sum())
                        a = sums.setdefault("hud", [0.0, 0]); a[0] += float(e_[ri, jj][63:].sum()); a[1] += 18
            if u > WARM:
                per_chunk.append(tot / micro)
        den.place_input = den.place_sub = None
        if u % 10 == 0:
            print(setting, u, f"{(time.time() - t0) / u:.2f} s/chunk", flush=True)
    return {"per_cell_error": {k: v[0] / max(v[1], 1) for k, v in sums.items()}, "cells": {k: v[1] for k, v in sums.items()},
            "g1_per_chunk": per_chunk}


def main():
    slot = "prev_slot" in sys.argv
    res = {"chunks": CHUNKS, "warm": WARM, "settings": {}}
    sets = SLOT_SETTINGS if slot else SETTINGS
    for s in sets:
        res["settings"][s] = run(s)
        torch.cuda.empty_cache()
    if slot:                                                             # paired against the no-slot trained world
        base = json.loads((HERE / "fetch_value.json").read_text())["settings"]["trained"]
        res["settings"]["trained"] = base
    g = {s: np.array(res["settings"][s]["g1_per_chunk"]) for s in res["settings"]}
    rng = np.random.default_rng(0)
    for a in [s for s in res["settings"] if s != "trained"]:
        dd = g[a] - g["trained"]
        bs = [dd[rng.integers(0, len(dd), len(dd))].mean() for _ in range(2000)]
        res[f"{a}_minus_trained_g1"] = {"mean": float(dd.mean()), "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                                        "relative": float(dd.mean() / g["trained"].mean())}
    (HERE / f"fetch_value{'_prev_slot' if slot else ''}.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({k: v for k, v in res.items() if k != "settings"}, indent=1))
    for s in res["settings"]:
        print(s, json.dumps(res["settings"][s]["per_cell_error"]))


if __name__ == "__main__":
    main()
