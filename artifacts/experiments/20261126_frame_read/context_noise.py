"""Diagnosis 3 (the user, 11-26: understand why the denoiser benefits from recent frames before changing anything): why
does reading recent frames from memory help the cells the previous frame already shows?

In training every frame of a chunk carries its own uniformly drawn noise level (shortcut_levels: diffusion forcing).
So when the denoiser predicts frame t, its context frames are noised too, while the memory holds their clean
perception tokens. At sampling the context sits at the context signal (7/8, "slightly corrupt the past inputs").

**The explanations and what separates them:**
- **Clean copy:** the read gives clean copies of noised context frames. Then the read's benefit on 'previous' cells
  falls as the previous frame's own signal level rises, and is near zero at the sampler's context level.
- **Alignment:** the read hands each drawn cell its place's token aligned, while the context is scrolled by the move.
  Then the benefit is concentrated on frames where the camera moved, whatever the previous frame's level.
- **Capacity:** the read is an extra, more direct path to recent content. Then the benefit is flat in both.
- **The built-in control:** 'memory' cells, whose place the previous frame doesn't show, should benefit regardless of
  the previous frame's level.

**The setup.** The trained world at update 2000 runs on stage B's training streams with no update (fetch_value.py's
setup: the same streams, and every noise draw shared across settings). Per-cell flow error is computed under three
reads:
- "recent": the trained score;
- "memory": the prior's ranking with the trained level;
- "empty": only the null is read, as reading 1's empty variant.

Each cell's error is binned by the cell's kind, the previous frame's signal level (its grid index 0-7), the target's
own level, the cleanest level among the 8 frames before it, and whether the camera moved into the frame.

Output: context_noise.json.

    MAMBA_DETERMINISTIC=1 LOC_DEVICE=cuda JAX_PLATFORMS=cpu PYTHONPATH=$PWD .venv/bin/python \
        -m artifacts.experiments.20261126_frame_read.context_noise
"""
import importlib, json, sys, time

import numpy as np
import torch

FV = importlib.import_module("artifacts.experiments.20261126_frame_read.fetch_value")
SD, W, FR, PL, PR, S2, D, M, TR = FV.SD, FV.W, FV.FR, FV.PL, FV.PR, FV.S2, FV.D, FV.M, FV.TR
DEV, MAP, RD, SB, HERE = FV.DEV, FV.MAP, FV.RD, FV.SB, FV.HERE
CHUNKS, WARM = (int(sys.argv[1]), int(sys.argv[2])) if len(sys.argv) > 2 and sys.argv[1].isdigit() else (60, 20)
SETTINGS = ("recent", "memory", "empty", "p15")       # p15: P1.5 itself, no read installed (its own context only)
# own_route (run with argument own_route): the trained score fetching, but the previous cells of the trained frames read only
# the null; every other cell reads as usual. It separates "the fine-tune lost its own route" from "emptying every cell at
# once is outside training".
_C = {}


def flow_with_levels(d, x0, prev_action, memory, fix, episode, valid, sc, bootstrap, start, levels=None, noise=None):
    """fetch_value.per_cell_flow, also keeping the periphery's signal level per frame [B, T] (grid index)."""
    k = sc["k_max"]
    B, T = x0[0].shape[:2]
    levels = levels or [M.shortcut_levels((B, T), k, bootstrap, x0[0].device) for _ in range(2)]
    _C["j"] = levels[0][0].clone()                                       # the physical group's signal index
    _C["k"] = k
    return FV.per_cell_flow(d, x0, prev_action, memory, fix, episode, valid, sc, bootstrap, start, levels, noise)


def run(setting):
    parts = PL.load()
    ck = torch.load(S2.P15, map_location=DEV, weights_only=False)
    model, cfg = S2.AI.load(S2.P15)
    d, P = cfg["data"], cfg["data"]["context_prefix"]
    for prm in model.parameters():
        prm.requires_grad_(False)
    den = model.denoiser
    Bd = W.belief_dim(cfg)
    st = torch.load(W.RUN / "denoiser_2000.pt", map_location=DEV, weights_only=False)
    parts["calib"].load(st["calib"])                                     # the same calibration (cell kinds) in every setting
    if setting == "p15":
        score = FR.FrameScore(Bd).to(DEV)                                # only to run the memory side (the kinds); nothing is read
    else:
        W.install(den, parts, Bd)
        den.load_state_dict(st["read"], strict=False)
        FV.patch_score(den, {"recent": "trained", "memory": "prior_ranking_trained_level", "empty": "trained", "own_route": "trained"}[setting])
        score = den.mem_score
    M.shortcut_loss = flow_with_levels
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
        with torch.no_grad():
            cov, ok = SD.cover_of(mem, b, t, xq, max(int(t.max()), 1))
            kind, _ = SD.kinds_of(cov, t)
            for i in range(len(b)):
                side[(int(b[i]), int(t[i]))] = kind[i].cpu().numpy()
        return out
    mem.fetch = fetch
    gen = torch.Generator(device=DEV)
    base, micro = ck["state"]["update"], SB["micro_batches_at_64"]
    # sums[kind][prev level][target level][cleanest of the last 8][moved] -> (error sum, count)
    kinds = SD.KINDS + ("hud",)
    S_ = np.zeros((len(kinds), 8, 8, 8, 2, 2))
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
            if setting == "empty":
                n_, L_ = pin["kok"].shape[:2]
                pin = FR.empty_pin((n_, L_), pin["kok"].shape[2], rel["nW"], Bd)
            if setting == "own_route":                                    # the previous cells of the trained frames: null only
                n_, L_ = pin["kok"].shape[:2]
                cok = torch.ones(n_, L_, MAP, dtype=torch.bool, device=DEV)
                for b in range(n_):
                    for j in range(P, L_):
                        if valid[b, j] and ei[b, j] >= 0 and (b, int(ts[b, j])) in side:
                            kd = torch.as_tensor(side[(b, int(ts[b, j]))] == 0, device=DEV)
                            cok[b, j, cells[kd]] = False
                pin["cellok"] = cok
            del Pc, bel
            boot = TR.bootstrap_rows(cfg, ck["world_seed"], base + u)
            for mi, rows in enumerate(np.array_split(np.arange(d["streams"]), micro)):
                den.place_input = W.select(pin, torch.as_tensor(rows, device=DEV))
                den.motion_input = motion[rows]
                torch.manual_seed(7_000_003 * u + mi)
                terms, c_new, cache_new, rec_new = TR.p1_losses(model, D.select(chunk, rows), M.carry_rows(carry, rows), cache[rows],
                                                                None, cfg, boot[rows], base + u, None, record[rows], None)
                M.carry_put(carry, rows, c_new)
                cache[rows], record[rows] = cache_new, rec_new
                if u <= WARM:
                    continue
                e_ = FV._CELL["p"].float().cpu().numpy()                 # [r, L, 81]
                jl = _C["j"].cpu().numpy()                               # [r, L] signal index on the k_max grid
                lev = np.clip(jl * 8 // _C["k"], 0, 7)                   # on an 8-level grid
                mv = (motion[rows].abs().sum(-1) > 0).cpu().numpy()
                cw = cells.cpu().numpy()
                for ri, b in enumerate(rows):
                    for j in range(P, e_.shape[1]):
                        if not valid[b, j] or ei[b, j] < 0 or (int(b), int(ts[b, j])) not in side:
                            continue
                        kind = side[(int(b), int(ts[b, j]))]
                        lp, lt = lev[ri, j - 1], lev[ri, j]
                        lc = lev[ri, max(0, j - 8):j].max()
                        m_ = int(mv[ri, j])
                        ew = e_[ri, j][cw]
                        for kk in range(3):
                            sel = kind == kk
                            S_[kk, lp, lt, lc, m_, 0] += ew[sel].sum(); S_[kk, lp, lt, lc, m_, 1] += sel.sum()
                        S_[3, lp, lt, lc, m_, 0] += e_[ri, j][63:].sum(); S_[3, lp, lt, lc, m_, 1] += 18
        den.place_input = den.place_sub = None
        if u % 10 == 0:
            print(setting, u, f"{(time.time() - t0) / u:.2f} s/chunk", flush=True)
    return S_


def main():
    res = {"chunks": CHUNKS, "warm": WARM, "kinds": list(SD.KINDS) + ["hud"],
           "axes": ["kind", "previous frame level (0-7, signal j/8)", "target level", "cleanest of the 8 before", "moved", "sum/count"]}
    arr = {}
    own = "own_route" in sys.argv
    if own:
        arr = dict(np.load(HERE / "context_noise.npz"))
        arr["own_route"] = run("own_route")
    else:
        for s in SETTINGS:
            arr[s] = run(s)
            torch.cuda.empty_cache()
    np.savez_compressed(HERE / "context_noise.npz", **arr)
    SET = list(arr)
    mean = lambda a, ax: a[..., 0].sum(ax) / np.maximum(a[..., 1].sum(ax), 1)
    summ = {}
    for s in SET:
        a = arr[s]
        summ[s] = {
            "by_previous_level": {kn: mean(a[kk], (1, 2, 3)).tolist() for kk, kn in enumerate(res["kinds"])},
            "by_moved": {kn: mean(a[kk], (0, 1, 2)).tolist() for kk, kn in enumerate(res["kinds"])},
            "by_cleanest_of_8": {kn: mean(a[kk], (0, 1, 3)).tolist() for kk, kn in enumerate(res["kinds"])},
            "by_target_level": {kn: mean(a[kk], (0, 2, 3)).tolist() for kk, kn in enumerate(res["kinds"])},
            "counts_by_previous_level": {kn: a[kk][..., 1].sum((1, 2, 3)).tolist() for kk, kn in enumerate(res["kinds"])}}
    res["summary"] = summ
    (HERE / "context_noise.json").write_text(json.dumps(res, indent=1) + "\n")
    for s in SET:
        print(s, json.dumps({k: [round(x, 4) for x in v] for k, v in summ[s]["by_previous_level"].items()}))


if __name__ == "__main__":
    main()
