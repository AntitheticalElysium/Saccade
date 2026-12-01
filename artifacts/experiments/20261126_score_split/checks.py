"""Engineering checks for the score split (PLAN.md step 1), on the continued world's training path (two chunks, no
update):
1. **forward:** the read with the split equals the read without it (fused and explicit forms);
2. **routing:** with the split, the loss on cells that aren't memory's job moves the score only through its level. Its
   gradient on the score is equal across a drawn frame's fetched frames, while the memory cells' isn't;
3. **mask:** the fetch's memory-cell mask equals score_diag.kinds_of's 'memory' on the same frames.

    MAMBA_DETERMINISTIC=1 LOC_DEVICE=cuda JAX_PLATFORMS=cpu PYTHONPATH=$PWD .venv/bin/python \
        -m artifacts.experiments.20261126_score_split.checks
"""
import importlib, json
from pathlib import Path

import numpy as np
import torch

W = importlib.import_module("artifacts.experiments.20261126_frame_read.world")
SD = importlib.import_module("artifacts.experiments.20261126_frame_read.score_diag")
FR, PL, PR, S2, D, M, TR = W.FR, W.PL, W.PR, W.S2, W.D, W.M, W.TR
DEV, SB = W.DEV, W.SB
HERE = Path(__file__).resolve().parent
WORLD = W.HERE / "run_continued" / "denoiser_2000.pt"


def main():
    parts = PL.load()
    ck = torch.load(S2.P15, map_location=DEV, weights_only=False)
    model, cfg = S2.AI.load(S2.P15)
    d, P = cfg["data"], cfg["data"]["context_prefix"]
    for prm in model.parameters():
        prm.requires_grad_(False)
    den = model.denoiser
    Bd = W.belief_dim(cfg)
    W.install(den, parts, Bd)
    st = torch.load(WORLD, map_location=DEV, weights_only=False)
    den.load_state_dict(st["read"], strict=False); parts["calib"].load(st["calib"])
    model.gaze_forecast = None
    model.train()
    split = D.load_split(cfg)
    streams = PR.PosStreams(split["train"], d["streams"], P, seed=ck["world_seed"], targets_offsets=D.frame_offsets(split["train"]))
    streams.load_state(ck["streams"])
    spos, start = PR.label_positions(split["train"])
    carry, cache, record = ck["carry"], ck["cache"].to(DEV), ck["record"].to(DEV)
    sb = FR.ChunkMemory(parts, d["streams"], split["train"], spos, start, Bd)
    mem = sb.mem
    seen, agree = [], [0, 0]
    orig_fetch = mem.fetch

    def fetch(score, b, t, xq, belief, k, explore=0, gen=None, unc_now=None):      # check 3 on every fetch
        out = orig_fetch(score, b, t, xq, belief, k, explore, gen, unc_now)
        cov, ok = SD.cover_of(mem, b, t, xq, max(int(t.max()), 1))
        kind, _ = SD.kinds_of(cov, t)
        agree[0] += int((out["memcell"] == (kind == 1)).all(-1).sum()); agree[1] += len(b)
        return out
    mem.fetch = fetch
    with_memory = den.embed

    def embed(x, memory, fix):                                           # keep the read's real inputs (the base embedding's cells)
        if len(seen) < 3 and den.place_input is not None:
            tok, _ = type(den).embed(den, x, memory, fix)
            pin = den.place_input if den.place_input["kok"].shape[0] == tok.shape[0] else den.place_sub
            seen.append((tok[..., :W.MAP, :].detach().clone(), {k: v.clone() for k, v in pin.items()}))
        return with_memory(x, memory, fix)
    den.embed = embed
    gen = torch.Generator(device=DEV)
    base, micro = ck["state"]["update"], SB["micro_batches_at_64"]
    with torch.no_grad():
        for u in range(1, 3):
            chunk = streams.next(64)
            fr = torch.as_tensor(chunk["frames"], device=DEV); fx = torch.as_tensor(chunk["fixation"], device=DEV)
            with TR.autocast(DEV, cfg):
                Pc = model.perception(fr, fx)
            bel = W.beliefs(model, chunk, carry, cache, record, cfg, np.array_split(np.arange(d["streams"]), W.BELIEF_GROUPS), Pc)
            gen.manual_seed(SB["explore_seed"] + base + u)
            pin, motion = sb.feats(chunk, Pc, bel, den.mem_score, gen)
            boot = TR.bootstrap_rows(cfg, ck["world_seed"], base + u)
            for rows in np.array_split(np.arange(d["streams"]), micro):
                den.place_input = W.select(pin, torch.as_tensor(rows, device=DEV)); den.motion_input = motion[rows]
                terms, c_new, cache_new, rec_new = TR.p1_losses(model, D.select(chunk, rows), M.carry_rows(carry, rows), cache[rows],
                                                                None, cfg, boot[rows], base + u, None, record[rows], None)
                M.carry_put(carry, rows, c_new); cache[rows], record[rows] = cache_new, rec_new
    den.embed = with_memory
    res = {"mask_agreement": agree[0] / max(agree[1], 1), "fetches": agree[1]}
    # 1. forward, 2. routing, on the kept inputs (tiled to the read's tile size)
    fwd, rout = [], []
    cap = {}
    sc_fwd = type(den.mem_score).forward

    def score_fwd(f, belief):
        s = sc_fwd(den.mem_score, f, belief)
        if torch.is_grad_enabled():
            s.retain_grad(); cap["s"] = s
        return s
    den.mem_score.forward = score_fwd
    for prm in den.mem_score.parameters():
        prm.requires_grad_(True)
    for cell, pin in seen:
        cell, pin = cell[:, :W.TILE], {k: v[:, :W.TILE] for k, v in pin.items() if k != "frames"}
        for explicit in (False, True):
            den.mem_explicit = explicit
            outs = {}
            for sp in (False, True):
                den.score_split = sp
                with torch.no_grad(), TR.autocast(DEV, cfg):
                    outs[sp] = den.read_out(cell, pin).float()
            fwd.append({"explicit": explicit, "max_abs_difference": float((outs[True] - outs[False]).abs().max()),
                        "output_scale": float(outs[False].abs().mean())})
            den.score_split = True
            mc = torch.zeros(cell.shape[:3], dtype=torch.bool, device=DEV)
            mc[:, :, den.mem_cells] = pin["memcell"]
            fok = pin["fok"]
            R = torch.randn(cell.shape[:3] + (den.W,), device=DEV, generator=torch.Generator(device=DEV).manual_seed(1))
            for name, sel in (("other_cells", ~mc), ("memory_cells", mc)):
                with TR.autocast(DEV, cfg):
                    o = den.read_out(cell, pin).float()
                loss = (o * R * sel[..., None]).sum()
                loss.backward()
                g = cap["s"].grad.float()                                # [b, t, K]
                valid = fok & (sel.any(-1, keepdim=True))
                spread = []
                for i in range(g.shape[0]):
                    for j in range(g.shape[1]):
                        v = g[i, j][valid[i, j]]
                        if len(v) > 1:
                            spread.append(float(v.std() / (v.abs().mean() + 1e-30)))
                rout.append({"explicit": explicit, "loss_on": name, "gradient_spread_across_frames_median": float(np.median(spread)) if spread else None,
                             "gradient_mean_abs": float(g[valid].abs().mean())})   # nonzero: the level does receive the signal
                den.mem_score.zero_grad(set_to_none=True)
    den.mem_explicit = False; den.score_split = False
    res["forward"], res["routing"] = fwd, rout
    (HERE / "checks.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
