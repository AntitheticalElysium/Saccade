"""Engineering checks of the frame read before any training (PLAN.md, step 1). Each guards one way the build could be
wrong without any reading showing it:

  masks     the facts' view and entering shares (from the codes, through relations()) equal the true positions' counts,
            and the glimpse's;
  coverage  the gate: with the score as it starts (its prior), the top 4 fetched frames show the place of >= 0.95 of
            revisit cells (held-out TRAIN 270-279 and 12 panel episodes, as 20261125's gate 2);
  fused     the fused attention (training's) equals the explicit one (the reference, and the readings' capture), in
            outputs and gradients, in fp32 and under bf16 autocast;
  rotary    the read's output depends on the location codes only through their differences (a common code offset
            changes nothing; moving the drawn view alone does);
  belief    the memory tokens the pre-pass gives the frame score equal those p1_losses gives the denoiser;
  paths     training's ChunkMemory and the readings' run_lanes fetch the same frames with the same facts on stage B's own
            first chunks (the 11-26 lesson: compare the training path against the readings path directly).

    MAMBA_DETERMINISTIC=1 LOC_DEVICE=cuda JAX_PLATFORMS=cpu PYTHONPATH=$PWD .venv/bin/python \
        artifacts/experiments/20261126_frame_read/checks.py masks | coverage | rotary | belief | paths
"""
import importlib, json, sys, time

import numpy as np
import torch

W = importlib.import_module("artifacts.experiments.20261126_frame_read.world")
FR, PL, LM, PR, S2, D, M, TR = W.FR, W.PL, W.LM, W.PR, W.S2, W.D, W.M, W.TR
DEV, MAP, RD = W.DEV, W.MAP, W.RD
OUT = W.HERE / "checks.json"


def save(name, res):
    allr = json.loads(OUT.read_text()) if OUT.exists() else {}
    allr[name] = res
    OUT.write_text(json.dumps(allr, indent=1, default=float) + "\n")
    print(name, json.dumps(res, default=float), flush=True)


def gate_episodes():
    data, panel = PL.train_data(), torch.load(LM.DATA / "tokens_panel.pt")
    return data[270:280] + panel[:12]


def true_masks(parts):
    K = np.stack([LM.KR[:MAP].numpy(), LM.KC[:MAP].numpy()], -1).astype(np.int64)
    world = parts["calib"].world[:MAP].cpu().numpy().astype(bool)
    Kw = K[world]
    kset = {tuple(v) for v in Kw}
    cache = {}

    def cover(dx):
        """The drawn view's world cells a view displaced by dx (drawn minus stored) shows, as a bool vector."""
        key = (int(dx[0]), int(dx[1]))
        if key not in cache:
            cache[key] = np.array([(int(a) + key[0], int(b) + key[1]) in kset for a, b in Kw])
        return cache[key]
    return cover, K, world


def masks():
    parts = PL.load()
    cover, K, world = true_masks(parts)
    wc = np.nonzero(world)[0]
    kw = {tuple(v) for v in K[world]}
    rng = np.random.default_rng(0)
    tot = {"pairs": 0, "view_equal": 0, "entering_equal": 0, "glimpse_view_equal": 0}
    for e in gate_episodes()[:8]:
        X = torch.cumsum(PL.sensed(e), 0).round().long().numpy()
        ask = set(rng.choice(np.arange(1, e["T"] + 1), min(40, e["T"]), replace=False).tolist())
        win = M.window(torch.as_tensor(e["fix"])).numpy()

        def hook(mem, tt, x, active):
            t = int(tt[0])
            if t not in ask:
                return
            f_, ok = mem.facts(torch.zeros(1, dtype=torch.long, device=DEV), tt[:1], x[:1], t)
            f_ = f_[0].cpu().numpy()
            prev = cover(X[t] - X[t - 1])
            for f in range(t):
                cv = cover(X[t] - X[f])
                gv = sum(1 for c in win[f] if c < MAP and world[c] and tuple(X[f] + K[c] - X[t]) in kw) / 9
                tot["pairs"] += 1
                tot["view_equal"] += int(round(f_[f, 1] * len(wc)) == cv.sum())
                tot["entering_equal"] += int(round(f_[f, 0] * len(wc)) == (cv & ~prev).sum())
                tot["glimpse_view_equal"] += int(abs(f_[f, 3] - gv) < 1e-6)
        FR.run_lanes(parts, [e], hook=hook)
    res = tot | {k + "_share": tot[k] / max(tot["pairs"], 1) for k in ("view_equal", "entering_equal", "glimpse_view_equal")}
    res["pass"] = all(res[k + "_share"] == 1.0 for k in ("view_equal", "entering_equal", "glimpse_view_equal"))
    save("masks", res)


def coverage():
    parts = PL.load()
    cover, K, world = true_masks(parts)
    score = FR.FrameScore(1024).to(DEV).eval()                           # as it starts: its prior (the MLP's output is zero)
    kw = {tuple(v) for v in K[world]}
    hits = {4: 0, 8: 0}; n = 0
    by_gap = {g: [0, 0] for g in ("2-16", "17-64", "65+")}
    eps = gate_episodes()
    t0 = time.time()
    for g0 in range(0, len(eps), 8):
        grp = eps[g0:g0 + 8]
        B = len(grp)
        XT = [torch.cumsum(PL.sensed(e), 0).round().long().numpy() for e in grp]
        last = [dict() for _ in range(B)]

        def hook(mem, tt, x, active):
            nonlocal n
            t = int(tt[0])
            if t == 0:
                return
            lanes = [b for b in range(B) if bool(active[b])]
            bl = torch.tensor(lanes, device=DEV)
            outs = {k: mem.fetch(score, bl, tt[bl], x[bl], torch.zeros(len(lanes), 1024, device=DEV), k) for k in (4, 8)}
            for i, b in enumerate(lanes):
                now, prev = XT[b][t] + K, {tuple(v) for v in XT[b][t - 1] + K}
                for c in range(MAP):
                    pc = tuple(now[c])
                    if not world[c] or pc in prev or pc not in last[b]:
                        continue
                    n += 1
                    gap = t - last[b][pc]
                    band = "2-16" if gap <= 16 else "17-64" if gap <= 64 else "65+"
                    for k, o in outs.items():
                        fr_, fo_ = o["frames"][i].cpu().numpy(), o["fok"][i].cpu().numpy()
                        h = any(ok and tuple(np.array(pc) - XT[b][f]) in kw for f, ok in zip(fr_, fo_))
                        hits[k] += int(h)
                        if k == 4:
                            by_gap[band][0] += int(h); by_gap[band][1] += 1

        def post(mem, tt, active):
            t = int(tt[0])
            for b in range(B):
                if bool(active[b]):
                    for c in range(MAP):
                        if world[c]:
                            last[b][tuple(XT[b][t] + K[c])] = t
        FR.run_lanes(parts, grp, hook=hook, post_hook=post)
    res = {"revisit_cells": n, "coverage_top4": hits[4] / n, "coverage_top8": hits[8] / n,
           "top4_by_gap": {g: v[0] / max(v[1], 1) for g, v in by_gap.items()}, "cells_by_gap": {g: v[1] for g, v in by_gap.items()},
           "seconds": time.time() - t0}
    res["pass"] = res["coverage_top4"] >= 0.95
    save("coverage", res)


def rotary():
    model, cfg = S2.AI.load(S2.P15)
    parts = PL.load()
    den = model.denoiser
    W.install(den, parts, W.belief_dim(cfg))
    g = torch.Generator(device=DEV).manual_seed(0)
    with torch.no_grad():                                                # a read whose output isn't zero, map not the identity
        den.mem_out.weight.normal_(0, 0.02, generator=g); den.mem_place[:, 1].normal_(0, 0.3, generator=g)
        den.mem_rel.weight.add_(torch.randn(W.PH, W.PH, device=DEV, generator=g) * 0.2)
        den.mem_score.out.weight.normal_(0, 0.1, generator=g)
    e = gate_episodes()[10]
    bel = torch.randn(e["T"] + 1, 1024, device=DEV, generator=g).half()
    got = {}

    def hook(mem, tt, x, active):
        t = int(tt[0])
        if t in (60, 120):
            got[t] = mem.fetch(den.mem_score, torch.zeros(1, dtype=torch.long, device=DEV), tt[:1], x[:1], bel[t][None], 4)
    FR.run_lanes(parts, [e], hook=hook)
    cell = torch.randn(1, 1, MAP, den.W, device=DEV, generator=g)
    res = {}
    for t, pin in got.items():
        pin = W.add_time({k: v for k, v in pin.items()})
        delta = torch.rand(W.PH, device=DEV, generator=g) * 100
        moved = dict(pin, xq=pin["xq"] + delta, fth=pin["fth"] + delta)
        only = dict(pin, xq=pin["xq"] + parts["code"].step(torch.tensor([2.0, 0.0], device=DEV)))
        with torch.no_grad():
            a, b, c = den.read_out(cell, pin), den.read_out(cell, moved), den.read_out(cell, only)
        res[str(t)] = {"output_scale": float(a.abs().max()), "common_offset_max_diff": float((a - b).abs().max()),
                       "drawn_view_moved_max_diff": float((a - c).abs().max())}
    res["pass"] = all(v["common_offset_max_diff"] <= 1e-3 * v["output_scale"] and v["drawn_view_moved_max_diff"] >= 1e-2 * v["output_scale"]
                      for v in res.values())
    save("rotary", res)


def fused():
    model, cfg = S2.AI.load(S2.P15)
    parts = PL.load()
    den = model.denoiser
    W.install(den, parts, W.belief_dim(cfg))
    g = torch.Generator(device=DEV).manual_seed(0)
    with torch.no_grad():
        den.mem_out.weight.normal_(0, 0.02, generator=g); den.mem_place[:, 1].normal_(0, 0.3, generator=g)
        den.mem_null.normal_(0, 0.5, generator=g); den.mem_score.out.weight.normal_(0, 0.3, generator=g)
    e = gate_episodes()[10]
    bel = torch.randn(e["T"] + 1, 1024, device=DEV, generator=g).half()
    got = []

    def hook(mem, tt, x, active):
        t = int(tt[0])
        if t in (5, 60, 120, 200):
            got.append(mem.fetch(den.mem_score, torch.zeros(1, dtype=torch.long, device=DEV), tt[:1], x[:1], bel[t][None], 8))
    FR.run_lanes(parts, [e], hook=hook)
    pin = W.add_time({k: torch.cat([o[k] for o in got]) for k in got[0]})    # 4 frames as a batch of 4
    pin["cellok"] = torch.rand(4, 1, MAP, device=DEV, generator=g) > 0.2
    pin["kok"][0, 0, 6:] = False                                          # a frame with absent slots
    cell = torch.randn(4, 1, MAP, den.W, device=DEV, generator=g)
    prm = [den.mem_score.prior, den.mem_place, den.mem_kv[0].weight, den.mem_q.weight, den.mem_null, den.mem_rel.weight]
    res = {}
    for name, ac in (("fp32", False), ("bf16", True)):
        outs, grads = [], []
        for explicit in (True, False):
            den.mem_explicit = explicit
            den.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=ac):
                o = den.read_out(cell, pin)
            o.float().square().sum().backward()
            outs.append(o.detach().float()); grads.append([p.grad.detach().float().clone() for p in prm])
        den.mem_explicit = False
        scale = float(outs[0].abs().max())
        res[name] = {"output_scale": scale, "output_max_diff": float((outs[0] - outs[1]).abs().max()),
                     "grad_rel_diff_max": max(float((a - b).norm() / max(float(a.norm()), 1e-12)) for a, b in zip(*grads))}
    res["pass"] = res["fp32"]["output_max_diff"] <= 1e-4 * res["fp32"]["output_scale"] and res["fp32"]["grad_rel_diff_max"] <= 1e-3 \
        and res["bf16"]["output_max_diff"] <= 0.05 * res["bf16"]["output_scale"] and res["bf16"]["grad_rel_diff_max"] <= 0.05
    save("fused", res)


def stage_b_setup():
    parts = PL.load()
    ck = torch.load(S2.P15, map_location=DEV, weights_only=False)
    model, cfg = S2.AI.load(S2.P15)
    for prm in model.parameters():
        prm.requires_grad_(False)
    den = model.denoiser
    Bd = W.belief_dim(cfg)
    W.install(den, parts, Bd)
    model.gaze_forecast = None
    d, P = cfg["data"], cfg["data"]["context_prefix"]
    split = D.load_split(cfg)
    streams = PR.PosStreams(split["train"], d["streams"], P, seed=ck["world_seed"], targets_offsets=D.frame_offsets(split["train"]))
    streams.load_state(ck["streams"])
    spos, start = PR.label_positions(split["train"])
    return parts, ck, model, cfg, den, Bd, split, streams, spos, start


def belief():
    parts, ck, model, cfg, den, Bd, split, streams, spos, start = stage_b_setup()
    model.train(); den.checkpoint = cfg["p1"]["activation_checkpointing"]
    carry, cache, record = ck["carry"], ck["cache"].to(DEV), ck["record"].to(DEV)
    res = []
    for u in range(2):
        chunk = streams.next(64)
        fr = torch.as_tensor(chunk['frames'], device=DEV); fx = torch.as_tensor(chunk['fixation'], device=DEV)
        with torch.no_grad(), TR.autocast(DEV, cfg):
            Pall = model.perception(fr, fx)
        bel = W.beliefs(model, chunk, carry, cache, record, cfg, np.array_split(np.arange(cfg['data']['streams']), W.BELIEF_GROUPS), Pall).float().cpu()
        den.seen_memory = []
        boot = TR.bootstrap_rows(cfg, ck["world_seed"], ck["state"]["update"] + u + 1)
        for rows in np.array_split(np.arange(cfg["data"]["streams"]), W.SB["micro_batches_at_64"]):
            with torch.no_grad():
                terms, c_new, cache_new, rec_new = TR.p1_losses(model, D.select(chunk, rows), M.carry_rows(carry, rows), cache[rows],
                                                                None, cfg, boot[rows], ck["state"]["update"] + u + 1, None, record[rows], None)
            M.carry_put(carry, rows, c_new)
            cache[rows], record[rows] = cache_new, rec_new
            seen = den.seen_memory[-1]
            dif = (seen - bel[rows]).abs()
            res.append({"update": u, "rows": rows.tolist(), "max_abs_diff": float(dif.max()), "scale": float(seen.abs().max()),
                        "mean_abs_diff": float(dif.mean())})
        den.seen_memory = None
    out = {"micro_batches": res, "max_abs_diff": max(r["max_abs_diff"] for r in res), "scale": max(r["scale"] for r in res)}
    out["pass"] = out["max_abs_diff"] <= 0.02 * out["scale"]
    save("belief", out)


def paths(chunks=40):
    """Stage B's own first chunks through ChunkMemory (explore off: the top 8 only, deterministic), recording per frame
    the inputs and what was fetched, against run_lanes + fetch on the same inputs for lanes whose episode starts inside
    the window. The score is given a random output layer so that every fact and the belief move it."""
    parts, ck, model, cfg, den, Bd, split, streams, spos, start = stage_b_setup()
    model.eval()
    g = torch.Generator(device=DEV).manual_seed(1)
    with torch.no_grad():
        den.mem_score.out.weight.normal_(0, 0.5, generator=g)
        den.mem_score.facts.weight.normal_(0, 0.5, generator=g)
    carry, cache, record = ck["carry"], ck["cache"].to(DEV), ck["record"].to(DEV)
    n, CAP = cfg["data"]["streams"], 400
    sb = FR.ChunkMemory(parts, n, split["train"], spos, start, Bd)
    rec = [dict() for _ in range(n)]
    started = [dict() for _ in range(n)]
    for u in range(chunks):
        chunk = streams.next(64)
        fr = torch.as_tensor(chunk["frames"], device=DEV); fx = torch.as_tensor(chunk["fixation"], device=DEV)
        with torch.no_grad(), TR.autocast(DEV, cfg):
            Pc = model.perception(fr, fx)
        bel = W.beliefs(model, chunk, carry, cache, record, cfg, np.array_split(np.arange(n), W.BELIEF_GROUPS), Pc)
        pin, _ = sb.feats(chunk, Pc, bel, den.mem_score, None, k=RD["frames_in_training"], explore=0)
        boot = TR.bootstrap_rows(cfg, ck["world_seed"], ck["state"]["update"] + u + 1)
        for rows in np.array_split(np.arange(n), W.SB["micro_batches_at_64"]):   # advance the belief's state as training does
            with torch.no_grad():
                den.place_input = W.select(pin, torch.as_tensor(rows, device=DEV)); den.motion_input = None
                _, c_new, cache_new, rec_new = TR.p1_losses(model, D.select(chunk, rows), M.carry_rows(carry, rows), cache[rows],
                                                            None, cfg, boot[rows], ck["state"]["update"] + u + 1, None, record[rows], None)
            M.carry_put(carry, rows, c_new); cache[rows], record[rows] = cache_new, rec_new
        den.place_input = None
        ei, ts, valid = chunk["ep_index"], chunk["ts"], chunk["valid"]
        for b in range(n):
            for j in range(ei.shape[1]):
                if not valid[b, j] or ei[b, j] < 0:
                    continue
                e, t = int(ei[b, j]), int(ts[b, j])
                if t == 0:
                    started[b].setdefault(e, True)
                if e not in started[b] or t > CAP or (e, t) in rec[b]:
                    continue
                rec[b][(e, t)] = {"p": Pc.p[b, j].float().cpu(), "v": Pc.v[b, j].float().cpu(), "g": Pc.g[b, j].float().cpu(),
                                  "fix": torch.as_tensor(chunk["fixation"][b, j]).long(), "prev_action": int(chunk["prev_action"][b, j]),
                                  "bel": bel[b, j].cpu(), "frames": pin["frames"][b, j].cpu(), "fok": pin["fok"][b, j].cpu(),
                                  "facts": pin["facts"][b, j].cpu()}
    lanes = []
    for b in range(n):
        for e in started[b]:
            ts_ = sorted(t for (ee, t) in rec[b] if ee == e)
            T = 0
            while T + 1 in ts_:
                T += 1
            if T >= 64:
                lanes.append((b, e, T)); break
    lanes = lanes[:8]
    eps_d = []
    for b, e, T in lanes:
        rows = [rec[b][(e, t)] for t in range(T + 1)]
        ed = {k: torch.stack([torch.as_tensor(r[k]) for r in rows]) for k in ("p", "v", "g", "fix")}
        ed["prev_action"] = torch.tensor([r["prev_action"] for r in rows])
        ed["pos"] = spos[start[e]:start[e] + T + 1].astype(np.int64)
        eps_d.append(ed)
    bels = [torch.stack([rec[b][(e, t)]["bel"] for t in range(T + 1)]) for b, e, T in lanes]
    got = [dict() for _ in lanes]

    def hook(mem, tt, x, active):
        t = int(tt[0])
        if t == 0:
            return
        ls = [i for i in range(len(lanes)) if bool(active[i])]
        bl = torch.tensor(ls, device=DEV)
        o = mem.fetch(den.mem_score, bl, tt[bl], x[bl], torch.stack([bels[i][t] for i in ls]).to(DEV), RD["frames_in_training"])
        for k, i in enumerate(ls):
            got[i][t] = (o["frames"][k].cpu(), o["fok"][k].cpu(), o["facts"][k].cpu())
    FR.run_lanes(parts, eps_d, hook=hook)
    tot = {"frames": 0, "fetched_set_differs": 0, "order_differs": 0, "facts_max_abs_diff": 0.0}
    for i, (b, e, T) in enumerate(lanes):
        for t in range(1, T + 1):
            r = rec[b][(e, t)]
            fa, oka, fca = r["frames"], r["fok"], r["facts"]
            fb, okb, fcb = got[i][t]
            tot["frames"] += 1
            sa, sb_ = set(fa[oka].tolist()), set(fb[okb].tolist())
            tot["fetched_set_differs"] += int(sa != sb_)
            tot["order_differs"] += int(fa[oka].tolist() != fb[okb].tolist())
            if sa == sb_:
                tot["facts_max_abs_diff"] = max(tot["facts_max_abs_diff"], float((fca[oka] - fcb[okb]).abs().max()) if oka.any() else 0.0)
    res = {"chunks": chunks, "lanes": [(b, e, T) for b, e, T in lanes]} | tot
    res["fetched_set_differs_share"] = tot["fetched_set_differs"] / max(tot["frames"], 1)
    res["pass"] = res["fetched_set_differs_share"] <= 0.01
    save("paths", res)


if __name__ == "__main__":
    {"masks": masks, "coverage": coverage, "rotary": rotary, "fused": fused, "belief": belief, "paths": paths}[sys.argv[1]]()
