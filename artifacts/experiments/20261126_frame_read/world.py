"""The frame read's world side (AGENT.md decision 6 point 5, revised 11-26): the read and the committed motion installed in
P1.5's denoiser, stage B (20261125's recipe), and the readings (PLAN.md).

The read: each map cell attends over the fetched frames' world cells and a null slot (4 heads). A logit is the content
part (the cell's token against the stored cell's content, 16 per head) plus the place part (rotary: the drawn cell's and
the stored cell's location codes through a learned linear map, then a learned amplitude and phase per head and phase,
starting at stage A's similarity over its temperature) plus the stored frame's score (frames.FrameScore, recomputed here
with gradient from the facts the fetch saw). Values are content only. The committed motion is added to the
conditioning beside the command (kept from 20261125).

    MAMBA_DETERMINISTIC=1 LOC_DEVICE=cuda JAX_PLATFORMS=cpu PYTHONPATH=$PWD .venv/bin/python -m \
        artifacts.experiments.20261126_frame_read.world smoke | train | reading1 2000 | reading4 2000
"""
from collections import defaultdict
import dataclasses, importlib, json, os, sys, time

import numpy as np
import torch
import torch.nn as nn
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.checkpoint import checkpoint

FR = importlib.import_module("artifacts.experiments.20261126_frame_read.frames")
OW = importlib.import_module("artifacts.experiments.20261125_place_memory.world")
PL, LM, PR, S2, D, M = FR.PL, FR.LM, FR.PR, FR.S2, FR.D, FR.M
TR, S, PM, B_ = LM.TR, LM.S, LM.PM, LM.B
HERE, DEV, CFG, RD = FR.HERE, FR.DEV, FR.CFG, FR.RD
RUN = HERE / "run"
MAP, NCELL, PH = FR.MAP, FR.NCELL, FR.PH
SB = CFG["stage_b"]
LANES = SB["lanes_in_readings"]
TILE = CFG["engineering"]["read_tile_frames"]
SHIFT = tuple(int(v) for v in LM.SHIFT)                               # the identity swap: 3 rows away (world cells)
CMD = OW.CMD
BELIEF_GROUPS = CFG["engineering"]["belief_groups"]
SDPA_KERNELS = lambda: sdpa_kernel([SDPBackend.CUDNN_ATTENTION, SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH],
                                   set_priority=True)                     # engineering: cuDNN's is the fastest at these shapes


def belief_dim(cfg):
    return cfg["denoiser"]["memory_tokens"] * cfg["denoiser"]["width"]


def install(den, parts, Bd):
    """The read, the frame score and the committed motion, installed in the denoiser (their outputs start at zero)."""
    nh, hd, kvh = RD["heads"], RD["head_dim"], RD["kv_hidden"]
    dev = next(den.parameters()).device
    rel = FR.relations(parts)
    den.register_buffer("mem_psi", parts["code"].psi.detach().float().clone().to(dev), persistent=False)
    den.register_buffer("mem_cells", rel["cells"].clone().to(dev), persistent=False)
    den.register_buffer("mem_world", PL.tables(parts)["world"][:MAP].clone().to(dev), persistent=False)
    den.mem_score = FR.FrameScore(Bd).to(dev)
    den.mem_rel = nn.Linear(PH, PH, bias=False).to(dev)
    with torch.no_grad():
        den.mem_rel.weight.copy_(torch.eye(PH, device=dev))
    place = torch.zeros(nh, 2, PH)
    place[:, 0] = 1.0 / (PL.CFG["code"]["temperature"] * PH)           # stage A's similarity over its temperature
    den.mem_place = nn.Parameter(place.to(dev))
    den.mem_kv = nn.Sequential(nn.Linear(FR.CONTENT, kvh), nn.GELU(), nn.Linear(kvh, 2 * nh * hd)).to(dev)
    den.mem_q = nn.Linear(den.W, nh * hd).to(dev)
    den.mem_null = nn.Parameter(torch.zeros(2 * nh * hd, device=dev))
    den.mem_out = nn.Linear(nh * hd, den.W).to(dev)
    nn.init.zeros_(den.mem_out.weight); nn.init.zeros_(den.mem_out.bias)
    den.place_input, den.place_sub, den.capture = None, None, None
    den.mem_explicit = False                                             # checks: the explicit attention (the fused one's reference)
    embed = den.embed

    def read_one(cell, pin):
        """cell [b, t, MAP, W]; pin [b, t, ...] -> the read's contribution [b, t, MAP, W]."""
        kok, fok = pin["kok"], pin["fok"]
        b, t, K, nW = kok.shape
        cellok = den.mem_world.expand(b, t, -1) & (pin["cellok"] if "cellok" in pin else True)
        s = den.mem_score(pin["facts"], pin["belief"])                  # [b, t, K]
        if "gumbel" in pin:                                              # 20261127_gumbel_fetch: the fetch's relaxed top-k mask
            s = s + den.fetch_mask(pin)                                  # log M (Gumbel Reranking eq. 7); absent: unchanged
        split = getattr(den, "score_split", False)
        if split:
            # decision 6, revised 11-26 (the user): the score's ranking (which frames) learns only from memory cells, its
            # level (the mean over the fetched frames: the gate against the null, whether to read at all) from every cell.
            # The forward is unchanged and exact: the score enters without gradient, and the level's and the ranking's
            # gradients enter through terms that are exactly zero in the forward (straight-through).
            fv = fok.float()
            lvl = (s * fv).sum(-1, keepdim=True) / fv.sum(-1, keepdim=True).clamp(min=1)   # [b, t, 1]
            rank = s - lvl
            mc = torch.zeros(b, t, cell.shape[2], dtype=torch.bool, device=s.device)
            mc[:, :, den.mem_cells] = pin["memcell"]                     # [b, t, MAP] the drawn cells that are memory's job
        q = den.mem_q(cell).unflatten(-1, (nh, hd))                      # [b, t, MAP, nh, hd]
        k_, v_ = den.mem_kv(pin["content"].to(cell.dtype)).unflatten(-1, (2, nh, hd)).unbind(-3)   # [b, t, K, nW, nh, hd]
        with torch.autocast(device_type=cell.device.type, enabled=False):
            pq = den.mem_rel(pin["xq"].float()[..., None, :] + den.mem_psi[:MAP])            # [b, t, MAP, PH]
            pk = den.mem_rel(pin["fth"].float()[..., None, :] + den.mem_psi[den.mem_cells])  # [b, t, K, nW, PH]
            A, Bc = den.mem_place.unbind(1)
            cq, sq = pq.cos()[..., None, :], pq.sin()[..., None, :]
            Qp = torch.cat([A * cq + Bc * sq, A * sq - Bc * cq], -1)    # [b, t, MAP, nh, 2 PH]
            Kp = torch.cat([pk.cos(), pk.sin()], -1)                     # [b, t, K, nW, 2 PH]
        nk, nv = den.mem_null.unflatten(-1, (2, nh, hd))
        if den.mem_explicit or den.capture is not None:
            lp = torch.einsum("btchp,btknp->btchkn", Qp, Kp)             # A cos(dphi) + B sin(dphi), summed over phases
            lc = torch.einsum("btchd,btknhd->btchkn", q, k_).float() / hd ** 0.5
            if split:
                s_eff = (s.detach() + (lvl - lvl.detach()))[:, :, None] + mc[..., None].float() * (rank - rank.detach())[:, :, None]   # [b, t, MAP, K]
                logit = lc + lp + s_eff.float()[:, :, :, None, :, None]
            else:
                logit = lc + lp + s.float()[:, :, None, None, :, None]
            ok = kok[:, :, None, None] & cellok[:, :, :, None, None, None]
            rk = getattr(den, "route_k", 0)
            if rk and K > rk:                                            # 20261127_gumbel_fetch/pool_audit: per-cell routing (Mixture of
                aff = (lc + lp).float().masked_fill(~ok, -1e4)           # Contexts): each drawn cell keeps its top-rk frames by the read's
                fs = aff.logsumexp(-1).mean(3)                           # own content + place affinity [b, t, MAP, K]; needs mem_explicit
                keep = torch.zeros_like(fs, dtype=torch.bool).scatter_(-1, fs.topk(rk, -1).indices, True)
                ok = ok & keep[:, :, :, None, :, None]
            logit = logit.masked_fill(~ok, -1e4).flatten(-2)             # [b, t, MAP, nh, K nW]
            ln = torch.einsum("btchd,hd->btch", q, nk.to(q.dtype)).float() / hd ** 0.5
            att = torch.cat([logit, ln[..., None]], -1).softmax(-1)
            if den.capture is not None:                                  # readings: what the read weighed (heads averaged)
                with torch.no_grad():
                    a = att.float().mean(3)                              # [b, t, MAP, K nW + 1]
                    fw = a[..., :-1].unflatten(-1, (K, nW))
                    den.capture.update({"null": a[..., -1].cpu(), "frame_weight": fw.sum(-1).cpu(), "top": a[..., :-1].argmax(-1).cpu()})
        if den.mem_explicit:
            o = torch.einsum("btchn,btnhd->btchd", att[..., :-1].to(v_.dtype), v_.flatten(2, 3)) + att[..., -1:].to(v_.dtype) * nv.to(v_.dtype)
        else:
            # the same attention in one fused kernel: a single dot product carries the content part (over sqrt(hd)),
            # the place part, the frame score (a constant query component against the score) and the masks (-1e4 on a
            # component the null key doesn't have); the logits are never materialised. Queries and keys are written once,
            # in the kernel's layout [b t, nh, n, E].
            C, N, S_ = q.shape[2], b * t, K * nW + 1
            E0 = hd + 2 * PH + (4 if split else 2)
            E = (E0 + 7) // 8 * 8
            dt = q.dtype if q.dtype in (torch.bfloat16, torch.float16) else torch.float32
            Q = q.new_zeros(N, nh, C, E, dtype=dt)
            Q[..., :hd] = (q.float() / hd ** 0.5).to(dt).flatten(0, 1).transpose(1, 2)
            Q[..., hd:hd + 2 * PH] = Qp.to(dt).flatten(0, 1).transpose(1, 2)
            Q[..., hd + 2 * PH] = 1
            Q[..., hd + 2 * PH + 1] = (~cellok).to(dt).flatten(0, 1)[:, None]
            if split:                                                    # the ranking: from memory cells, and without gradient elsewhere
                Q[..., hd + 2 * PH + 2] = 1                                  # the level's gradient, from every cell
                Q[..., hd + 2 * PH + 3] = mc.to(dt).flatten(0, 1)[:, None]   # the ranking's, from memory cells only
            Kt = q.new_zeros(N, nh, S_, E, dtype=dt)
            Kt[:, :, :-1, :hd] = k_.to(dt).flatten(2, 3).flatten(0, 1).transpose(1, 2)
            Kt[:, :, :-1, hd:hd + 2 * PH] = Kp.to(dt).flatten(2, 3).flatten(0, 1)[:, None]
            Kt[:, :, :-1, hd + 2 * PH] = ((s.detach() if split else s).float()[..., None] - 1e4 * (~kok).float()).to(dt).flatten(2, 3).flatten(0, 1)[:, None]
            Kt[:, :, :-1, hd + 2 * PH + 1] = -1e4
            if split:
                zl, zr = (lvl - lvl.detach()).expand_as(s), rank - rank.detach()   # exactly zero in the forward
                Kt[:, :, :-1, hd + 2 * PH + 2] = zl.float()[..., None].expand(-1, -1, -1, nW).to(dt).flatten(2, 3).flatten(0, 1)[:, None]
                Kt[:, :, :-1, hd + 2 * PH + 3] = zr.float()[..., None].expand(-1, -1, -1, nW).to(dt).flatten(2, 3).flatten(0, 1)[:, None]
            Kt[:, :, -1, :hd] = nk.to(dt)
            V = torch.cat([v_.to(dt).flatten(2, 3).flatten(0, 1).transpose(1, 2), nv.to(dt)[None, :, None].expand(N, nh, 1, hd)], 2)
            with SDPA_KERNELS():
                o = torch.nn.functional.scaled_dot_product_attention(Q, Kt, V, scale=1.0)       # [b t, nh, MAP, hd]
            o = o.transpose(1, 2).unflatten(0, (b, t))
        return den.mem_out(o.flatten(-2).to(cell.dtype)).to(cell.dtype)

    def read_out(cell, pin):
        if "alt" in pin:                                                 # the identity swap: some cells read another read
            return torch.where(pin["use_alt"][..., None], read_one(cell, pin["alt"]), read_one(cell, pin))
        return read_one(cell, pin)
    den.read_out = read_out

    def tile(pin, a):
        return {k: (tile(v, a) if isinstance(v, dict) else v[:, a:a + TILE].to(DEV, non_blocking=True)) for k, v in pin.items()
                if k not in ("frames",)}

    def with_memory(x, memory, fix):
        tok, ang = embed(x, memory, fix)
        pin = den.place_input
        if pin is None:
            return tok, ang
        if pin["kok"].shape[0] != tok.shape[0]:
            pin = den.place_sub
        cell = tok[..., :MAP, :]
        grad = torch.is_grad_enabled()
        outs = []
        for a in range(0, cell.shape[1], TILE):
            c_, p_ = cell[:, a:a + TILE], tile(pin, a)
            outs.append(checkpoint(read_out, c_, p_, use_reentrant=False) if grad else read_out(c_, p_))
        return torch.cat([cell + torch.cat(outs, 1), tok[..., MAP:, :]], -2), ang
    den.embed = with_memory
    mh = CFG["motion_input"]["hidden"]
    den.mem_motion = nn.Sequential(nn.Linear(2, mh), nn.GELU(), nn.Linear(mh, den.W)).to(dev)
    nn.init.zeros_(den.mem_motion[-1].weight); nn.init.zeros_(den.mem_motion[-1].bias)
    den.motion_input, den.motion_sub = None, None
    cond = den.cond

    def with_motion(code, prev_action):
        c = cond(code, prev_action)
        mi = den.motion_input
        if mi is None:
            return c
        if mi.shape[0] != prev_action.shape[0]:
            mi = den.motion_sub
        return c + den.mem_motion(mi.float()).to(c.dtype)
    den.cond = with_motion
    loss = M.shortcut_loss

    def sub(p, r):
        return {k: (sub(v, r) if isinstance(v, dict) else v[r]) for k, v in p.items()}

    def shortcut_loss(d, x0, prev_action, memory, fix, episode, valid, sc, bootstrap, start, levels=None, noise=None):
        if getattr(d, "place_input", None) is not None:
            d.place_sub = sub(d.place_input, bootstrap)
            d.motion_sub = d.motion_input[bootstrap] if d.motion_input is not None else None
        if getattr(d, "seen_memory", None) is not None:                  # checks: the memory tokens the world was given
            d.seen_memory.append((memory[0] if isinstance(memory, tuple) else memory).detach().flatten(-2).float().cpu())
        return loss(d, x0, prev_action, memory, fix, episode, valid, sc, bootstrap, start, levels, noise)
    M.shortcut_loss = shortcut_loss


def select(pin, rows):
    return {k: (select(v, rows) if isinstance(v, dict) else v[rows]) for k, v in pin.items()}


@torch.no_grad()
def beliefs(model, chunk, carry, cache, record, cfg, groups=None, Pall=None):
    """The memory tokens the denoiser is given for every frame of the chunk [n, L, Bd], as p1_losses computes them (the
    prefix from the cache, the new frames from Mamba), before the chunk's update: the frame score's belief input. Per
    group of streams (each stream's belief is its own; the spatial history's scan over all 16 streams at 256 steps needs
    1.3 GiB). Pall: the chunk's perception already computed for the memory phase (no gradient), reused.
    Batch-dependent rounding aside (bf16; checks.py belief), this is what the denoiser is given."""
    P = cfg["data"]["context_prefix"]
    n = len(chunk["ep_index"])
    out = []
    for rows in (groups if groups is not None else [np.arange(n)]):
        t = TR.tensors(D.select(chunk, rows), DEV)
        first, fix = t["first"], t["fixation"]
        with TR.autocast(DEV, cfg):
            if Pall is None:
                Pc = model.perception(t["frames"][:, P:], fix[:, P:])
                Pp = model.perception(t["frames"][:, :P], fix[:, :P])
            else:
                rr = torch.as_tensor(rows, device=DEV)
                Pp, Pc = (M.Percept(Pall.p[rr][:, sl_], Pall.g[rr][:, sl_], Pall.v[rr][:, sl_], Pall.fix[rr][:, sl_])
                          for sl_ in (slice(None, P), slice(P, None)))
            rst = None
            if model.record is not None:
                _, rst = model.record.scan(torch.cat([model.record.input(Pp.p, Pp.g, Pp.fix), model.record.input(Pc.p, Pc.g, Pc.fix)], 1),
                                           first, record[rows])
                rst = rst[:, P:]
            emb = model.belief.percept_embed(Pc, rst)
            x = model.belief.tokens(emb, t["reward"][:, P:], t["terminated"][:, P:], t["action"][:, P:])
            seq = first[:, P:].long().cumsum(1).repeat_interleave(2, 1)
            y, _ = model.belief(x, M.carry_rows(carry, rows), seq)
            nxt = y[:, 1::2]
            b_pred = torch.cat([cache[rows].to(nxt.dtype), nxt[:, :-1]], 1) * (~first)[..., None]
            out.append(model.belief.memory(b_pred).flatten(-2).half())
    return torch.cat(out)


def train(updates=None, saves=None):
    """Stage B: the read, the frame score and the motion input fine-tuned into P1.5's denoiser on its own training
    streams (20261125's recipe), the rest of the world frozen."""
    assert os.environ.get("MAMBA_DETERMINISTIC") == "1"
    updates, saves = updates or SB["updates"], saves or tuple(SB["saves"])
    RUN.mkdir(parents=True, exist_ok=True)
    parts = PL.load()
    ck = torch.load(S2.P15, map_location=DEV, weights_only=False)
    model, cfg = S2.AI.load(S2.P15)
    d, P = cfg["data"], cfg["data"]["context_prefix"]
    for prm in model.parameters():
        prm.requires_grad_(False)
    den = model.denoiser
    Bd = belief_dim(cfg)
    install(den, parts, Bd)
    params = list(den.parameters())
    for prm in params:
        prm.requires_grad_(True)
    model.gaze_forecast = None
    model.train()
    den.checkpoint = cfg["p1"]["activation_checkpointing"]
    opt = torch.optim.AdamW(params, lr=SB["lr"], betas=tuple(cfg["optimizer"]["betas"]), eps=cfg["optimizer"]["eps"], weight_decay=0.01)
    split = D.load_split(cfg)
    streams = PR.PosStreams(split["train"], d["streams"], P, seed=ck["world_seed"], targets_offsets=D.frame_offsets(split["train"]))
    streams.load_state(ck["streams"])
    spos, start = PR.label_positions(split["train"])
    carry, cache, record = ck["carry"], ck["cache"].to(DEV), ck["record"].to(DEV)
    sb = FR.ChunkMemory(parts, d["streams"], split["train"], spos, start, Bd)
    calib = parts["calib"]
    base, micro = ck["state"]["update"], SB["micro_batches_at_64"]
    gen = torch.Generator(device=DEV)
    log, t0, losses, tmem = [], time.time(), [], 0.0
    for u in range(1, updates + 1):
        chunk = streams.next(64)
        fr = torch.as_tensor(chunk["frames"], device=DEV)
        fx = torch.as_tensor(chunk["fixation"], device=DEV)
        torch.cuda.synchronize(); tm0 = time.time()
        with torch.no_grad(), TR.autocast(DEV, cfg):
            Pc = model.perception(fr, fx)
        bel = beliefs(model, chunk, carry, cache, record, cfg, np.array_split(np.arange(d["streams"]), BELIEF_GROUPS), Pc)
        gen.manual_seed(SB["explore_seed"] + base + u)
        pin, motion = sb.feats(chunk, Pc, bel, den.mem_score, gen)
        del Pc, bel
        torch.cuda.synchronize(); tmem += time.time() - tm0
        if u % 100 == 0:                                                 # the running calibration
            sb.flush_calibration(calib); calib.fit()
        boot = TR.bootstrap_rows(cfg, ck["world_seed"], base + u)
        for grp in opt.param_groups:
            grp["lr"] = SB["lr"] * min(1.0, u / SB["warmup"])
        opt.zero_grad(set_to_none=True)
        for rows in np.array_split(np.arange(d["streams"]), micro):
            den.place_input = select(pin, torch.as_tensor(rows, device=DEV))
            den.motion_input = motion[rows]
            terms, c_new, cache_new, rec_new = TR.p1_losses(model, D.select(chunk, rows), M.carry_rows(carry, rows), cache[rows],
                                                            None, cfg, boot[rows], base + u, None, record[rows], None)
            (terms["g1"] / micro).backward()
            M.carry_put(carry, rows, c_new)
            cache[rows], record[rows] = cache_new, rec_new
            losses.append(float(terms["g1"].detach()))
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        den.place_input = den.place_sub = None
        if u == 1:
            print("peak GiB", torch.cuda.max_memory_allocated() / 2 ** 30, flush=True)
        if u % 100 == 0 or u == updates:
            sc = den.mem_score
            log.append({"update": u, "g1": float(np.mean(losses[-100 * micro:])), "read_out_norm": float(den.mem_out.weight.norm()),
                        "motion_input_norm": float(den.mem_motion[-1].weight.norm()), "score_prior": float(sc.prior),
                        "score_out_norm": float(sc.out.weight.norm()), "place_amplitude_mean": float(den.mem_place[:, 0].mean()),
                        "place_phase_part_norm": float(den.mem_place[:, 1].norm()), "rel_map_from_identity": float((den.mem_rel.weight - torch.eye(PH, device=DEV)).norm()),
                        "null_key_norm": float(den.mem_null.norm()), "steps": sb.steps, "calibration": calib.score(),
                        "memory_sec_per_update": tmem / u, "sec_per_update": (time.time() - t0) / u,
                        "peak_allocated_GiB": torch.cuda.max_memory_allocated() / 2 ** 30,
                        "peak_reserved_GiB": torch.cuda.max_memory_reserved() / 2 ** 30})
            print(json.dumps(log[-1]), flush=True)
            (RUN / "train_log.json").write_text(json.dumps(log, indent=1) + "\n")
        if u in saves:
            torch.save({"read": {k: v for k, v in den.state_dict().items()}, "update": u, "calib": calib.state()}, RUN / f"denoiser_{u}.pt")


# ---------------------------------------------------------------- readings

def load_world(update):
    model, cfg = S2.load(); S2.EV.guard()
    parts = PL.load()
    install(model.denoiser, parts, belief_dim(cfg))
    for prm in model.parameters():                                       # after install: the read's own weights too
        prm.requires_grad_(False)
    if update:
        st = torch.load(RUN / f"denoiser_{update}.pt", map_location=DEV, weights_only=False)
        model.denoiser.load_state_dict(st["read"], strict=False); parts["calib"].load(st["calib"])
    model.eval()
    return model, cfg, parts


def episode_beliefs(model, en):
    """The memory tokens the denoiser is given for each frame of a panel episode [T + 1, Bd] (from its recorded belief)."""
    with torch.no_grad():
        return model.belief.memory(en["bp"].to(DEV).float()).flatten(-2).half()


def capture(model, parts, eps, bels, want=None, shifted=None, wide=None, snap=None):
    """Panel episodes as lanes: at the `want` frames, the read's input (the top `frames` stored frames); at `shifted`
    frames the read as if 3 rows away (the identity swap's donors); at `wide` frames the read with
    `frames_in_training` frames (no sampling: the top ones); memory snapshots after `snap` frames (dream starts)."""
    den = model.denoiser
    B = len(eps)
    E = lambda x: x if x is not None else [set() for _ in range(B)]
    want, shifted, wide, snap = E(want), E(shifted), E(wide), E(snap)
    caps = [{"pin": {}, "wrong": {}, "wide": {}, "snap": {}} for _ in range(B)]
    step = lambda m: parts["code"].step(m).detach()
    cpu = lambda o, i: {k: v[i].cpu() for k, v in o.items()}

    def hook(mem, tt, x, active):
        t = int(tt[0])
        for sets, key, k, dx in ((want, "pin", RD["frames"], None), (shifted, "wrong", RD["frames"], SHIFT), (wide, "wide", RD["frames_in_training"], None)):
            lanes = [b for b in range(B) if bool(active[b]) and t in sets[b]]
            if not lanes:
                continue
            bl = torch.tensor(lanes, device=DEV)
            xq = x[bl] + (step(torch.tensor([float(dx[0]), float(dx[1])], device=DEV)) if dx is not None else 0)
            bel = torch.stack([bels[b][t] for b in lanes]).to(DEV)
            out = mem.fetch(den.mem_score, bl, tt[bl], xq, bel, k)
            for i, b in enumerate(lanes):
                caps[b][key][t] = cpu(out, i)

    def post(mem, tt, active):
        t = int(tt[0])
        for b in range(B):
            if bool(active[b]) and t in snap[b]:
                caps[b]["snap"][t] = {"TH": mem.TH[b].clone()}
    mem, _ = FR.run_lanes(parts, eps, hook=hook, post_hook=post)
    return mem, caps


def stack(pins, rep):
    """A list of per-item read inputs (dicts of tensors, possibly nested) -> one batched input, repeated per draw."""
    out = {}
    for k in pins[0]:
        if isinstance(pins[0][k], dict):
            out[k] = stack([p[k] for p in pins], rep)
        else:
            out[k] = rep(torch.stack([p[k] for p in pins]).to(DEV))
    return out


def add_time(pin):
    return {k: (add_time(v) if isinstance(v, dict) else v[:, None]) for k, v in pin.items()}


def one_step(model, cfg, R, enc, sub, rows, feat_of, motion_of, variants, captured=(), seed=20261123):
    """20261125's one-step dreams (P context frames then the next frame, 4 draws, terrain read) with the frame read;
    for the `captured` variants, what the read weighed at the drawn frame's last sampler step."""
    den = model.denoiser
    P = cfg["data"]["context_prefix"]
    dims = [tuple(enc[0][k].shape[1:]) for k in ("p", "g", "v")]
    MF, NB = 4, 16
    drawn = {v: {} for v in variants}
    weighed = {v: {} for v in captured}
    for bi in range(0, len(rows), NB):
        batch = rows[bi:bi + NB]
        rr = [(sub[e], t) for e, t in batch]
        at = lambda key, dt: torch.stack([enc[i][key][t + dt] for i, t in rr]).to(DEV)
        rep = lambda x: x.repeat_interleave(MF, 0)
        mot = lambda dt: rep(torch.stack([torch.as_tensor(motion_of(e, t + dt), dtype=torch.float32) for e, t in batch]).to(DEV))[:, None]
        rin = S.window(model, enc, rr, P - 1)
        rs = []
        for i, t in rr:
            with TR.autocast(DEV, cfg):
                rs.append(S.history(model, enc[i]["p"][:t + 1].to(DEV).float()[None])[2])
        rs = torch.cat(rs)
        for v in variants:
            g = torch.Generator(device=DEV).manual_seed(seed + bi)
            cache = den.new_cache()
            with TR.autocast(DEV, cfg):
                for dt in range(1 - P, 1):
                    den.place_input = add_time(stack([feat_of(v, e, t + dt, False) for e, t in batch], rep))
                    den.motion_input = mot(dt)
                    cache = M.context_pass(den, tuple(rep(at(k, dt)).float()[:, None] for k in ("p", "g", "v")),
                                           rep(at("prev_action", dt))[:, None],
                                           S.cond(model.belief.memory(rep(at("bp", dt)).float())[:, None], rep(rin[:, P - 1 + dt])[:, None]),
                                           rep(at("fix", dt))[:, None], cache, cfg, g)
                den.place_input = add_time(stack([feat_of(v, e, t + 1, True) for e, t in batch], rep))
                den.motion_input = mot(1)
                den.capture = {} if v in captured else None
                parts = M.sample(den, dims, rep(at("action", 0))[:, None],
                                 S.cond(model.belief.memory(rep(at("bp", 1)).float())[:, None], rep(rs)[:, None]),
                                 rep(at("fix", 1))[:, None], cache, cfg, g)
                cap, den.capture = den.capture, None
            te = B_.terrain(R, parts[0].float(), parts[2].float())[:, 0]
            for b, (e, t) in enumerate(batch):
                drawn[v][(e, t)] = te[MF * b:MF * (b + 1)]
                if cap is not None:
                    weighed[v][(e, t)] = {k: x[MF * b:MF * (b + 1), 0] for k, x in cap.items()}
        if bi % (NB * 20) == 0:
            print("batch", bi // NB, flush=True)
    den.place_input = None
    return drawn, weighed


def frames_showing(L, so, e, frames, fok, place):
    """The fetched frames (valid) whose view shows the world place, with the place's row and column in each view (true
    positions and screen layout: scoring only). The player's own cell shows no place."""
    out = []
    for f, ok in zip(frames.tolist(), fok.tolist()):
        if ok:
            p = L["s_pos"][so[e] + f].astype(int)
            dr, dc = place[0] - int(p[0]), place[1] - int(p[1])
            if -3 <= dr <= 3 and -4 <= dc <= 4 and (dr, dc) != (0, 0):
                out.append((f, dr + 3, dc + 4))
    return out


def stored_place(L, so, e, frames, fok, top, nW, cells):
    """The world place of the stored cell the read weighed most (top: index into the K x nW cells), or None."""
    k, i = top // nW, top % nW
    if not bool(fok[k]):
        return None
    pos = L["s_pos"][so[e] + int(frames[k])].astype(int)
    c = int(cells[i])
    return (int(pos[0] + LM.KR[c]), int(pos[1] + LM.KC[c]))


def reading1(update, smoke=False):
    """Reading 1 (revisits, the sense present) with the empty and wrong-donor controls, reading 6 (the identity swap),
    the read with 8 frames (training's count), and the read's own account: whether the fetched frames show the drawn
    cell's place, where the read put its weight, the null's share, and the fetched frames every drawn cell weighed below
    the null."""
    model, cfg, parts = load_world(update)
    R = S2.load_readers(model, cfg)
    L, so, eps, rows, sub, enc = LM.panel(model, cfg, smoke)
    P = cfg["data"]["context_prefix"]
    rterr = {e: PM.real_terrain(R, enc[sub[e]]) for e in eps}
    new = {(e, t): LM.entering(L, so, e, t) for e, t in rows}
    motion_of = lambda e, t: (L["s_pos"][so[e] + t] - L["s_pos"][so[e] + t - 1]) if t > 0 else np.zeros(2)
    rel = FR.relations(parts)
    nW, cells = rel["nW"], rel["cells"].cpu()
    cur = {}

    def feat_of(v, e, t, drawn):
        if v == "wide":
            return cur[e]["wide"][t]
        f = cur[e]["pin"][t]
        if v == "correct" or not drawn:
            return f
        m = torch.as_tensor(new[(e, t - 1)])
        if v == "empty":
            return dict(f, cellok=~m)
        return dict(f, alt=cur[e]["wrong"][t], use_alt=m)                # wrong: the entering cells read 3 rows away
    variants = ("correct", "empty", "wrong", "wide") if update else ("correct",)
    captured = ("correct", "wide") if update else ()
    drawn, weighed, fetched, wrongs = {v: {} for v in variants}, {v: {} for v in captured}, {}, {}
    eps_r = [e for e in eps if any(r[0] == e for r in rows)]
    for k0 in range(0, len(eps_r), LANES):
        grp = eps_r[k0:k0 + LANES]
        ed = [OW.episode_dict(L, so, e, enc[sub[e]]) for e in grp]
        bels = [episode_beliefs(model, enc[sub[e]]) for e in grp]
        want, shifted = [], []
        for e in grp:
            T = int(L["ep_T"][e]); ts_ = [t for ee, t in rows if ee == e]
            want.append({t + dt for t in ts_ for dt in range(-P, 2) if 0 <= t + dt <= T}); shifted.append({t + 1 for t in ts_})
        _, caps = capture(model, parts, ed, bels, want=want, shifted=shifted, wide=want if update else None)
        cur.clear()
        for e, c in zip(grp, caps):
            cur[e] = c
            for t in c["pin"]:
                fetched[(e, t)] = (c["pin"][t]["frames"], c["pin"][t]["fok"])
            for t in c["wrong"]:
                wrongs[(e, t)] = (c["wrong"][t]["frames"], c["wrong"][t]["fok"])
        rows_g = [r for r in rows if r[0] in set(grp)]
        dr, wg = one_step(model, cfg, R, enc, sub, rows_g, feat_of, motion_of, variants, captured, seed=20261123 + 1009 * k0)
        for v in variants:
            drawn[v].update(dr[v])
        for v in captured:
            weighed[v].update(wg[v])
        print("episodes", k0 + len(grp), "of", len(eps_r), flush=True)
    res = {"update": update, "variants": {}}
    zs = {}
    for v in variants:
        z = PR.cells(L, so, rows, drawn[v], rterr); zs[v] = z
        res["variants"][v] = PM.summarise(z, np.random.default_rng(0), reps=300 if smoke else 1000)
    keys = OW.cell_keys(L, so, rows, rterr)
    c = zs[variants[0]]
    assert len(keys) == len(c["agree"])
    if update:
        wcls = np.full(len(keys), -1)
        covered, top_right, null = np.zeros(len(keys), bool), np.zeros(len(keys)), np.zeros(len(keys))
        for i, (e, t, kk) in enumerate(keys):
            fr_, fo_ = fetched[(e, t)]
            target = OW.true_cell(L, so, e, t, kk)
            covered[i] = bool(frames_showing(L, so, e, fr_, fo_, target))
            w = weighed["correct"][(e, t - 1)]                           # keyed by the row: the drawn frame is t
            null[i] = float(w["null"][:, kk].mean())
            top_right[i] = np.mean([stored_place(L, so, e, fr_, fo_, int(w["top"][d_, kk]), nW, cells) == target for d_ in range(len(w["top"]))])
            # the identity swap's donor: the place 3 rows away, as the newest frame the wrong read fetched shows it
            sh = frames_showing(L, so, e, *wrongs[(e, t)], (target[0] + SHIFT[0], target[1] + SHIFT[1]))
            if sh:
                f, r_, c_ = max(sh)
                wcls[i] = int(rterr[e][f][r_, c_])
        base = (c["context"] == "surprising") & (c["group"] != "first") & (wcls >= 0) & (wcls != c["cls"])
        takes = {v: float((zs[v]["drawn"][base] == wcls[base][:, None]).mean()) if base.any() else None for v in ("correct", "empty", "wrong")}
        res["identity"] = {"cells": int(base.sum()), "takes_donor_class": takes,
                           "wrong_minus_empty": (takes["wrong"] - takes["empty"]) if base.any() else None}
        rev = (c["context"] == "surprising") & (c["group"] != "first")
        first = (c["context"] == "surprising") & (c["group"] == "first")
        gain = zs["correct"]["agree"] - zs["empty"]["agree"]
        right = top_right > 0.5
        res["per_read"] = {"fetched_frames_show_the_place_share": float(covered[rev].mean()),
                           "gain_when_shown": float(gain[rev & covered].mean()) if (rev & covered).any() else None,
                           "gain_when_not_shown": float(gain[rev & ~covered].mean()) if (rev & ~covered).any() else None,
                           "cells_not_shown": int((rev & ~covered).sum()),
                           "most_weighed_cell_is_the_place_share": float(top_right[rev & covered].mean()) if (rev & covered).any() else None,
                           "gain_when_most_weighed_right": float(gain[rev & covered & right].mean()) if (rev & covered & right).any() else None,
                           "gain_when_most_weighed_wrong": float(gain[rev & covered & ~right].mean()) if (rev & covered & ~right).any() else None}
        res["null"] = {"surprising_first_sightings": float(null[first].mean()), "revisits_shown": float(null[rev & covered].mean()),
                       "revisits_not_shown": float(null[rev & ~covered].mean()) if (rev & ~covered).any() else None,
                       "predictable_first_sightings": float(null[(c["context"] != "surprising") & (c["group"] == "first")].mean())}
        # the fetch: frames every drawn world cell weighed below the null (the waste a fetch price would remove), and
        # how much of the 8-frame read's weight the score's top 4 carry
        wmask = PL.tables(parts)["world"][:MAP].cpu().numpy().astype(bool)
        unused, nf, top4, best_in4 = 0, 0, [], []
        for (e, t), w in weighed["correct"].items():
            fo = fetched[(e, t + 1)][1].numpy()
            fw, nl = w["frame_weight"].numpy()[:, wmask], w["null"].numpy()[:, wmask]   # [draws, cells, K], [draws, cells]
            below = (fw < nl[..., None]).all(1).mean(0)                   # per frame, share of draws
            unused += float(below[fo].sum()); nf += int(fo.sum())
        for (e, t), w in weighed["wide"].items():
            m = w["frame_weight"].numpy()[:, wmask].sum(1).mean(0)       # [K] the 8-frame read's weight per frame (score order)
            if m.sum() > 0:
                top4.append(m[:RD["frames"]].sum() / m.sum()); best_in4.append(int(m.argmax()) < RD["frames"])
        res["fetch"] = {"fetched_frames": nf, "below_the_null_for_every_cell_share": unused / max(nf, 1),
                        "wide_read_weight_on_the_top4_share": float(np.mean(top4)) if top4 else None,
                        "wide_read_most_weighed_frame_in_the_top4_share": float(np.mean(best_in4)) if best_in4 else None}
    (RUN / f"eval_{update}{'_smoke' if smoke else ''}.json").write_text(json.dumps(res, indent=1, default=float) + "\n")
    print(json.dumps({k: res[k] for k in res if k != "variants"}, default=float), flush=True)


class DreamMemory(FR.FrameMemory):
    """Dream rows as lanes: each a copy of one episode's memory as of the start frame, with room for H dreamed frames,
    written to an overlay that only adds new places (decision 6's dream flow). Dreamed frames carry the view key of what
    was dreamed; a dreamed frame's view is the cells it stored."""
    partial = True

    def __init__(self, parts, src, b, snap, t, H, rows):
        super().__init__(parts, rows, t + 1 + H)
        n = t + 1
        self.TH[:, :n] = snap["TH"][:n]
        for name in ("wm", "tok", "light", "g", "win", "unc", "vkey"):
            getattr(self, name)[:, :n] = getattr(src, name)[b, :n]
        self.n[:] = n

    write_dream = OW.DreamMemory.write_dream


def reading4(update, smoke=False, H=16, MF=4):
    """20261125's reading 4 with the frame read: 16-step self-fed dreams under the recorded commands, from real starts, in
    four matched arms with the same rendering noise per draw (memory with the sampled motion; empty memory at the same
    motion; the recorded motion; the opposite outcome told on movement commands), scored by gap since the cell was last
    seen, and whether the drawn camera shift follows the motion told."""
    model, cfg, parts = load_world(update)
    R = S2.load_readers(model, cfg)
    L, so, eps, rows, sub, enc = LM.panel(model, cfg, smoke)
    den, P = model.denoiser, cfg["data"]["context_prefix"]
    dims = [tuple(enc[0][k].shape[1:]) for k in ("p", "g", "v")]
    rterr = {e: PM.real_terrain(R, enc[sub[e]]) for e in eps}
    arms = ("memory", "empty", "recorded", "opposite")
    Bn, A_ = len(arms) * MF, len(arms)
    sl = {a: slice(i * MF, (i + 1) * MF) for i, a in enumerate(arms)}
    rng = np.random.default_rng(20261125)
    plan = {}
    for e in eps:
        T = int(L["ep_T"][e]); starts = list(range(P + 8, T - H))
        if starts:
            plan[e] = sorted(rng.choice(starts, min(1 if smoke else 2, len(starts)), replace=False).tolist())
    acc = defaultdict(lambda: [0, 0])
    follow = defaultdict(lambda: [0, 0])
    mright = [0, 0]
    eps_d = list(plan)
    empty_rows = torch.zeros(Bn, dtype=torch.bool, device=DEV); empty_rows[sl["empty"]] = True

    def blank(pin):
        pin["fok"] = pin["fok"] & ~empty_rows[:, None]; pin["kok"] = pin["kok"] & ~empty_rows[:, None, None]
        return pin
    for k0 in range(0, len(eps_d), LANES):
        grp = eps_d[k0:k0 + LANES]
        ed = [OW.episode_dict(L, so, e, enc[sub[e]]) for e in grp]
        bels = [episode_beliefs(model, enc[sub[e]]) for e in grp]
        wf = [{t + dt for t in plan[e] for dt in range(1 - P, 1)} for e in grp]
        mem_c, cc = capture(model, parts, ed, bels, want=wf, snap=[set(plan[e]) for e in grp])
        for b, e in enumerate(grp):
            en, i = enc[sub[e]], sub[e]
            T = int(L["ep_T"][e]); pos = L["s_pos"][so[e]:so[e] + T + 1].astype(np.int64)
            for t in plan[e]:
                rep = lambda x: x.expand(Bn, *x.shape[1:]).clone() if x.shape[0] == 1 else x.repeat_interleave(Bn, 0)
                pp = M.Percept(*(en[k][:t + 1].to(DEV).float()[None] for k in ("p", "g", "v")), en["fix"][:t + 1].to(DEV)[None])
                with torch.no_grad(), TR.autocast(DEV, cfg):
                    reads, _, last = S.history(model, pp.p)
                    y, c = model.belief(model.belief.tokens(S.embed(model, pp, reads), en["reward"][:t + 1].to(DEV)[None],
                                        en["terminated"][:t + 1].to(DEV)[None], en["action"][:t + 1].to(DEV)[None]),
                                        model.belief.initial(1, DEV))
                carry = tuple(type(c[l])(*(rep(getattr(c[l], f.name)) for f in dataclasses.fields(c[l]))) for l in range(len(c)))
                bp, rs = rep(y[:, -1].float()), rep(last); rm = rs
                rin = S.window(model, enc, [(i, t)], P - 1)
                g = torch.Generator(device=DEV).manual_seed(20261125 + 7919 * int(e) + t)
                gm = torch.Generator(device=DEV).manual_seed(20261128 + 7919 * int(e) + t)
                cache = den.new_cache()
                at = lambda key, dt: en[key][t + dt][None].to(DEV)
                with torch.no_grad(), OW.shared_noise(g, Bn, A_, MF), TR.autocast(DEV, cfg):
                    for dt in range(1 - P, 1):
                        den.place_input = add_time(blank(stack([cc[b]["pin"][t + dt]], lambda x: x.expand(Bn, *x.shape[1:]).clone())))
                        den.motion_input = rep(torch.as_tensor(pos[t + dt] - pos[t + dt - 1], dtype=torch.float32, device=DEV)[None])[:, None]
                        cache = M.context_pass(den, tuple(rep(at(k, dt)).float()[:, None] for k in ("p", "g", "v")),
                                               rep(at("prev_action", dt))[:, None],
                                               S.cond(model.belief.memory(rep(at("bp", dt)).float())[:, None], rep(rin[:, P - 1 + dt])[:, None]),
                                               rep(at("fix", dt))[:, None], cache, cfg, g)
                dm = DreamMemory(parts, mem_c, b, cc[b]["snap"][t], t, H, Bn)
                pose = cc[b]["snap"][t]["TH"][t][None].expand(Bn, -1).clone(); pose0 = pose.clone()
                last_p, last_v = en["p"][t][None].to(DEV).float().expand(Bn, -1, -1), en["v"][t][None].to(DEV).float().expand(Bn, -1)
                seen = {}
                for s_ in range(t + 1):
                    for kk in range(MAP):
                        cl = int(rterr[e][s_][kk // 9, kk % 9])
                        if cl >= 0:
                            seen[(int(pos[s_][0] + LM.KR[kk]), int(pos[s_][1] + LM.KC[kk]))] = (s_, cl)
                rows_ = torch.arange(Bn, device=DEV)
                for j in range(1, H + 1):
                    a_ = int(en["action"][t + j - 1])
                    pa = torch.full((Bn,), a_, device=DEV, dtype=torch.long)
                    fixj = rep(at("fix", j))
                    rec_m = torch.as_tensor(pos[t + j] - pos[t + j - 1], dtype=torch.float32, device=DEV)
                    with torch.no_grad():
                        smp = parts["motion"].sample(last_p[sl["memory"]], last_v[sl["memory"]], pa[sl["memory"]], gm)
                        step = torch.zeros(Bn, 2, device=DEV)
                        step[sl["memory"]] = smp; step[sl["empty"]] = smp; step[sl["recorded"]] = rec_m
                        opp = rec_m
                        if a_ in CMD:
                            opp = torch.zeros(2, device=DEV) if bool(rec_m.abs().sum() > 0) else torch.tensor(CMD[a_], dtype=torch.float32, device=DEV)
                        step[sl["opposite"]] = opp
                        pose = pose + parts["code"].step(step)
                        bel = model.belief.memory(bp).flatten(-2).half()
                        f = blank(dm.fetch(den.mem_score, rows_, dm.n.clone(), pose, bel, RD["frames"]))
                    with torch.no_grad(), OW.shared_noise(g, Bn, A_, MF), TR.autocast(DEV, cfg):
                        memc = S.cond(model.belief.memory(bp)[:, None], rs[:, None])
                        den.place_input = add_time(f); den.motion_input = step[:, None]
                        out = tuple(x[:, 0].float() for x in M.sample(den, dims, pa[:, None], memc, fixj[:, None], cache, cfg, g))
                        reads0, _, _ = S.history(model, out[0], state=rm)
                        h = model.outcome.features(bp, S.embed(model, M.Percept(*out, fixj), reads0)).float()
                        ur, ud = torch.rand(MF, device=DEV, generator=gm).repeat(A_), torch.rand(MF, device=DEV, generator=gm).repeat(A_)
                        r = model.outcome.bin_value[(ur[:, None] > model.outcome.bin_logp(h).exp().cumsum(-1)).sum(-1).clamp_max(len(model.outcome.bin_value) - 1)]
                        done = ud > torch.sigmoid(model.outcome.cont_logit(h, r).float())
                        reads1, _, next_rm = S.history(model, out[0], state=rm)
                        emb = S.embed(model, M.Percept(*out, fixj), reads1)
                        nxt = torch.full((Bn,), int(en["action"][t + j]) if j < H else 0, device=DEV, dtype=torch.long)
                        yy, carry = model.belief(model.belief.tokens(emb[:, None], r[:, None], done[:, None], nxt[:, None]), carry)
                        cache = M.context_pass(den, tuple(x[:, None] for x in out), pa[:, None], memc, fixj[:, None], cache, cfg, g)
                    bp, rs, rm = yy[:, 1].float(), next_rm, next_rm
                    with torch.no_grad():
                        dm.write_dream(pose, out[0], out[2], out[1], fixj)
                        sh = R["shift"](S2.shift_x(last_p[:, None], out[0][:, None]).reshape(Bn, -1).half())["shift"].argmax(-1).cpu().numpy()
                    drawn_shift = S2.DELTA[sh]
                    told = step.cpu().numpy()
                    if a_ in CMD:
                        for a in ("recorded", "opposite"):
                            for bb in range(sl[a].start, sl[a].stop):
                                key = (a, "told_moved" if np.abs(told[bb]).sum() > 0 else "told_still")
                                follow[key][0] += int((drawn_shift[bb] == told[bb]).all()); follow[key][1] += 1
                    last_p, last_v = out[0], out[2]
                    te = B_.terrain(R, out[0][:, None], out[2][:, None])[:, 0]
                    right = (np.abs(parts["code"].dec(pose - pose0).cpu().numpy() - (pos[t + j] - pos[t])) < PL.WIDTH).all(1)
                    mright[0] += int(right[sl["memory"]].sum()); mright[1] += MF
                    prev = {(int(pos[t + j - 1][0] + LM.KR[kk]), int(pos[t + j - 1][1] + LM.KC[kk])) for kk in range(MAP)}
                    for kk in range(MAP):
                        w = (int(pos[t + j][0] + LM.KR[kk]), int(pos[t + j][1] + LM.KC[kk]))
                        if w in prev or w not in seen:
                            continue
                        s0, cl = seen[w]
                        if int(rterr[e][t + j][kk // 9, kk % 9]) != cl:
                            continue
                        band = "le16" if t + j - s0 <= 16 else "17-64" if t + j - s0 <= 64 else "65+"
                        for a in ("memory", "empty", "recorded"):
                            hits = int((te[sl[a], kk // 9, kk % 9] == cl).sum())
                            acc[(a, band, int(e))][0] += hits; acc[(a, band, int(e))][1] += MF
                den.place_input = None
        print("episodes", k0 + len(grp), "of", len(eps_d), flush=True)
    res = {"update": update, "memory_motion_position_right": mright[0] / max(mright[1], 1), "agreement": {}, "paired": {},
           "drawn_shift_follows_told": {f"{a}/{k}": {"share": v[0] / v[1], "steps": v[1]} for (a, k), v in sorted(follow.items())}}
    eps_all = sorted({k[2] for k in acc})
    picks = np.random.default_rng(0).integers(len(eps_all), size=(300 if smoke else 2000, len(eps_all)))
    for band in ("le16", "17-64", "65+"):
        tab = {a: np.array([acc[(a, band, e)] if (a, band, e) in acc else [0, 0] for e in eps_all], float) for a in ("memory", "empty", "recorded")}
        for a, x in tab.items():
            res["agreement"][f"{a}/{band}"] = {"agree": x[:, 0].sum() / max(x[:, 1].sum(), 1), "cells": int(x[:, 1].sum())}
        for a, bb in (("memory", "empty"), ("recorded", "memory")):
            xa, xb = tab[a][picks].sum(1), tab[bb][picks].sum(1)
            dlt = xa[:, 0] / np.maximum(xa[:, 1], 1) - xb[:, 0] / np.maximum(xb[:, 1], 1)
            res["paired"][f"{a}_minus_{bb}/{band}"] = {"mean": res["agreement"][f"{a}/{band}"]["agree"] - res["agreement"][f"{bb}/{band}"]["agree"],
                                                       "ci95": np.quantile(dlt, [0.025, 0.975]).tolist()}
    (RUN / f"dream_{update}{'_smoke' if smoke else ''}.json").write_text(json.dumps(res, indent=1, default=float) + "\n")
    print(json.dumps(res, default=float), flush=True)


def smoke():
    """A 30-update fine-tune into run_smoke/, then both readings on 8 episodes."""
    global RUN
    RUN = HERE / "run_smoke"; RUN.mkdir(exist_ok=True)
    train(updates=30, saves=(30,))
    reading1(30, smoke=True); reading4(30, smoke=True)


if __name__ == "__main__":
    a = sys.argv
    {"train": lambda: train(), "reading1": lambda: reading1(int(a[2]), len(a) > 3), "reading4": lambda: reading4(int(a[2]), len(a) > 3),
     "smoke": smoke, "readings": lambda: (reading1(int(a[2])), reading4(int(a[2])))}[a[1]]()
