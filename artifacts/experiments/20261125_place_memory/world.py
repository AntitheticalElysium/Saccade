"""The place memory's world side (AGENT.md decision 6, simplified 11-25): the read and the committed motion installed in
P1.5's denoiser, stage B (the read fine-tuned as stage 1 was), and the readings (PLAN.md).

The read: each map cell's token queries its candidates (place.PlaceMemory.read) and a null slot; keys and values come
from an MLP of each candidate's whole entry; the code difference passes through a learned map, then cosine and sine,
so the world's prediction teaches the read's relative code. The committed motion (sensed, or in dreams sampled) is
added to the denoiser's conditioning beside the command.

    MAMBA_DETERMINISTIC=1 LOC_DEVICE=cuda JAX_PLATFORMS=cpu PYTHONPATH=$PWD .venv/bin/python -m \
        artifacts.experiments.20261125_place_memory.world smoke | train | readings 2000
"""
from collections import defaultdict
from contextlib import contextmanager
import dataclasses, importlib, json, os, sys, time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

PL = importlib.import_module("artifacts.experiments.20261125_place_memory.place")
LM, PR, S2, D, M = PL.LM, PL.PR, PL.S2, PL.D, PL.M
TR, S, PM, B_ = LM.TR, LM.S, LM.PM, LM.B
HERE, DEV, CFG = PL.HERE, PL.DEV, PL.CFG
RUN = PL.RUN
MAP, NCELL, KC_, FEAT, REL = PL.MAP, PL.NCELL, PL.KC_, PL.FEAT, PL.REL
FINE, FPRES = slice(30, 94), 94
SHIFT = torch.tensor([float(LM.SHIFT[0]), float(LM.SHIFT[1])], device=DEV)   # the identity swap's wrong address
SB = CFG["stage_b"]
LANES = SB["lanes_in_readings"]
TILE = CFG["engineering"]["read_tile_frames"]
CMD = {1: (0, -1), 2: (0, 1), 3: (-1, 0), 4: (1, 0)}   # Classic's commands as displacements (the motion-use test only)


def install(den):
    """The world's read and the committed motion. The read: each map cell's input token queries its candidates and a null
    slot (4 heads of 16); keys and values from an MLP of the whole candidate; absent slots masked; output zero-initialised;
    the code difference through a learned map (identity at first, full precision), then cosine and sine. The committed
    motion [B, T, 2] (motion units) is added to the conditioning beside the command (Navigation World Models' route),
    zero at first."""
    rc, dev = CFG["read"], next(den.parameters()).device
    nh, hd, kvh = rc["heads"], rc["head_dim"], rc["kv_hidden"]
    nr = REL.stop - REL.start
    den.mem_rel = nn.Linear(nr, nr, bias=False).to(dev)
    with torch.no_grad():
        den.mem_rel.weight.copy_(torch.eye(nr, device=dev))
    den.mem_kv = nn.Sequential(nn.Linear(FEAT - nr + 2 * nr, kvh), nn.GELU(), nn.Linear(kvh, 2 * nh * hd)).to(dev)
    den.mem_q = nn.Linear(den.W, nh * hd).to(dev)
    den.mem_null = nn.Parameter(torch.zeros(2 * nh * hd, device=dev))
    den.mem_out = nn.Linear(nh * hd, den.W).to(dev)
    nn.init.zeros_(den.mem_out.weight); nn.init.zeros_(den.mem_out.bias)
    den.place_input = torch.zeros(1, 1, MAP, KC_, FEAT, device=dev)
    embed = den.embed

    def read_out(cell, pin):
        """The read's contribution to the map cells' tokens, for frames [b, t] of cell tokens and candidates."""
        pres = pin[..., 0:1] > 0
        with torch.autocast(device_type=pin.device.type, enabled=False):
            ph = den.mem_rel(pin[..., REL].float())
        z = torch.cat([pin[..., :REL.start], torch.cat([ph.cos(), ph.sin()], -1).to(pin.dtype) * pres, pin[..., REL.stop:]], -1)
        q = den.mem_q(cell).unflatten(-1, (nh, hd))
        kv = den.mem_kv(z.to(cell.dtype))
        kv = torch.cat([kv, den.mem_null.to(kv.dtype).expand(*kv.shape[:-2], 1, 2 * nh * hd)], -2)
        k, v = kv.unflatten(-1, (2, nh, hd)).unbind(-3)
        mask = torch.cat([pres[..., 0], torch.ones_like(pres[..., :1, 0])], -1)
        att = (torch.einsum("btchd,btcnhd->btchn", q, k) / hd ** 0.5).masked_fill(~mask[..., None, :], -1e4)
        o = torch.einsum("btchn,btcnhd->btchd", att.softmax(-1), v).flatten(-2)
        return den.mem_out(o).to(cell.dtype)
    den.read_out = read_out

    def with_memory(x, memory, fix):
        """Per tile of frames (memory only: each frame's read is independent); while training, each tile is recomputed
        in the backward instead of keeping its activations."""
        tok, ang = embed(x, memory, fix)
        pin = den.place_input if den.place_input.shape[0] == tok.shape[0] else den.place_sub
        cell = tok[..., :MAP, :]
        grad = torch.is_grad_enabled()
        outs = []
        for a in range(0, cell.shape[1], TILE):
            c_, p_ = cell[:, a:a + TILE], pin[:, a:a + TILE].to(cell.device, non_blocking=True)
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

    def shortcut_loss(d, x0, prev_action, memory, fix, episode, valid, sc, bootstrap, start, levels=None, noise=None):
        d.place_sub = d.place_input[bootstrap]
        d.motion_sub = d.motion_input[bootstrap] if d.motion_input is not None else None
        return loss(d, x0, prev_action, memory, fix, episode, valid, sc, bootstrap, start, levels, noise)
    M.shortcut_loss = shortcut_loss


# ---------------------------------------------------------------- stage B: the read, trained on P1.5's streams

class StreamBatch:
    """The 16 training streams as lanes of one PlaceMemory: a lane resets at its episode's start and senses its motion
    from S0 positions; the next chunk's prefix frames reuse the features already computed. The running calibration's
    counts accumulate on the GPU."""

    def __init__(self, parts, n, eps, spos, start):
        self.parts, self.eps, self.spos, self.start = parts, eps, spos, start
        self.C = max(e.T for e in eps) + 1
        self.mem = PL.PlaceMemory(parts, n, self.C, graphs=True)
        self.n = n; self.ep = [-1] * n; self.last = [-1] * n
        self.cache = torch.zeros(n, 16, MAP, KC_, FEAT, device=DEV, dtype=torch.float16)
        self.cache_m = torch.zeros(n, 16, 2, device=DEV)
        self.cache_t = torch.full((n, 16), -1, dtype=torch.long)
        self.cS, self.cN = {}, {}
        self.steps = 0

    def flush_calibration(self, calib):
        for k, v in self.cS.items():
            calib.S[k] = calib.S.get(k, 0) + v.double().cpu(); calib.N[k] = calib.N.get(k, 0) + self.cN[k]
        self.cS, self.cN = {}, {}

    def feats(self, chunk, Pc):
        """The read's features and the committed motion for every frame of the chunk [n, L, ...]."""
        ei, ts, valid = chunk["ep_index"], chunk["ts"], chunk["valid"]
        n, L = ei.shape
        out = torch.zeros(n, L, MAP, KC_, FEAT, device=DEV, dtype=torch.float16)
        mo = torch.zeros(n, L, 2, device=DEV)
        pa = torch.as_tensor(chunk["prev_action"], device=DEV)
        fixs = torch.as_tensor(chunk["fixation"], device=DEV)
        P, V, G = Pc.p.float(), Pc.v.float(), Pc.g.float()
        for j in range(L):
            new, tvec, dvec = [], np.zeros(n, np.int64), np.zeros((n, 2), np.float32)
            for b in range(n):
                if not valid[b, j] or ei[b, j] < 0:
                    continue
                e, t = int(ei[b, j]), int(ts[b, j])
                if e != self.ep[b] or (t == 0 and self.last[b] >= 0):
                    self.mem.reset(torch.tensor([b], device=DEV))
                    self.ep[b], self.last[b] = e, -1; self.cache_t[b] = -1
                if t <= self.last[b]:
                    sl = t % 16
                    assert int(self.cache_t[b, sl]) == t
                    out[b, j] = self.cache[b, sl]; mo[b, j] = self.cache_m[b, sl]; continue
                new.append(b); tvec[b] = t
                if t > 0:
                    dvec[b] = self.spos[self.start[e] + t] - self.spos[self.start[e] + t - 1]
            if not new:
                continue
            nl = torch.tensor(new, device=DEV)
            tt = torch.as_tensor(tvec, device=DEV)
            act = torch.zeros(n, dtype=torch.bool, device=DEV); act[nl] = True
            d = torch.as_tensor(dvec, device=DEV)
            mv = [b for b in new if tvec[b] > 0 and np.abs(dvec[b]).sum() > 0]    # the running calibration's counts,
            if mv:                                                               # one distance batch per step
                bm = torch.tensor(mv, device=DEV)
                cd = torch.cdist(self.mem.tok[bm, torch.as_tensor(tvec[mv] - 1, device=DEV)].float(), P[bm, j], p=1)
                keys = [(round(float(dvec[b][0]), 2), round(float(dvec[b][1]), 2)) for b in mv]
                for key in set(keys):
                    idx = [i for i, k in enumerate(keys) if k == key]
                    self.cS[key] = self.cS.get(key, 0) + cd[idx].sum(0); self.cN[key] = self.cN.get(key, 0) + len(idx)
            with torch.no_grad():
                x, var = self.mem.predict(tt, pa[:, j], d, active=act)
                f, _ = self.mem.read(tt, x, Fm=int(tvec.max()))
                self.mem.write(tt, P[:, j], V[:, j], G[:, j], fixs[:, j], x, var, act)
            out[nl, j] = f[nl].half(); mo[nl, j] = self.mem.motion_used[nl]
            slh = tvec[new] % 16                                         # the prefix cache, indexed from the host
            sl = torch.as_tensor(slh, device=DEV)
            self.cache[nl, sl] = f[nl].half(); self.cache_m[nl, sl] = self.mem.motion_used[nl]
            self.cache_t[new, slh] = torch.as_tensor(tvec[new])
            for b in new:
                self.last[b] = int(tvec[b])
            self.steps += len(new)
        return out, mo


def train(updates=None, saves=None):
    """Stage B: the read and the motion input fine-tuned into P1.5's denoiser on its own training streams (stage 1's
    recipe), the rest of the world frozen."""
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
    install(den)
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
    sb = StreamBatch(parts, d["streams"], split["train"], spos, start)
    calib = parts["calib"]
    base, micro = ck["state"]["update"], SB["micro_batches_at_64"]
    log, t0, losses, tmem = [], time.time(), [], 0.0
    for u in range(1, updates + 1):
        chunk = streams.next(64)
        fr = torch.as_tensor(chunk["frames"], device=DEV)
        fx = torch.as_tensor(chunk["fixation"], device=DEV)
        with torch.no_grad(), TR.autocast(DEV, cfg):
            Pc = model.perception(fr, fx)
        torch.cuda.synchronize(); tm0 = time.time()
        feats, motion = sb.feats(chunk, Pc)
        torch.cuda.synchronize(); tmem += time.time() - tm0
        torch.cuda.empty_cache()                                         # the memory phase's freed pages, before the backward
        if u % 100 == 0:                                                 # the running calibration
            sb.flush_calibration(calib); calib.fit()
        boot = TR.bootstrap_rows(cfg, ck["world_seed"], base + u)
        for grp in opt.param_groups:
            grp["lr"] = SB["lr"] * min(1.0, u / SB["warmup"])
        opt.zero_grad(set_to_none=True)
        for rows in np.array_split(np.arange(d["streams"]), micro):
            den.place_input = feats[rows]
            den.motion_input = motion[rows]
            terms, c_new, cache_new, rec_new = TR.p1_losses(model, D.select(chunk, rows), M.carry_rows(carry, rows), cache[rows],
                                                            None, cfg, boot[rows], base + u, None, record[rows], None)
            (terms["g1"] / micro).backward()
            M.carry_put(carry, rows, c_new)
            cache[rows], record[rows] = cache_new, rec_new
            losses.append(float(terms["g1"].detach()))
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        if u == 1:
            print("peak GiB", torch.cuda.max_memory_allocated() / 2 ** 30, flush=True)
        if u % 100 == 0 or u == updates:
            log.append({"update": u, "g1": float(np.mean(losses[-100 * micro:])), "read_out_norm": float(den.mem_out.weight.norm()),
                        "motion_input_norm": float(den.mem_motion[-1].weight.norm()), "steps": sb.steps, "calibration": calib.score(),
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
    install(model.denoiser)
    for prm in model.parameters():                                       # after install: the read's own weights too
        prm.requires_grad_(False)
    if update:
        st = torch.load(RUN / f"denoiser_{update}.pt", map_location=DEV, weights_only=False)
        model.denoiser.load_state_dict(st["read"], strict=False); parts["calib"].load(st["calib"])
    model.eval()
    return model, cfg, parts


def episode_dict(L, so, e, en):
    T = int(L["ep_T"][e])
    return {"p": en["p"], "v": en["v"], "g": en["g"], "fix": en["fix"], "prev_action": en["prev_action"],
            "pos": L["s_pos"][so[e]:so[e] + T + 1].astype(np.int64)}


def capture(parts, eps, want=None, shifted=None, snap=None):
    """Panel episodes as lanes: at the requested frames, the read's features and best candidates; the read 3 rows away
    with its best candidates (the identity swap's donors); and memory snapshots after given frames (dream starts)."""
    B = len(eps)
    E = lambda x: x if x is not None else [set() for _ in range(B)]
    want, shifted, snap = E(want), E(shifted), E(snap)
    caps = [{"feat": {}, "wrong": {}, "donor": {}, "top": {}, "snap": {}} for _ in range(B)]
    step = lambda m: parts["code"].step(m).detach()

    def hook(mem, tt, x, active):
        t = int(tt[0])
        lanes = lambda sets: [b for b in range(B) if bool(active[b]) and t in sets[b]]
        lw = lanes(want)
        if lw:
            f, top = mem.read(tt, x)
            for b in lw:
                caps[b]["feat"][t] = f[b].half().cpu(); caps[b]["top"][t] = tuple(z[b].cpu() for z in top) if top else None
        ls = lanes(shifted)
        if ls:
            f, top = mem.read(tt, x + step(SHIFT))
            for b in ls:
                caps[b]["wrong"][t] = f[b].half().cpu(); caps[b]["donor"][t] = tuple(z[b].cpu() for z in top) if top else None

    def post(mem, tt, active):
        t = int(tt[0])
        for b in range(B):
            if bool(active[b]) and t in snap[b]:
                caps[b]["snap"][t] = {"TH": mem.TH[b].clone()}
    mem, _ = PL.run_lanes(parts, eps, hook=hook, post_hook=post)
    return mem, caps


def cell_keys(L, so, rows, rterr):
    """(episode, drawn frame, map cell) of each record PR.cells produces, in its order."""
    keys = []
    RRn, CCn = np.meshgrid(np.arange(7) - 3, np.arange(9) - 4, indexing="ij")
    by_ep = {}
    for e, t in rows:
        by_ep.setdefault(e, []).append(t)
    for e, starts in by_ep.items():
        T = int(L["ep_T"][e]); pos = L["s_pos"][so[e]:so[e] + T + 1].astype(int)
        for t in sorted(starts):
            now = {(pos[t][0] + RRn[i, j], pos[t][1] + CCn[i, j]) for i in range(7) for j in range(9)}
            dd = pos[t + 1] - pos[t]; real = rterr[e][t + 1]
            for i in range(7):
                for j in range(9):
                    cell = (pos[t + 1][0] + RRn[i, j], pos[t + 1][1] + CCn[i, j])
                    if cell in now or real[i, j] < 0:
                        continue
                    ii, jj = i - dd[0], j - dd[1]
                    if not (0 <= ii < 7 and 0 <= jj < 9) or real[ii, jj] < 0:
                        continue
                    keys.append((e, t + 1, i * 9 + j))
    return keys


def true_cell(L, so, e, f, c):
    pos = L["s_pos"][so[e] + f].astype(int)
    return (int(pos[0] + LM.KR[c]), int(pos[1] + LM.KC[c]))


def one_step(model, cfg, R, enc, sub, rows, feat_of, motion_of, variants, seed=20261123):
    """located_memory's one-step dreams (P context frames then the next frame, 4 draws, terrain read), with the world
    told each frame's committed motion: motion_of(e, t) [2], the sensed motion of frame t."""
    den = model.denoiser
    P = cfg["data"]["context_prefix"]
    dims = [tuple(enc[0][k].shape[1:]) for k in ("p", "g", "v")]
    MF, NB = 4, 16
    drawn = {v: {} for v in variants}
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
                    den.place_input = rep(torch.stack([feat_of(v, e, t + dt, False) for e, t in batch]))[:, None]
                    den.motion_input = mot(dt)
                    cache = M.context_pass(den, tuple(rep(at(k, dt)).float()[:, None] for k in ("p", "g", "v")),
                                           rep(at("prev_action", dt))[:, None],
                                           S.cond(model.belief.memory(rep(at("bp", dt)).float())[:, None], rep(rin[:, P - 1 + dt])[:, None]),
                                           rep(at("fix", dt))[:, None], cache, cfg, g)
                den.place_input = rep(torch.stack([feat_of(v, e, t + 1, True) for e, t in batch]))[:, None]
                den.motion_input = mot(1)
                parts = M.sample(den, dims, rep(at("action", 0))[:, None],
                                 S.cond(model.belief.memory(rep(at("bp", 1)).float())[:, None], rep(rs)[:, None]),
                                 rep(at("fix", 1))[:, None], cache, cfg, g)
            te = B_.terrain(R, parts[0].float(), parts[2].float())[:, 0]
            for b, (e, t) in enumerate(batch):
                drawn[v][(e, t)] = te[MF * b:MF * (b + 1)]
        if bi % (NB * 20) == 0:
            print("batch", bi // NB, flush=True)
    return drawn


def reading1(update, smoke=False):
    """Reading 1 (revisits, the sense present), the fine swap holding metadata, reading 6 (the identity swap with the
    donors actually injected), and the per-read check."""
    model, cfg, parts = load_world(update)
    R = S2.load_readers(model, cfg)
    L, so, eps, rows, sub, enc = LM.panel(model, cfg, smoke)
    P = cfg["data"]["context_prefix"]
    rterr = {e: PM.real_terrain(R, enc[sub[e]]) for e in eps}
    new = {(e, t): LM.entering(L, so, e, t) for e, t in rows}
    motion_of = lambda e, t: (L["s_pos"][so[e] + t] - L["s_pos"][so[e] + t - 1]) if t > 0 else np.zeros(2)
    cur = {}

    def feat_of(v, e, t, drawn):
        f = cur[e]["feat"][t].to(DEV).float()
        if v == "correct" or not drawn:
            return f
        m = new[(e, t - 1)][:, None, None]
        if v == "empty":
            return torch.where(m, torch.zeros_like(f), f)
        w = cur[e]["wrong"][t].to(DEV).float()
        if v == "wrong":
            return torch.where(m, w, f)
        alt = f.clone()                                                  # fine swap: only the fine token moves
        both = (f[..., FPRES] > 0) & (w[..., FPRES] > 0)
        alt[..., FINE] = torch.where(both[..., None], w[..., FINE], f[..., FINE])
        return torch.where(m, alt, f)
    variants = ("correct", "empty", "wrong", "fine_swap") if update else ("correct",)
    drawn, donors, tops = {v: {} for v in variants}, {}, {}
    eps_r = [e for e in eps if any(r[0] == e for r in rows)]
    for k0 in range(0, len(eps_r), LANES):
        grp = eps_r[k0:k0 + LANES]
        ed = [episode_dict(L, so, e, enc[sub[e]]) for e in grp]
        want, shifted = [], []
        for e in grp:
            T = int(L["ep_T"][e]); ts_ = [t for ee, t in rows if ee == e]
            want.append({t + dt for t in ts_ for dt in range(-P, 2) if 0 <= t + dt <= T}); shifted.append({t + 1 for t in ts_})
        _, caps = capture(parts, ed, want=want, shifted=shifted)
        cur.clear()
        for e, c in zip(grp, caps):
            cur[e] = c
            for t, lg in c["donor"].items():
                donors[(e, t)] = lg
            for t, lg in c["top"].items():
                tops[(e, t)] = lg
        rows_g = [r for r in rows if r[0] in set(grp)]
        dr = one_step(model, cfg, R, enc, sub, rows_g, feat_of, motion_of, variants, seed=20261123 + 1009 * k0)
        for v in variants:
            drawn[v].update(dr[v])
        print("episodes", k0 + len(grp), "of", len(eps_r), flush=True)
    res = {"update": update, "variants": {}}
    zs = {}
    for v in variants:
        z = PR.cells(L, so, rows, drawn[v], rterr); zs[v] = z
        res["variants"][v] = PM.summarise(z, np.random.default_rng(0), reps=300 if smoke else 1000)
    keys = cell_keys(L, so, rows, rterr)
    c = zs[variants[0]]
    assert len(keys) == len(c["agree"])
    if update:
        wcls = np.full(len(keys), -1); right_top = np.zeros(len(keys), bool)
        for i, (e, t, kk) in enumerate(keys):
            dn = donors.get((e, t))
            if dn is not None and bool(dn[2][kk]):
                fr, ce = int(dn[0][kk]), int(dn[1][kk])
                if ce < MAP:
                    wcls[i] = int(rterr[e][fr][ce // 9, ce % 9])
            tp = tops.get((e, t))
            if tp is not None and bool(tp[2][kk]) and int(tp[1][kk]) < MAP:
                right_top[i] = true_cell(L, so, e, int(tp[0][kk]), int(tp[1][kk])) == true_cell(L, so, e, t, kk)
        base = (c["context"] == "surprising") & (c["group"] != "first") & (wcls >= 0) & (wcls != c["cls"])
        takes = {v: float((zs[v]["drawn"][base] == wcls[base][:, None]).mean()) if base.any() else None for v in ("correct", "empty", "wrong")}
        res["identity"] = {"cells": int(base.sum()), "takes_donor_class": takes,
                           "wrong_minus_empty": (takes["wrong"] - takes["empty"]) if base.any() else None}
        rev = (c["context"] == "surprising") & (c["group"] != "first")
        gain = zs["correct"]["agree"] - zs["empty"]["agree"]
        res["per_read"] = {"best_candidate_is_the_cell_share": float(right_top[rev].mean()) if rev.any() else None,
                           "gain_when_right": float(gain[rev & right_top].mean()) if (rev & right_top).any() else None,
                           "gain_when_wrong": float(gain[rev & ~right_top].mean()) if (rev & ~right_top).any() else None,
                           "cells_wrong": int((rev & ~right_top).sum())}
    (HERE / f"eval_{update}{'_smoke' if smoke else ''}.json").write_text(json.dumps(res, indent=1, default=float) + "\n")
    print(json.dumps({k: res[k] for k in res if k != "variants"}, default=float), flush=True)


class DreamMemory(PL.PlaceMemory):
    """Dream rows as lanes: each a copy of one episode's memory as of the start frame (the snapshot), with room for H
    dreamed frames, written to an overlay that only adds new places (decision 6's dream flow). Dreamed frames carry the
    view key of what was dreamed."""

    def __init__(self, parts, src, b, snap, t, H, rows):
        super().__init__(parts, rows, t + 1 + H)
        n = t + 1
        self.TH[:, :n] = snap["TH"][:n]
        for name in ("wm", "tok", "light", "g", "win", "unc", "vkey"):
            getattr(self, name)[:, :n] = getattr(src, name)[b, :n]
        self.n[:] = n

    def write_dream(self, pose, p, v, g, fix):
        """A dreamed frame at code pose: its cells are written only where no stored entry is within WIDTH of the same
        place (codes read back through the transition)."""
        tab = PL.tables(self.p); i = int(self.n[0])
        world = tab["world"]
        pd = self.dec(self.psi)
        places = self.dec(pose)[:, None] + pd[None]
        near = torch.zeros(self.B, NCELL, dtype=torch.bool, device=DEV)
        for a in range(0, i, 512):
            b_ = min(i, a + 512)
            Pe = (self.dec(self.TH[:, a:b_])[:, :, None] + pd[None, None]).reshape(self.B, -1, 2)
            wv = self.wm[:, a:b_].reshape(self.B, -1)
            near |= (((Pe[:, None] - places[:, :, None]).abs().max(-1).values < PL.WIDTH) & wv[:, None]).any(-1)
        self.TH[:, i] = pose; self.wm[:, i] = world[None] & ~near
        self.vkey[:, i] = self.p["key"](p[:, tab["cells"]], v)
        self.tok[:, i] = p.half(); self.light[:, i] = v; self.g[:, i] = g.half(); self.win[:, i] = M.window(fix)
        self.unc[:, i] = 0; self.dream[:, i] = True
        self.n += 1


@contextmanager
def shared_noise(gen, B, arms, MF):
    """The same rendering noise for draw k in every arm (Codex)."""
    randn = torch.randn

    def paired(shape, *a, **k):
        if k.get("generator") is gen and len(shape) and shape[0] == B:
            z = randn((MF, *shape[1:]), *a, **k)
            return z.repeat((arms,) + (1,) * (z.ndim - 1))
        return randn(shape, *a, **k)
    torch.randn = paired
    try:
        yield
    finally:
        torch.randn = randn


def reading4(update, smoke=False, H=16, MF=4):
    """Reading 4: 16-step self-fed dreams under the recorded commands, from real starts, in four matched arms with the same
    rendering noise for each draw (Codex):
    - memory: the motion model's sample, the world told it;
    - empty: the same sampled motion, with empty memory (memory's effect at the same motion);
    - recorded: the recorded motion, the world told it (the cost of motion errors);
    - opposite: on movement commands the world told the other outcome (moved where the record was blocked, and still
      where it moved), with the location following what it is told (does the world use the input?).
    Scored on world cells entering view that the real prefix verified and that the simulator says are unchanged, pooled
    over motion outcomes, by gap since the cell was last seen; paired episode-bootstrap intervals; and, by S2's shift
    reader on consecutive drawn frames, whether the drawn camera shift follows the motion told."""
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
    acc = defaultdict(lambda: [0, 0])                                    # (arm, band, episode) -> [agree, cells]
    follow = defaultdict(lambda: [0, 0])                                 # (arm, told moved?) -> [drawn shift = told, steps]
    mright = [0, 0]
    eps_d = list(plan)
    for k0 in range(0, len(eps_d), LANES):
        grp = eps_d[k0:k0 + LANES]
        ed = [episode_dict(L, so, e, enc[sub[e]]) for e in grp]
        wf = [{t + dt for t in plan[e] for dt in range(1 - P, 1)} for e in grp]
        mem_c, cc = capture(parts, ed, want=wf, snap=[set(plan[e]) for e in grp])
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
                with torch.no_grad(), shared_noise(g, Bn, A_, MF), TR.autocast(DEV, cfg):
                    for dt in range(1 - P, 1):
                        ctx = cc[b]["feat"][t + dt].to(DEV).float()[None].expand(Bn, -1, -1, -1).clone()
                        ctx[sl["empty"]] = 0
                        den.place_input = ctx[:, None]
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
                        f, _ = dm.read(dm.n.clone(), pose, Fm=t + j)
                        f[sl["empty"]] = 0
                    with torch.no_grad(), shared_noise(g, Bn, A_, MF), TR.autocast(DEV, cfg):
                        memc = S.cond(model.belief.memory(bp)[:, None], rs[:, None])
                        den.place_input = f[:, None]; den.motion_input = step[:, None]
                        out = tuple(x[:, 0].float() for x in M.sample(den, dims, pa[:, None], memc, fixj[:, None], cache, cfg, g))
                        reads0, _, _ = S.history(model, out[0], state=rm)
                        h = model.outcome.features(bp, S.embed(model, M.Percept(*out, fixj), reads0)).float()
                        ur, ud = torch.rand(MF, device=DEV, generator=gm).repeat(A_), torch.rand(MF, device=DEV, generator=gm).repeat(A_)
                        r = model.outcome.bin_value[(ur[:, None] > model.outcome.bin_logp(h).exp().cumsum(-1)).sum(-1).clamp_max(len(model.outcome.bin_value) - 1)]
                        done = ud > torch.sigmoid(model.outcome.cont_logit(h, r).float())   # shared draws across arms (Codex)
                        reads1, _, next_rm = S.history(model, out[0], state=rm)
                        emb = S.embed(model, M.Percept(*out, fixj), reads1)
                        nxt = torch.full((Bn,), int(en["action"][t + j]) if j < H else 0, device=DEV, dtype=torch.long)
                        yy, carry = model.belief(model.belief.tokens(emb[:, None], r[:, None], done[:, None], nxt[:, None]), carry)
                        cache = M.context_pass(den, tuple(x[:, None] for x in out), pa[:, None], memc, fixj[:, None], cache, cfg, g)
                    bp, rs, rm = yy[:, 1].float(), next_rm, next_rm
                    with torch.no_grad():
                        dm.write_dream(pose, out[0], out[2], out[1], fixj)
                        sh = R["shift"](S2.shift_x(last_p[:, None], out[0][:, None]).reshape(Bn, -1).half())["shift"].argmax(-1).cpu().numpy()
                    drawn_shift = S2.DELTA[sh]                           # [Bn, 2] the camera shift the drawing shows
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
    (HERE / f"dream_{update}{'_smoke' if smoke else ''}.json").write_text(json.dumps(res, indent=1, default=float) + "\n")
    print(json.dumps(res, default=float), flush=True)


def smoke():
    """A 30-update fine-tune into run_smoke/, then both readings on 8 episodes."""
    global RUN
    import shutil
    RUN = HERE / "run_smoke"; RUN.mkdir(exist_ok=True)
    shutil.copy(PL.RUN / "place.pt", RUN / "place.pt")
    PL.RUN = RUN
    train(updates=30, saves=(30,))
    reading1(30, smoke=True); reading4(30, smoke=True)


if __name__ == "__main__":
    a = sys.argv
    {"train": lambda: train(), "reading1": lambda: reading1(int(a[2]), len(a) > 3), "reading4": lambda: reading4(int(a[2]), len(a) > 3),
     "smoke": smoke, "readings": lambda: (reading1(int(a[2])), reading4(int(a[2])))}[a[1]]()
