"""Diagnosis of the frame score (RESULTS.md, after prior_only.py): which frames the trained score prefers, and which
drawn cells' read pushed it there (its training signal).

Run on stage B's own training streams: the first CHUNKS chunks from P1.5's stream state, with statistics on chunks after
WARM (once the lanes' memories have filled). The trained world is update 2000.

A drawn world cell is one of three kinds:
- 'previous': the previous frame shows its place (the denoiser's own context holds it);
- 'memory': the previous frame doesn't show it, but an earlier stored frame does (the place memory's job);
- 'new': no stored frame shows it.

1. **The fetch's preferences** (setting "trained").
   - Every stored frame is scored three ways: the prior only, the trained score at update 1000, and at 2000.
   - For each way, its top 4: their age, facts, and the share of 'memory' cells whose place they show, by the age of
     the newest frame that shows it.
   - The learned part (score minus prior times entering share) is regressed on the frames' facts within each drawn
     frame. Its level (the mean over candidates) is set against its spread within a drawn frame.
2. **The training signal.**
   - The world's G1 loss is differentiated with respect to an offset per (drawn cell, fetched frame), added to the
     read's logits beside the score. Its sum over a frame's drawn cells is the score's gradient.
   - The signal is split by the drawn cell's kind, and by whether the fetched frame shows that cell's place.
   - It is taken twice:
     - "trained": the trained score fetches and is read, which is what pushed the score at the end;
     - "prior": the prior fetches and is read with the trained read, which is what would push the starting ranking
       once the read works.
   - The fetch follows training: the top 4 and 4 sampled by score, with stage B's explore seed.

Output: score_diag.json. Engineering: the read is the explicit form (the fused one equals it, check `fused`).

    MAMBA_DETERMINISTIC=1 LOC_DEVICE=cuda JAX_PLATFORMS=cpu PYTHONPATH=$PWD .venv/bin/python \
        -m artifacts.experiments.20261126_frame_read.score_diag
    (SCORE_RUN=run_continued for the continued-optimizer world)
"""
import importlib, json, math, os, sys, time

import numpy as np
import torch
from torch.utils.checkpoint import checkpoint

W = importlib.import_module("artifacts.experiments.20261126_frame_read.world")
FR, PL, PR, S2, D, M, TR = W.FR, W.PL, W.PR, W.S2, W.D, W.M, W.TR
DEV, MAP, PH, RD, SB, HERE = W.DEV, W.MAP, W.PH, W.RD, W.SB, W.HERE
CHUNKS, WARM = (int(sys.argv[1]), int(sys.argv[2])) if len(sys.argv) > 2 and sys.argv[1].isdigit() else (60, 20)
KINDS = ("previous", "memory", "new")
BANDS = ((2, 16), (17, 64), (65, 10 ** 9))
# SCORE_RUN=run_continued: the world fine-tuned continuing P1.5's optimizer (continued_stage_b.py); outputs get its suffix
RUNDIR = HERE / os.environ.get("SCORE_RUN", "run")
SUFFIX = "" if RUNDIR == W.RUN else "_" + RUNDIR.name
OUT_JSON = RUNDIR / "score_diag.json" if os.path.isabs(os.environ.get("SCORE_RUN", "run")) else HERE / f"score_diag{SUFFIX}.json"   # an absolute run: its own folder
FIT = ["entering", "view", "beyond_window", "glimpse_view", "glimpse_entering", "view_key", "log_age", "is_previous", "in_window"]


def cover_of(mem, b, t, xq, Fm):
    """FrameMemory.facts' cover: [Q, Fm, nW], which of the drawn view's world cells each stored frame shows; ok [Q, Fm]."""
    rel = FR.relations(mem.p)
    fr = torch.arange(Fm, device=DEV)
    stored = mem.wm[b, :Fm]
    ok = (fr[None] < t[:, None]) & stored.any(-1)
    dx = mem.dec(xq)[:, None] - mem.dec(mem.TH[b, :Fm])
    q = torch.round(dx / PL.WIDTH).long() - rel["lo"]
    inr = (q >= 0).all(-1) & (q < rel["span"]).all(-1)
    qc = torch.minimum(q.clamp(min=0), rel["span"] - 1)
    row = torch.where(inr & ok, rel["lut"][qc[..., 0], qc[..., 1]], -1)
    return rel["mask"][row.clamp(min=0)] & (row >= 0)[..., None], ok


def kinds_of(cover, t):
    """Each drawn world cell's kind [Q, nW] (0 previous, 1 memory, 2 new) and, for memory cells, the age of the newest
    earlier frame that shows its place."""
    Q, Fm, _ = cover.shape
    fr = torch.arange(Fm, device=DEV)
    qi = torch.arange(Q, device=DEV)
    prev = cover[qi, (t - 1).clamp(min=0, max=Fm - 1)] & (t > 0)[:, None]
    early = cover & (fr[None, :, None] < (t - 1)[:, None, None])
    newest = torch.where(early, fr[None, :, None], -1).amax(1)                    # [Q, nW]
    kind = torch.where(prev, 0, torch.where(newest >= 0, 1, 2))
    return kind, torch.where(newest >= 0, t[:, None] - newest, -1)


def top_frames(s, ok, k):
    """The top k valid frames (exact ties: the newer first, as FrameMemory.fetch)."""
    Fm = s.shape[1]
    s = s.masked_fill(~ok, -float("inf")) + 1e-6 * torch.arange(Fm, device=DEV) / Fm
    v, i = s.topk(min(k, Fm), -1)
    return i, torch.isfinite(v)


def explicit_read(den, cell, pin):
    """world.install's explicit read, with pin["delta"] [b, t, MAP, K] added to the logits beside the frame score."""
    nh, hd = RD["heads"], RD["head_dim"]
    kok = pin["kok"]
    b, t, K, nW = kok.shape
    cellok = den.mem_world.expand(b, t, -1)
    s = den.mem_score(pin["facts"], pin["belief"])
    q = den.mem_q(cell).unflatten(-1, (nh, hd))
    k_, v_ = den.mem_kv(pin["content"].to(cell.dtype)).unflatten(-1, (2, nh, hd)).unbind(-3)
    with torch.autocast(device_type=cell.device.type, enabled=False):
        pq = den.mem_rel(pin["xq"].float()[..., None, :] + den.mem_psi[:MAP])
        pk = den.mem_rel(pin["fth"].float()[..., None, :] + den.mem_psi[den.mem_cells])
        A, Bc = den.mem_place.unbind(1)
        cq, sq = pq.cos()[..., None, :], pq.sin()[..., None, :]
        Qp = torch.cat([A * cq + Bc * sq, A * sq - Bc * cq], -1)
        Kp = torch.cat([pk.cos(), pk.sin()], -1)
    nk, nv = den.mem_null.unflatten(-1, (2, nh, hd))
    lp = torch.einsum("btchp,btknp->btchkn", Qp, Kp)
    lc = torch.einsum("btchd,btknhd->btchkn", q, k_).float() / hd ** 0.5
    logit = lc + lp + s.float()[:, :, None, None, :, None] + pin["delta"].float()[:, :, :, None, :, None]
    ok = kok[:, :, None, None] & cellok[:, :, :, None, None, None]
    logit = logit.masked_fill(~ok, -1e4).flatten(-2)
    ln = torch.einsum("btchd,hd->btch", q, nk.to(q.dtype)).float() / hd ** 0.5
    att = torch.cat([logit, ln[..., None]], -1).softmax(-1)
    o = torch.einsum("btchn,btnhd->btchd", att[..., :-1].to(v_.dtype), v_.flatten(2, 3)) + att[..., -1:].to(v_.dtype) * nv.to(v_.dtype)
    return den.mem_out(o.flatten(-2).to(cell.dtype)).to(cell.dtype)


class Stats:
    def __init__(self):
        self.d = {}

    def add(self, key, v, n=1):
        a = self.d.setdefault(key, [0.0, 0])
        a[0] += float(v); a[1] += n

    def out(self):
        return {k: (v[0] / v[1] if v[1] else None) for k, v in sorted(self.d.items())}


def score_copies(parts, Bd):
    """The frame score three ways: the prior only, update 1000, update 2000."""
    out = {}
    for name, u in (("prior", 2000), ("u1000", 1000), ("u2000", 2000)):
        sc = FR.FrameScore(Bd).to(DEV)
        st = torch.load(RUNDIR / f"denoiser_{u}.pt", map_location=DEV, weights_only=False)["read"]
        sc.load_state_dict({k[len("mem_score."):]: v for k, v in st.items() if k.startswith("mem_score.")})
        if name == "prior":
            with torch.no_grad():
                sc.out.weight.zero_(); sc.out.bias.zero_()
        out[name] = sc.eval()
    return out


def run(setting, prefs, prev_slot=False):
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
    for prm in den.parameters():
        prm.requires_grad_(False)
    if setting == "prior":
        with torch.no_grad():
            den.mem_score.out.weight.zero_(); den.mem_score.out.bias.zero_()
    model.gaze_forecast = None
    model.train()
    den.checkpoint = cfg["p1"]["activation_checkpointing"]
    orig_embed = type(den).embed.__get__(den)
    TILE = W.TILE

    def embed(x, memory, fix):                                           # world.install's with_memory, explicit read
        tok, ang = orig_embed(x, memory, fix)
        pin = den.place_input
        if pin is None:
            return tok, ang
        if pin["kok"].shape[0] != tok.shape[0]:
            pin = den.place_sub
        cell = tok[..., :MAP, :]
        outs = [checkpoint(explicit_read, den, cell[:, a:a + TILE], {k: v[:, a:a + TILE] for k, v in pin.items() if k != "frames"},
                           use_reentrant=False) for a in range(0, cell.shape[1], TILE)]
        return torch.cat([cell + torch.cat(outs, 1), tok[..., MAP:, :]], -2), ang
    den.embed = embed

    split = D.load_split(cfg)
    streams = PR.PosStreams(split["train"], d["streams"], P, seed=ck["world_seed"], targets_offsets=D.frame_offsets(split["train"]))
    streams.load_state(ck["streams"])
    spos, start = PR.label_positions(split["train"])
    carry, cache, record = ck["carry"], ck["cache"].to(DEV), ck["record"].to(DEV)
    sb = FR.ChunkMemory(parts, d["streams"], split["train"], spos, start, Bd)
    mem = sb.mem
    rel = FR.relations(parts)
    cells = rel["cells"]
    scores = score_copies(parts, Bd) if prefs else None
    side, state = {}, {"chunk": 0}
    S1, S2_ = Stats(), Stats()
    fit = {n: [] for n in ("u1000", "u2000")}
    rng = np.random.default_rng(0)
    orig_fetch = mem.fetch

    def fetch(score, b, t, xq, belief, k, explore=0, gen=None, unc_now=None):
        out = orig_fetch(score, b, t, xq, belief, k, explore, gen, unc_now)
        Fm = max(int(t.max()), 1)
        if prev_slot:                                                    # the previous frame always read: it takes the last sampled slot
            with torch.no_grad():
                pf = (t - 1).clamp(min=0)
                have = ((out["frames"] == pf[:, None]) & out["fok"]).any(1) | (t == 0)
                fr2, fok2 = out["frames"].clone(), out["fok"].clone()
                fr2[~have, -1] = pf[~have]; fok2[~have, -1] = True
                f_, _ = mem.facts(b, t, xq, Fm, unc_now)
                c, fth, kok = mem.content(b, fr2, fok2)
                out.update({"frames": fr2, "fok": fok2, "content": c.half(), "fth": fth.float(), "kok": kok,
                            "facts": (torch.gather(f_, 1, fr2[..., None].expand(-1, -1, FR.NF)) * fok2[..., None]).float()})
        with torch.no_grad():
            cov, ok = cover_of(mem, b, t, xq, Fm)
            kind, mlag = kinds_of(cov, t)
            qi = torch.arange(len(b), device=DEV)
            shows = cov[qi[:, None], out["frames"]] & out["fok"][..., None]       # [Q, K, nW]
            for i in range(len(b)):                                      # the rows this chunk trains are fetched in this chunk
                side[(int(b[i]), int(t[i]))] = (kind[i], mlag[i], shows[i])
            if prefs and state["chunk"] > WARM:
                f_, ok2 = mem.facts(b, t, xq, Fm, unc_now)
                fr = torch.arange(Fm, device=DEV)
                age = (t[:, None] - fr[None]).float()
                memc = kind == 1
                for name, sc in scores.items():
                    s = sc(f_, belief)
                    idx, iok = top_frames(s, ok2, RD["frames"])
                    fc = cov[qi[:, None], idx] & iok[..., None]
                    hit = fc.any(1)
                    for lo, hi in BANDS:
                        m_ = memc & (mlag >= lo) & (mlag <= hi)
                        S1.add(f"{name}/memory_cells_shown/{lo}-{hi}", (hit & m_).sum(), int(m_.sum()))
                    S1.add(f"{name}/memory_cells_shown/all", (hit & memc).sum(), int(memc.sum()))
                    a_ = torch.gather(age, 1, idx)[iok]
                    S1.add(f"{name}/fetched/previous_frame_share", (a_ == 1).float().sum(), len(a_))
                    S1.add(f"{name}/fetched/in_window_share", (a_ <= FR.WINDOW).float().sum(), len(a_))
                    S1.add(f"{name}/fetched/log_age", torch.log1p(a_).sum(), len(a_))
                    ff = torch.gather(f_, 1, idx[..., None].expand(-1, -1, FR.NF))[iok]
                    for j, fn in enumerate(FR.FACTS[:6]):
                        S1.add(f"{name}/fetched/{fn}", ff[:, j].sum(), len(ff))
                    if name != "prior":
                        lrn = (s - sc.prior * f_[..., 0]).masked_fill(~ok2, float("nan"))
                        mu = torch.nanmean(lrn, 1)
                        sd = torch.sqrt(torch.nanmean((lrn - mu[:, None]) ** 2, 1))
                        S1.add(f"{name}/learned/level_mean_over_candidates", mu.nansum(), int(torch.isfinite(mu).sum()))
                        S1.add(f"{name}/learned/spread_within_drawn_frame", sd.nansum(), int(torch.isfinite(sd).sum()))
                        pv = (sc.prior * f_[..., 0]).masked_fill(~ok2, float("nan"))
                        pm = torch.nanmean(pv, 1)
                        S1.add(f"{name}/prior_part/spread_within_drawn_frame", torch.sqrt(torch.nanmean((pv - pm[:, None]) ** 2, 1)).nansum(), int(torch.isfinite(pm).sum()))
                        for i in rng.choice(len(b), size=min(8, len(b)), replace=False):
                            v_ = torch.nonzero(ok2[i])[:, 0]
                            if len(v_) < 4:
                                continue
                            pick = v_[torch.as_tensor(rng.choice(len(v_), size=min(48, len(v_)), replace=False), device=DEV)]
                            ai = age[i, pick]
                            X = torch.cat([f_[i, pick, :6], torch.log1p(ai)[:, None], (ai == 1).float()[:, None], (ai <= FR.WINDOW).float()[:, None]], 1)
                            y = lrn[i, pick]
                            fit[name].append((X - X.mean(0)).cpu().numpy())
                            fit[name][-1] = (fit[name][-1], (y - y.mean()).cpu().numpy())
        return out
    mem.fetch = fetch

    gen = torch.Generator(device=DEV)
    base, micro = ck["state"]["update"], SB["micro_batches_at_64"]
    boot_cfg = ck["world_seed"]
    t0 = time.time()
    for u in range(1, CHUNKS + 1):
        state["chunk"] = u
        chunk = streams.next(64)
        ei, ts, valid = chunk["ep_index"], chunk["ts"], chunk["valid"]
        side.clear()
        fr = torch.as_tensor(chunk["frames"], device=DEV)
        fx = torch.as_tensor(chunk["fixation"], device=DEV)
        with torch.no_grad(), TR.autocast(DEV, cfg):
            Pc = model.perception(fr, fx)
        bel = W.beliefs(model, chunk, carry, cache, record, cfg, np.array_split(np.arange(d["streams"]), W.BELIEF_GROUPS), Pc)
        gen.manual_seed(SB["explore_seed"] + base + u)
        pin, motion = sb.feats(chunk, Pc, bel, den.mem_score, gen)
        del Pc, bel
        boot = TR.bootstrap_rows(cfg, boot_cfg, base + u)
        for rows in np.array_split(np.arange(d["streams"]), micro):
            rr = torch.as_tensor(rows, device=DEV)
            pm = W.select(pin, rr)
            L = pm["kok"].shape[1]
            pm["delta"] = torch.zeros(len(rows), L, MAP, pm["kok"].shape[2], device=DEV, requires_grad=True)
            den.place_input = pm
            den.motion_input = motion[rows]
            terms, c_new, cache_new, rec_new = TR.p1_losses(model, D.select(chunk, rows), M.carry_rows(carry, rows), cache[rows],
                                                            None, cfg, boot[rows], base + u, None, record[rows], None)
            terms["g1"].backward()
            M.carry_put(carry, rows, c_new)
            cache[rows], record[rows] = cache_new, rec_new
            if u <= WARM:
                continue
            g = -pm["delta"].grad[:, :, cells]                           # [r, L, nW, K]: ascent on each (drawn cell, frame) offset
            fok = pm["fok"]
            facts = pm["facts"]
            for ri, b in enumerate(rows):
                for j in range(P, L):                                    # the frames the loss trains
                    if not valid[b, j] or ei[b, j] < 0:
                        continue
                    key = (int(b), int(ts[b, j]))
                    if key not in side:
                        continue
                    kind, mlag, shows = side[key]
                    ok_ = fok[ri, j]
                    if prev_slot:                                        # the fixed slot is not ranked
                        ok_ = ok_ & (facts[ri, j][:, 7] * math.log(1000.0) > math.log(2.5))   # age above 1.5
                    if int(ok_.sum()) < 2:
                        continue
                    gg = g[ri, j][:, ok_]                                # [nW, K']
                    sh = shows[ok_].T                                    # [nW, K']
                    for kk, kn in enumerate(KINDS):
                        m_ = (kind == kk)[:, None].expand_as(gg)
                        S2_.add(f"{setting}/level_per_drawn_frame/{kn}", (gg * m_).sum(), 1)
                        if kk == 1:
                            S2_.add(f"{setting}/level_per_drawn_frame/memory_shown", (gg * (m_ & sh)).sum(), 1)
                            S2_.add(f"{setting}/level_per_drawn_frame/memory_not_shown", (gg * (m_ & ~sh)).sum(), 1)
                    # the ranking: each fetched frame's gradient, centred within the drawn frame, against its facts
                    ff = facts[ri, j][ok_].float()
                    age = torch.expm1(ff[:, 7] * math.log(1000.0))
                    xs = {"entering": ff[:, 0], "view": ff[:, 1], "beyond_window": ff[:, 2], "log_age": torch.log1p(age)}
                    for kk, kn in enumerate(KINDS + ("all",)):
                        if kn == "all":
                            Gk = gg.sum(0)
                        else:
                            Gk = (gg * (kind == kk)[:, None]).sum(0)
                        Gc = Gk - Gk.mean()
                        for xn, xv in xs.items():
                            xc = xv - xv.mean()
                            S2_.add(f"{setting}/ranking_cov/{kn}/{xn}", (Gc * xc).mean(), 1)
                        S2_.add(f"{setting}/ranking_sq/{kn}", (Gc ** 2).mean(), 1)
                    for xn, xv in xs.items():
                        xc = xv - xv.mean()
                        S2_.add(f"{setting}/ranking_var/{xn}", (xc ** 2).mean(), 1)
                    # memory cells: is the ascent on the frames that show the cell's place?
                    mm = (kind == 1)
                    if bool(mm.any()):
                        S2_.add(f"{setting}/memory_cells/ascent_on_frames_showing_place", (gg[mm] * sh[mm]).sum() / mm.sum(), 1)
                        S2_.add(f"{setting}/memory_cells/ascent_on_other_frames", (gg[mm] * ~sh[mm]).sum() / mm.sum(), 1)
                    pp = (kind == 0)
                    if bool(pp.any()):
                        S2_.add(f"{setting}/previous_cells/ascent_on_frames_showing_place", (gg[pp] * sh[pp]).sum() / pp.sum(), 1)
                        S2_.add(f"{setting}/previous_cells/ascent_on_other_frames", (gg[pp] * ~sh[pp]).sum() / pp.sum(), 1)
                    S2_.add(f"{setting}/cells/previous", int((kind == 0).sum()), 1)
                    S2_.add(f"{setting}/cells/memory", int((kind == 1).sum()), 1)
                    S2_.add(f"{setting}/cells/new", int((kind == 2).sum()), 1)
        den.place_input = den.place_sub = None
        if u % 10 == 0:
            print(setting, u, f"{(time.time() - t0) / u:.2f} s/chunk", flush=True)
    fits = {}
    for name, rows_ in fit.items():
        if not rows_:
            continue
        X = np.concatenate([r[0] for r in rows_]); y = np.concatenate([r[1] for r in rows_])
        sx = X.std(0) + 1e-9
        coef, *_ = np.linalg.lstsq(X / sx, y, rcond=None)
        r2 = 1 - ((y - (X / sx) @ coef) ** 2).sum() / (y ** 2).sum()
        fits[name] = {"standardised_coefficients": dict(zip(FIT, coef.tolist())), "r2_within_drawn_frame": float(r2), "n": int(len(y))}
    return S1.out(), S2_.out(), fits


def main():
    if "prev_slot" in sys.argv:
        _, g3, _ = run("prior", False, prev_slot=True)
        (HERE / "score_diag_prev_slot.json").write_text(json.dumps({"chunks": CHUNKS, "warm": WARM, "signal_prior_prev_slot": g3}, indent=1, default=float) + "\n")
        print(json.dumps(g3, indent=1, default=float))
        return
    res = {"chunks": CHUNKS, "warm": WARM}
    p, g, f = run("trained", True)
    res["preferences"], res["signal_trained"], res["learned_part_fit"] = p, g, f
    torch.cuda.empty_cache()
    _, g2, _ = run("prior", False)
    res["signal_prior"] = g2
    OUT_JSON.write_text(json.dumps(res, indent=1, default=float) + "\n")
    print(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
