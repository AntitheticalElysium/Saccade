"""Where does the split score's drift toward recent frames come from? (diagnosis after RESULTS.md, one measurement)

**The question.** With the split, only memory cells train the ranking, yet the score still drifts toward recent frames.
Memory cells shown by the top 4 fall from 0.979 to 0.862 by update 1000 and to 0.773 by 2000, and the drift makes the
memory cells' own loss worse. Three candidate sources:
- **the contrast (the claim):** the training fetch is the top 4 plus 4 frames sampled by score. With the score's spread
  (about 0.1) far below the Gumbel noise's (about 1.3), those 4 are close to uniform over the store, so mostly old frames
  that show none of the drawn frame's memory places. Memory cells' ranking gradient lowers them against the top 4, which
  the starting rule fills with recent frames (newest first on ties), so the score learns that old means low;
- **within the top 4 (competing):** among the frames that show a memory cell's place, the recent ones help it more;
- **the level (competing):** the level's gradient comes from every cell, and it reaches the shared MLP, whose update
  also reorders frames.

**The measurement.** The split world at update 1000 (its denoiser, read and score) is run on stage B's training
streams, with its training fetch (the top 4 and 4 sampled, stage B's explore seed) and no update.
- For each drawn frame, the ascent on each fetched frame's score is taken per drawn cell (score_diag's offsets), and
  the split's gradient into the score MLP is formed from it exactly as training forms it:
  - the level gets the ascent of every cell, shared equally by the fetched frames;
  - the ranking gets the memory cells' ascent, centred over the fetched frames.
- The ranking's weights are split into three parts that add up to it:
  - centred within the top 4;
  - centred within the sampled 4;
  - the two groups' means against the overall mean.
- Each of the four parts is a gradient on the MLP's parameters, summed over each update's micro-batches and averaged over
  updates (Adam's first moment). Each is scaled by one shared per-parameter preconditioner, the RMS of the total gradient
  over updates (Adam's second moment; the run's optimizer state wasn't saved), and by nothing (raw).
- **Each part's induced change** on every stored frame's score (a forward-mode derivative) is taken on a sample of drawn
  frames. Its within-frame covariance with log age gives each part's share of the pull toward recent frames; the shares
  add up to 1.

**The check.** The total predicted change is compared with the observed one from update 1000 to 2000, on the same
frames: their correlation within drawn frames, and the sign of each one's log-age covariance.

Output: run/drift_source.json.

    MAMBA_DETERMINISTIC=1 LOC_DEVICE=cuda JAX_PLATFORMS=cpu PYTHONPATH=$PWD .venv/bin/python \
        -m artifacts.experiments.20261126_score_split.drift_source
"""
import importlib, json, math, sys, time
from pathlib import Path

import numpy as np
import torch
from torch.func import functional_call, jvp
from torch.utils.checkpoint import checkpoint

SD = importlib.import_module("artifacts.experiments.20261126_frame_read.score_diag")
W, FR, PL, PR, S2, D, M, TR = SD.W, SD.FR, SD.PL, SD.PR, SD.S2, SD.D, SD.M, SD.TR
DEV, MAP, RD, SB = SD.DEV, SD.MAP, SD.RD, SD.SB
HERE = Path(__file__).resolve().parent
RUNDIR = HERE / "run"
UPDATE = 1000
CHUNKS, WARM = (int(sys.argv[1]), int(sys.argv[2])) if len(sys.argv) > 2 else (60, 20)
PARTS = ("level", "rank_within_top", "rank_within_sampled", "rank_between")
SAMPLE_PER_CALL, SAMPLE_MAX = 4, 1500
LOG1000 = math.log(1000.0)


def score_at(u, Bd):
    sc = FR.FrameScore(Bd).to(DEV)
    st = torch.load(RUNDIR / f"denoiser_{u}.pt", map_location=DEV, weights_only=False)["read"]
    sc.load_state_dict({k[len("mem_score."):]: v for k, v in st.items() if k.startswith("mem_score.")})
    return sc.eval()


def main():
    assert __import__("os").environ.get("MAMBA_DETERMINISTIC") == "1"
    parts = PL.load()
    ck = torch.load(S2.P15, map_location=DEV, weights_only=False)
    model, cfg = S2.AI.load(S2.P15)
    d, P = cfg["data"], cfg["data"]["context_prefix"]
    for prm in model.parameters():
        prm.requires_grad_(False)
    den = model.denoiser
    Bd = W.belief_dim(cfg)
    W.install(den, parts, Bd)
    st = torch.load(RUNDIR / f"denoiser_{UPDATE}.pt", map_location=DEV, weights_only=False)
    den.load_state_dict(st["read"], strict=False); parts["calib"].load(st["calib"])
    for prm in den.parameters():
        prm.requires_grad_(False)
    model.gaze_forecast = None
    model.train()
    den.checkpoint = cfg["p1"]["activation_checkpointing"]
    orig_embed = type(den).embed.__get__(den)
    TILE = W.TILE

    def embed(x, memory, fix):                                           # score_diag's explicit read with the offsets
        tok, ang = orig_embed(x, memory, fix)
        pin = den.place_input
        if pin is None:
            return tok, ang
        if pin["kok"].shape[0] != tok.shape[0]:
            pin = den.place_sub
        cell = tok[..., :MAP, :]
        outs = [checkpoint(SD.explicit_read, den, cell[:, a:a + TILE], {k: v[:, a:a + TILE] for k, v in pin.items() if k != "frames"},
                           use_reentrant=False) for a in range(0, cell.shape[1], TILE)]
        return torch.cat([cell + torch.cat(outs, 1), tok[..., MAP:, :]], -2), ang
    den.embed = embed

    sc = score_at(UPDATE, Bd)                                            # the copy the gradients go into
    names = [n for n, _ in sc.named_parameters()]
    sc2000 = score_at(2000, Bd)
    split = D.load_split(cfg)
    streams = PR.PosStreams(split["train"], d["streams"], P, seed=ck["world_seed"], targets_offsets=D.frame_offsets(split["train"]))
    streams.load_state(ck["streams"])
    spos, start = PR.label_positions(split["train"])
    carry, cache, record = ck["carry"], ck["cache"].to(DEV), ck["record"].to(DEV)
    sb = FR.ChunkMemory(parts, d["streams"], split["train"], spos, start, Bd)
    mem = sb.mem
    rel = FR.relations(parts)
    cells = rel["cells"]
    side, state, samples = {}, {"chunk": 0}, []
    rng = np.random.default_rng(0)
    orig_fetch = mem.fetch

    def fetch(score, b, t, xq, belief, k, explore=0, gen=None, unc_now=None):
        out = orig_fetch(score, b, t, xq, belief, k, explore, gen, unc_now)
        Fm = max(int(t.max()), 1)
        with torch.no_grad():
            cov, ok = SD.cover_of(mem, b, t, xq, Fm)
            kind, mlag = SD.kinds_of(cov, t)
            qi = torch.arange(len(b), device=DEV)
            shows = cov[qi[:, None], out["frames"]] & out["fok"][..., None]
            for i in range(len(b)):
                side[(int(b[i]), int(t[i]))] = (kind[i], shows[i])
            if state["chunk"] > WARM and len(samples) < SAMPLE_MAX:
                f_, ok2 = mem.facts(b, t, xq, Fm, unc_now)
                for i in rng.choice(len(b), size=min(SAMPLE_PER_CALL, len(b)), replace=False):
                    v_ = torch.nonzero(ok2[i])[:, 0]
                    memc = kind[i] == 1
                    if len(v_) < 8 or not bool(memc.any()):
                        continue
                    samples.append({"f": f_[i, v_].float().cpu(), "belief": belief[i].float().cpu(),
                                    "age": (t[i] - v_).float().cpu()})
        return out
    mem.fetch = fetch

    gen = torch.Generator(device=DEV)
    base, micro = ck["state"]["update"], SB["micro_batches_at_64"]
    G = {p: [] for p in PARTS}                                           # per update: {part: [flat grad]}
    desc = SD.Stats()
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
        boot = TR.bootstrap_rows(cfg, ck["world_seed"], base + u)
        gu = {p: [torch.zeros_like(q) for q in sc.parameters()] for p in PARTS}
        for rows in np.array_split(np.arange(d["streams"]), micro):
            rr = torch.as_tensor(rows, device=DEV)
            pm = W.select(pin, rr)
            L, K = pm["kok"].shape[1], pm["kok"].shape[2]
            pm["delta"] = torch.zeros(len(rows), L, MAP, K, device=DEV, requires_grad=True)
            den.place_input = pm
            den.motion_input = motion[rows]
            terms, c_new, cache_new, rec_new = TR.p1_losses(model, D.select(chunk, rows), M.carry_rows(carry, rows), cache[rows],
                                                            None, cfg, boot[rows], base + u, None, record[rows], None)
            (terms["g1"] / micro).backward()                             # training's per-update scale
            M.carry_put(carry, rows, c_new)
            cache[rows], record[rows] = cache_new, rec_new
            if u <= WARM:
                continue
            g = -pm["delta"].grad[:, :, cells]                           # [r, L, nW, K] ascent per (drawn cell, fetched frame)
            wts = {p: torch.zeros(len(rows), L, K, device=DEV) for p in PARTS}
            nk = RD["frames"]
            for ri, b in enumerate(rows):
                for j in range(P, L):
                    if not valid[b, j] or ei[b, j] < 0:
                        continue
                    key = (int(b), int(ts[b, j]))
                    if key not in side:
                        continue
                    kind, shows = side[key]
                    ok_ = pm["fok"][ri, j]
                    n = int(ok_.sum())
                    if n < 2:
                        continue
                    slot = torch.arange(K, device=DEV)
                    top, smp = ok_ & (slot < nk), ok_ & (slot >= nk)
                    Gall = g[ri, j].sum(0)                               # [K] every cell
                    Gm = (g[ri, j] * (kind == 1)[:, None]).sum(0)        # [K] memory cells
                    wts["level"][ri, j] = torch.where(ok_, (Gall * ok_).sum() / n, 0.0)
                    mu = (Gm * ok_).sum() / n
                    if bool(top.any()) and bool(smp.any()):
                        mt, ms = (Gm * top).sum() / top.sum(), (Gm * smp).sum() / smp.sum()
                        wts["rank_within_top"][ri, j] = torch.where(top, Gm - mt, 0.0)
                        wts["rank_within_sampled"][ri, j] = torch.where(smp, Gm - ms, 0.0)
                        wts["rank_between"][ri, j] = torch.where(top, mt - mu, 0.0) + torch.where(smp, ms - mu, 0.0)
                        la = pm["facts"][ri, j][:, 7].float() * LOG1000
                        memshow = (shows[:, kind == 1].any(-1)) if bool((kind == 1).any()) else torch.zeros(K, dtype=torch.bool, device=DEV)
                        desc.add("log_age/top", (la * top).sum(), int(top.sum()))
                        desc.add("log_age/sampled", (la * smp).sum(), int(smp.sum()))
                        desc.add("memory_ascent_per_frame/top", (Gm * top).sum(), int(top.sum()))
                        desc.add("memory_ascent_per_frame/sampled", (Gm * smp).sum(), int(smp.sum()))
                        desc.add("shows_a_memory_place/top", (memshow & top).sum(), int(top.sum()))
                        desc.add("shows_a_memory_place/sampled", (memshow & smp).sum(), int(smp.sum()))
                    else:
                        wts["rank_within_top"][ri, j] = torch.where(ok_, Gm - mu, 0.0)
            with torch.enable_grad():
                s = sc(pm["facts"].float(), pm["belief"].float())        # [r, L, K]
                for p in PARTS:
                    gr = torch.autograd.grad((wts[p] * s).sum(), list(sc.parameters()), retain_graph=True, allow_unused=True)
                    for acc, x in zip(gu[p], gr):
                        if x is not None:
                            acc += x                                     # g already carries training's 1/micro
            del g
        den.place_input = den.place_sub = None
        if u > WARM:
            for p in PARTS:
                G[p].append(torch.cat([x.flatten() for x in gu[p]]))
        if u % 10 == 0:
            print(u, f"{(time.time() - t0) / u:.1f} s/chunk, samples {len(samples)}", flush=True)

    # Adam's moments from the per-update gradients (the shared preconditioner: the RMS of the total)
    Gs = {p: torch.stack(G[p]) for p in PARTS}                           # [U, n_params]
    tot = sum(Gs.values())
    v = tot.pow(2).mean(0).sqrt() + 1e-12
    m = {p: Gs[p].mean(0) for p in PARTS}
    flat = lambda vec: dict(zip(names, torch.split(vec, [q.numel() for q in sc.parameters()])))
    shaped = lambda vec: {n: x.view_as(q) for (n, q), x in zip(sc.named_parameters(), flat(vec).values())}
    params = {n: q.detach() for n, q in sc.named_parameters()}

    def induced(direction, f, belief):
        fn = lambda pr: functional_call(sc, pr, (f, belief))
        _, ds = jvp(fn, (params,), (shaped(direction),))
        return ds

    res = {"update": UPDATE, "chunks": CHUNKS, "warm": WARM, "samples": len(samples), "descriptive": desc.out(),
           "gradient_norm": {p: float(m[p].norm()) for p in PARTS}}
    for pre_name, pre in (("adam", v), ("raw", torch.ones_like(v))):
        dirs = {p: m[p] / pre for p in PARTS}
        cov = {p: 0.0 for p in PARTS + ("total",)}
        covx = {p: {"entering": 0.0, "view": 0.0} for p in PARTS}
        corr_obs, cov_obs, nn_ = 0.0, 0.0, 0
        for smp in samples:
            f, bl = smp["f"].to(DEV), smp["belief"].to(DEV)[None].expand(len(smp["f"]), -1)
            la = torch.log1p(smp["age"].to(DEV))
            lc = la - la.mean()
            dsum = 0
            for p in PARTS:
                ds = induced(dirs[p], f, bl)
                dsum = dsum + ds
                cov[p] += float(((ds - ds.mean()) * lc).mean())
                for xn, xi in (("entering", 0), ("view", 1)):
                    xc = f[:, xi] - f[:, xi].mean()
                    covx[p][xn] += float(((ds - ds.mean()) * xc).mean())
            cov["total"] += float(((dsum - dsum.mean()) * lc).mean())
            with torch.no_grad():
                obs = sc2000(f, bl) - sc(f, bl)
            oc, pc = obs - obs.mean(), dsum - dsum.mean()
            cov_obs += float((oc * lc).mean())
            den_ = float(oc.norm() * pc.norm())
            if den_ > 0:
                corr_obs += float((oc * pc).sum()) / den_; nn_ += 1
        N = max(len(samples), 1)
        res[pre_name] = {
            "log_age_cov": {p: cov[p] / N for p in cov},
            "share_of_log_age_pull": {p: (cov[p] / cov["total"] if cov["total"] else None) for p in PARTS},
            "entering_view_cov": {p: {k: x / N for k, x in covx[p].items()} for p in PARTS},
            "observed_1000_to_2000": {"log_age_cov": cov_obs / N, "within_frame_correlation_with_predicted": corr_obs / max(nn_, 1)},
        }
    out = RUNDIR / "drift_source.json"
    out.write_text(json.dumps(res, indent=1, default=float) + "\n")
    print(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
