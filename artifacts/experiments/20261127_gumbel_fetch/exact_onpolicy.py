"""Does a per-frame fetch score drift to recency when its credit is EXACT? (11-27: the causal test separating credit
fidelity from set dependence.)

**The facts this tests** (same_frame.py, credit_audit.py):
- From an entering set, a fresh frame is worth −0.67%.
- From a fresh set, an entering frame is worth −6.1% (memory cells −82%).
- So exact credit pushes back from an all-recent fetch ten times harder than it pulls toward one fresh frame.
- **Prediction if credit fidelity caused the drift:** a per-frame score trained on exact swaps, at its own sets, holds a
  mixed fetch. If it still drifts to recency, set dependence (or something else) is binding.

**The world:** the score split's at update 2000, frozen.

**The selector:** a fresh FrameScore, with the original architecture, facts and start (the entering share at weight
1). It fetches the top 4 (frames.py `parts["selector"]`).

**Credit**, every chunk, at the selector's OWN sets:
- every 5th frame, the fourth frame of its top 4 swapped for each of four alternatives outside the top 4: the best
  entering share, the newest, the most view share, a random frame;
- the same noise, G1's ramp over signal levels 0, 2, 4 and 6;
- the starting rule's top 4 (E4) evaluated too, for reference.

**The update** is PDist (Atlas, Izacard et al. 2022, section 2.2): the selector's softmax over the five fourth-slot
options against softmax(−(loss − own loss) / T).
- T is the spread's 70th percentile, and requests are weighted by their spread, capped. This is Codex's fit in
  `20261127_learned_selector/predictive_credit.py`.
- AdamW at 2e-3 (Codex's), 4 steps per chunk on that chunk's requests.

Output run/exact_onpolicy_log.json and run/exact_selector_{chunk}.pt.

    MAMBA_DETERMINISTIC=1 LOC_DEVICE=cuda JAX_PLATFORMS=cpu PYTHONPATH=$PWD .venv/bin/python -m \
        artifacts.experiments.20261127_gumbel_fetch.exact_onpolicy
"""
import importlib, json, os, sys, time
from pathlib import Path

import numpy as np
import torch

CA = importlib.import_module("artifacts.experiments.20261127_gumbel_fetch.credit_audit")
SD = importlib.import_module("artifacts.experiments.20261126_frame_read.score_diag")
W, FR, PL, PR, S2, D, M, TR = CA.W, CA.FR, CA.PL, CA.PR, CA.S2, CA.D, CA.M, CA.TR
DEV, SB, MAP = CA.DEV, CA.SB, CA.MAP
RUN = CA.RUN
CHUNKS = int(os.environ.get("EO_CHUNKS", 30))
LEVELS = CA.LEVELS
GROUP, SUBSET = CA.GROUP, CA.SUBSET
SAVES = (10, 20, 30)
LR, STEPS = float(os.environ.get("EO_LR", 2e-3)), 4
TARGET = os.environ.get("EO_TARGET", "all")                              # "memory": credit from memory cells only
TAG = os.environ.get("EO_TAG", "")                                       # output name suffix


def onpolicy_fetch(mem, sel, gen, stats):
    @torch.no_grad()
    def fetch(score, b, t, xq, belief, k, explore=0, g=None, unc_now=None):
        Fm = max(int(t.max()), 1)
        f, ok, mc = mem.facts(b, t, xq, Fm, unc_now, memcell=True)
        Q, Wd = len(b), max(Fm, 9)
        ninf = -float("inf")
        okf = torch.zeros(Q, Wd, dtype=torch.bool, device=DEV); okf[:, :Fm] = ok

        def ranked(v, taken):
            vv = torch.full((Q, Wd), ninf, device=DEV); vv[:, :Fm] = v
            vv = vv.masked_fill(~okf | taken, ninf)
            sv, si = vv.flip(-1).sort(dim=-1, descending=True, stable=True)
            return Wd - 1 - si, torch.isfinite(sv)
        taken = torch.zeros(Q, Wd, dtype=torch.bool, device=DEV)
        s = sel(f, belief).float()
        ti, to = ranked(s, taken)
        T4, T4ok = ti[:, :4], to[:, :4]
        taken.scatter_(1, T4, T4ok)
        alts, aoks = [], []
        idx = torch.arange(Fm, device=DEV, dtype=torch.float)[None].expand(Q, -1)
        for v in (f[..., 0].float(), idx, f[..., 1].float(), None):
            vv = torch.rand(Q, Fm, device=DEV, generator=gen) if v is None else v
            ai, ao = ranked(vv, taken)
            alts.append(ai[:, :1]); aoks.append(ao[:, :1])
            taken.scatter_(1, ai[:, :1], ao[:, :1] | taken.gather(1, ai[:, :1]))
        ei, eo = ranked(f[..., 0].float(), torch.zeros_like(taken))     # the starting rule's own top 4 (reference)
        frames = torch.cat([T4] + alts + [ei[:, :4]], 1); fok = torch.cat([T4ok] + aoks + [eo[:, :4]], 1)
        frames = torch.where(fok, frames, torch.zeros_like(frames)).clamp(max=Fm - 1)
        # the composition and coverage of the selector's own top 4 (score_diag's cover: drawn cells each frame shows)
        cov, okc = SD.cover_of(mem, b, t, xq, Fm)
        top = T4.clamp(max=Fm - 1)
        shown = torch.gather(cov, 1, top[..., None].expand(-1, -1, cov.shape[-1])).any(1) & mc
        stats["mem_cells"] += int(mc.sum()); stats["mem_shown"] += int(shown.sum())
        age = (t[:, None] - top).float()
        stats["top4_age_le8"] += float((age <= 8).float().sum()); stats["top4_n"] += int(top.numel())
        stats["top4_entering"] += float(torch.gather(f[..., 0], 1, top).sum())
        facts = torch.gather(f, 1, frames[..., None].expand(-1, -1, FR.NF)) * fok[..., None]
        c, fth, kok = mem.content(b, frames, fok)
        return {"content": c.half(), "fth": fth.float(), "facts": facts.float(), "kok": kok, "xq": xq.float(),
                "belief": belief.half(), "frames": frames, "fok": fok, "memcell": mc}
    return fetch


def main():
    assert os.environ.get("MAMBA_DETERMINISTIC") == "1"
    W.RUN = CA.SPLIT
    model, cfg, parts = W.load_world(2000)
    ck = torch.load(S2.P15, map_location=DEV, weights_only=False)
    d, P = cfg["data"], cfg["data"]["context_prefix"]
    den = model.denoiser
    den.fetch_mask = lambda pin: pin["logm"]
    Bd = W.belief_dim(cfg)
    model.gaze_forecast = None
    model.eval()
    rel = FR.relations(parts)
    cells = rel["cells"]
    sc = cfg["edm"]["shortcut"]
    k = sc["k_max"]; step = k.bit_length() - 1
    selector = FR.FrameScore(Bd).to(DEV)
    opt = torch.optim.AdamW(selector.parameters(), lr=LR)
    split = D.load_split(cfg)
    streams = PR.PosStreams(split["train"], d["streams"], P, seed=ck["world_seed"], targets_offsets=D.frame_offsets(split["train"]))
    streams.load_state(ck["streams"])
    spos, start = PR.label_positions(split["train"])
    carry, cache, record = ck["carry"], ck["cache"].to(DEV), ck["record"].to(DEV)
    sb = FR.ChunkMemory(parts, d["streams"], split["train"], spos, start, Bd)
    sb.K = 12
    sb.cache = FR.empty_pin((d["streams"], 16), 12, rel["nW"], Bd)
    stats = {}
    sb.mem.fetch = onpolicy_fetch(sb.mem, lambda f, b: selector(f, b), torch.Generator(device=DEV).manual_seed(20261127), stats)
    ramp = {s: sc["ramp"][0] * s / k + sc["ramp"][1] for s in LEVELS}
    noise_gen = torch.Generator(device=DEV)
    AUD, bank, log = {}, [], []
    t0 = time.time()

    def forward(xw, noise, s, pin, reps, aux):
        pa, mem_, fx, ep, va, mot = aux
        n = xw[0].shape[0]
        rep = lambda z: z.repeat((reps,) + (1,) * (z.ndim - 1))
        sig = torch.full((n, P + 1), sc["context_signal"], device=DEV, dtype=torch.long); sig[:, -1] = s
        frac = sig.float() / k
        bc = lambda z, y: z.reshape(*z.shape, *[1] * (y.ndim - 2))
        zn = tuple((1 - bc(frac, a)) * v + bc(frac, a) * a for a, v in zip(xw, noise))
        code = M.shortcut_code(sig, torch.full_like(sig, step), k)
        den.place_input = pin
        den.motion_input = rep(mot)
        with TR.autocast(DEV, cfg):
            out = den(tuple(rep(z) for z in zn), (rep(code), rep(code)), rep(pa), tuple(rep(z) for z in mem_) if isinstance(mem_, tuple) else rep(mem_),
                      rep(fx), rep(ep), rep(va))
        return ((out[0][:, -1].float() - rep(xw[0][:, -1].float())) ** 2).sum(-1)

    def stack_pins(pins):
        return {key: torch.cat([p[key] for p in pins]) for key in pins[0]}
    VARS = [("own", [0, 1, 2, 3])] + [(f"alt{i}", [0, 1, 2, 4 + i]) for i in range(4)] + [("E4", [8, 9, 10, 11])]

    def credit_subset(choices, pin, mot_all, x0, prev_action, memory, fix, episode, valid):
        b_, t_ = (torch.tensor(z, device=DEV) for z in zip(*choices))
        win = t_[:, None] + torch.arange(-P, 1, device=DEV)
        get = lambda a: a[b_[:, None], win]
        xw = [get(z) for z in x0]
        mem_ = tuple(get(z) for z in memory) if isinstance(memory, tuple) else get(memory)
        aux = (get(prev_action), mem_, get(fix), get(episode), get(valid), get(mot_all))
        q = {key: get(v) for key, v in pin.items()}
        q["content"] = q["content"].float()
        mc = q["memcell"][:, -1]
        n = len(b_)
        y = torch.zeros(n, len(VARS), 2)
        for s in LEVELS:
            noise_gen.manual_seed(int(1_000_003 * AUD["u"] + 1009 * AUD["mi"] + s))
            noise = [torch.randn(z.shape, device=DEV, generator=noise_gen) for z in xw]
            with torch.no_grad():
                vs = [(nm, CA.window_pin(q, sl, 4)) for nm, sl in VARS]
                per = max(1, GROUP // max(n, 1))
                for a in range(0, len(vs), per):
                    grp = vs[a:a + per]
                    e = forward(xw, noise, s, stack_pins([p for _, p in grp]), len(grp), aux)
                    for j, (nm, _) in enumerate(grp):
                        ej = e[j * n:(j + 1) * n]
                        y[:, a + j] += ramp[s] * torch.stack([ej.sum(-1), (ej[:, cells] * mc).sum(-1)], -1).cpu()
        bank.append({"facts": q["facts"][:, -1, :8].cpu(), "belief": q["belief"][:, -1].float().cpu(), "y": y, "mcount": mc.sum(-1).cpu()})

    def credit(dd, x0, prev_action, memory, fix, episode, valid, sc_, bootstrap, start_, levels=None, noise=None):
        pin, mot_all = den.place_input, den.motion_input
        n_, L = pin["fok"].shape[:2]
        good = pin["fok"].all(-1) & valid
        epids = AUD["epids"]
        choices = [(b, t) for b in range(n_) for t in range(P + 2, L, 5) if bool(good[b, t]) and epids[b, t] >= 0]
        for a in range(0, len(choices), SUBSET):
            credit_subset(choices[a:a + SUBSET], pin, mot_all, x0, prev_action, memory, fix, episode, valid)
        den.place_input, den.motion_input = pin, mot_all
        return torch.zeros_like(valid, dtype=torch.float32)

    old_loss = M.shortcut_loss
    base_u, micro = ck["state"]["update"], SB["micro_batches_at_64"]
    gen = torch.Generator(device=DEV)
    for u in range(1, CHUNKS + 1):
        for key in ("mem_cells", "mem_shown", "top4_age_le8", "top4_n", "top4_entering"):
            stats[key] = 0
        bank.clear()
        chunk = streams.next(64)
        with torch.no_grad():
            with TR.autocast(DEV, cfg):
                Pc = model.perception(torch.as_tensor(chunk["frames"], device=DEV), torch.as_tensor(chunk["fixation"], device=DEV))
            bel = W.beliefs(model, chunk, carry, cache, record, cfg, np.array_split(np.arange(d["streams"]), W.BELIEF_GROUPS), Pc)
            gen.manual_seed(SB["explore_seed"] + base_u + u)
            pin, motion = sb.feats(chunk, Pc, bel, den.mem_score, gen, k=12, explore=0)
        del Pc, bel
        boot = TR.bootstrap_rows(cfg, ck["world_seed"], base_u + u)
        for mi, rows in enumerate(np.array_split(np.arange(d["streams"]), micro)):
            AUD.update(u=u, mi=mi, epids=chunk["ep_index"][rows])
            M.shortcut_loss = credit
            den.place_input = W.select(pin, torch.as_tensor(rows, device=DEV))
            den.motion_input = motion[rows]
            try:
                with torch.no_grad():
                    _, c_new, cache_new, rec_new = TR.p1_losses(model, D.select(chunk, rows), M.carry_rows(carry, rows), cache[rows],
                                                                None, cfg, boot[rows], base_u + u, None, record[rows], None)
            finally:
                M.shortcut_loss = old_loss
            M.carry_put(carry, rows, c_new)
            cache[rows], record[rows] = cache_new, rec_new
            den.place_input = den.place_sub = None
        # the update: PDist over the five fourth-slot options (own fourth + four alternatives)
        X = torch.cat([r["facts"] for r in bank]).to(DEV)                # [N, 8, NF] slots 0-3 own top 4, 4-7 alternatives
        B = torch.cat([r["belief"] for r in bank]).to(DEV)
        Y = torch.cat([r["y"] for r in bank])                            # [N, 6, 2] own, alt0..3, E4
        mcount = torch.cat([r["mcount"] for r in bank])
        yo = Y[:, :5, 0 if TARGET == "all" else 1].to(DEV)               # the credit's cells
        opts = torch.cat([X[:, 3:4], X[:, 4:8]], 1)                      # [N, 5, NF] the fourth-slot options
        spread = (yo - yo[:, :1]).abs()
        scale = float(spread[:, 1:].quantile(0.7).clamp_min(1e-6))
        wts = ((yo.max(1).values - yo.min(1).values) / scale).clamp(max=8)
        target = (-(yo - yo[:, :1]) / scale).clamp(-12, 12).softmax(-1)
        for _ in range(STEPS):
            logits = selector(opts, B)
            loss = ((-(target * logits.log_softmax(-1)).sum(-1)) * wts).sum() / wts.sum().clamp_min(1e-6)
            opt.zero_grad(); loss.backward(); opt.step()
        rec = {"chunk": u, "requests": int(len(Y)), "pdist_loss": float(loss.detach()),
               "own_vs_E4_all": float((Y[:, 0, 0] - Y[:, 5, 0]).sum() / Y[:, 5, 0].sum()),
               "own_vs_E4_memory": float((Y[:, 0, 1] - Y[:, 5, 1]).sum() / Y[:, 5, 1].sum().clamp_min(1e-9)),
               "best_alt_vs_own_all": float((Y[:, :5, 0].min(1).values - Y[:, 0, 0]).sum() / Y[:, 0, 0].sum()),
               "alt_mean_vs_own_all": {nm: float((Y[:, 1 + i, 0] - Y[:, 0, 0]).sum() / Y[:, 0, 0].sum()) for i, nm in enumerate(("entering", "newest", "view", "random"))},
               "memory_cells_shown_by_top4": stats["mem_shown"] / max(stats["mem_cells"], 1),
               "top4_share_in_last_8": stats["top4_age_le8"] / max(stats["top4_n"], 1),
               "top4_mean_entering": stats["top4_entering"] / max(stats["top4_n"], 1),
               "prior_weight": float(selector.prior), "out_norm": float(selector.out.weight.norm()), "sec": time.time() - t0}
        log.append(rec)
        print(json.dumps(rec), flush=True)
        (RUN / f"exact_onpolicy{TAG}_log.json").write_text(json.dumps(log, indent=1) + "\n")
        if u in SAVES:
            torch.save({"selector": selector.state_dict(), "belief_dim": Bd, "update": u}, RUN / f"exact{TAG}_selector_{u}.pt")


if __name__ == "__main__":
    main()
