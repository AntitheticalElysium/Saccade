"""The user's split (11-27), under the training signal that drifted: 2 guaranteed newest frames plus 2 learned slots,
trained by Gumbel Reranking's relaxed mask through the world's own loss (train.py's regime).

**The claim:** the single fetch drifted to recency because one 4-frame set served two jobs (the fresh view and memory
places), measured in sections 5-7. With the newest frames guaranteed:
- a further fresh frame is worth little (same_frame.py: −0.26% with one fresh frame already present);
- an entering frame is worth much (−6.1% after three fresh frames);
- the first-order credit ranks entering frames first from a recent set (credit_audit with CA_REF=recent).

So the learned slots should move toward entering frames, not recency.
- **The competing explanation:** first-order credit drifts toward view share whatever the set (the random-subset
  regime of train.py).

**The design:**
- The world, the selector (a fresh FrameScore at its start), tau, kappa, the learning rate and the streams are
  train.py's.
- The pool for the learned slots excludes the 2 newest frames: the selector's top 8 plus 8 sampled from the rest.
- The relaxed mask draws k = 2. The 2 newest frames enter every read at mask 1.

**Log every 50 updates,** in the pool:
- the within-pool correlation of the selector's score with the entering share, the view share and age;
- for its hard top 2: the share from the last 8 frames, the mean entering share, and the coverage of memory cells by
  the 4 fetched frames (score_diag's cover).

Saves run/fixed_selector_{u}.pt.

    MAMBA_DETERMINISTIC=1 LOC_DEVICE=cuda JAX_PLATFORMS=cpu PYTHONPATH=$PWD .venv/bin/python -m \
        artifacts.experiments.20261127_gumbel_fetch.train_fixed [updates]
"""
import importlib, json, math, os, sys, time
from pathlib import Path

import numpy as np
import torch

T = importlib.import_module("artifacts.experiments.20261127_gumbel_fetch.train")
SD = importlib.import_module("artifacts.experiments.20261126_frame_read.score_diag")
W, FR, PR, S2, D, M, TR = T.W, T.FR, T.PR, T.S2, T.D, T.M, T.TR
DEV, SB = T.DEV, T.SB
RUN = T.RUN
TAU, KAPPA = T.TAU, T.KAPPA
FIXED, K, TOP, EXPLORE = 2, 2, 8, 8
SAVES = (250, 500, 1000)


def fixed_fetch(mem, selector, stats, train_mode):
    @torch.no_grad()
    def fetch(score, b, t, xq, belief, k, explore=0, gen=None, unc_now=None):
        Fm = max(int(t.max()), 1)
        f, ok, mc = mem.facts(b, t, xq, Fm, unc_now, memcell=True)
        Q = len(b)
        fr = torch.arange(Fm, device=DEV)
        newest = torch.where(ok, fr[None].expand(Q, -1), torch.full_like(fr[None].expand(Q, -1), -1))
        nv, ni = newest.topk(min(FIXED, Fm), -1)                         # the 2 newest stored frames
        if ni.shape[1] < FIXED:                                          # fewer stored frames than fixed slots
            ni = torch.cat([ni, torch.zeros(Q, FIXED - ni.shape[1], dtype=ni.dtype, device=DEV)], 1)
            nv = torch.cat([nv, torch.full((Q, FIXED - nv.shape[1]), -1, dtype=nv.dtype, device=DEV)], 1)
        nok = nv >= 0
        excl = torch.zeros(Q, Fm, dtype=torch.bool, device=DEV).scatter_(1, ni, nok)
        s = selector(f, belief).float().masked_fill(~ok | excl, -float("inf"))
        sv, si = s.flip(-1).sort(dim=-1, descending=True, stable=True)
        si = Fm - 1 - si
        P_ = TOP + EXPLORE if train_mode else K
        pad = max(0, P_ + 1 - Fm)
        if pad:
            sv = torch.cat([sv, torch.full((Q, pad), -float("inf"), device=DEV)], -1); si = torch.cat([si, torch.zeros(Q, pad, dtype=si.dtype, device=DEV)], -1)
        if train_mode:
            top, tok_ = si[:, :TOP], torch.isfinite(sv[:, :TOP])
            rs, ri = sv[:, TOP:], si[:, TOP:]
            u = torch.rand(rs.shape, device=DEV, generator=gen).clamp(1e-12, 1 - 1e-12)
            j = (rs - torch.log(-torch.log(u))).topk(EXPLORE, -1).indices
            pool = torch.cat([top, torch.gather(ri, 1, j)], 1); pok = torch.cat([tok_, torch.isfinite(torch.gather(rs, 1, j))], 1)
        else:
            pool, pok = si[:, :K], torch.isfinite(sv[:, :K])
        frames = torch.cat([ni, pool], 1); fok = torch.cat([nok, pok], 1)
        frames = torch.where(fok, frames, torch.zeros_like(frames)).clamp(max=Fm - 1)
        if train_mode and stats is not None:                              # the hard top 2 and coverage, for the log
            cov, _ = SD.cover_of(mem, b, t, xq, Fm)
            h4 = torch.cat([ni, si[:, :K]], 1).clamp(max=Fm - 1)
            shown = torch.gather(cov, 1, h4[..., None].expand(-1, -1, cov.shape[-1])).any(1) & mc
            stats["mem_cells"] += int(mc.sum()); stats["mem_shown"] += int(shown.sum())
            age2 = (t[:, None] - si[:, :K].clamp(max=Fm - 1)).float()
            stats["learned_le8"] += float((age2 <= 8).float().sum()); stats["learned_n"] += int(age2.numel())
            stats["learned_entering"] += float(torch.gather(f[..., 0], 1, si[:, :K].clamp(max=Fm - 1)).sum())
            pf = torch.gather(f, 1, pool.clamp(max=Fm - 1)[..., None].expand(-1, -1, FR.NF))   # [Q, 16, NF]
            ps = torch.gather(s, 1, pool.clamp(max=Fm - 1)).masked_fill(~pok, float("nan"))
            stats["pool"].append((ps.cpu(), pf[..., 0].cpu(), pf[..., 1].cpu(), pf[..., 7].cpu(), pok.cpu()))
        facts = torch.gather(f, 1, frames[..., None].expand(-1, -1, FR.NF)) * fok[..., None]
        c, fth, kok = mem.content(b, frames, fok)
        return {"content": c.half(), "fth": fth.float(), "facts": facts.float(), "kok": kok, "xq": xq.float(),
                "belief": belief.half(), "frames": frames, "fok": fok, "memcell": mc}
    return fetch


def panel_fetch(selector):
    """FrameMemory.fetch for readings: the 2 newest frames plus the selector's top 2 of the rest."""
    def fetch(self, score, b, t, xq, belief, k, explore=0, gen=None, unc_now=None):
        return fixed_fetch(self, selector, None, False)(score, b, t, xq, belief, k, explore, gen, unc_now)
    return fetch


def within_corr(rows):
    out = {}
    S = torch.cat([r[0] for r in rows]); ok = torch.cat([r[4] for r in rows]) & torch.isfinite(S)
    for nm, i in (("entering", 1), ("view", 2), ("age1_older_higher", 3)):
        X = torch.cat([r[i] for r in rows]).float()
        s0 = torch.where(ok, S, torch.zeros_like(S)); x0 = torch.where(ok, X, torch.zeros_like(X))
        c = ok.sum(-1, keepdim=True).clamp(min=1)
        sc = torch.where(ok, S - s0.sum(-1, keepdim=True) / c, torch.zeros_like(S))
        xc = torch.where(ok, X - x0.sum(-1, keepdim=True) / c, torch.zeros_like(X))
        out[nm] = float((sc * xc).sum() / (sc.pow(2).sum().sqrt() * xc.pow(2).sum().sqrt() + 1e-12))
    return out


def main(updates=500):
    assert os.environ.get("MAMBA_DETERMINISTIC") == "1"
    W.RUN = T.SPLIT
    model, cfg, parts = W.load_world(2000)
    ck = torch.load(S2.P15, map_location=DEV, weights_only=False)
    d, P = cfg["data"], cfg["data"]["context_prefix"]
    den = model.denoiser
    Bd = W.belief_dim(cfg)
    selector = FR.FrameScore(Bd).to(DEV)

    def fetch_mask(pin):                                                 # the 2 fixed slots at 1, the relaxed top 2 over the pool
        w = selector(pin["facts"][..., FIXED:, :], pin["belief"])
        ok = pin["fok"][..., None, FIXED:]
        z = ((pin["gumbel"].float() + KAPPA * w[..., None, :]) / TAU).masked_fill(~ok, -1e4)
        m = z.softmax(-1).amax(-2)
        return torch.cat([torch.zeros_like(m[..., :FIXED]), torch.log(m + 1e-6)], -1)
    den.fetch_mask = fetch_mask
    model.gaze_forecast = None
    model.train()
    den.checkpoint = cfg["p1"]["activation_checkpointing"]
    opt = torch.optim.AdamW(selector.parameters(), lr=SB["lr"], betas=tuple(cfg["optimizer"]["betas"]), eps=cfg["optimizer"]["eps"], weight_decay=0.01)
    split = D.load_split(cfg)
    streams = PR.PosStreams(split["train"], d["streams"], P, seed=ck["world_seed"], targets_offsets=D.frame_offsets(split["train"]))
    streams.load_state(ck["streams"])
    spos, start = PR.label_positions(split["train"])
    carry, cache, record = ck["carry"], ck["cache"].to(DEV), ck["record"].to(DEV)
    sb = FR.ChunkMemory(parts, d["streams"], split["train"], spos, start, Bd)
    KP = FIXED + TOP + EXPLORE
    sb.K = KP
    sb.cache = FR.empty_pin((d["streams"], 16), KP, FR.relations(parts)["nW"], Bd)
    stats = {}
    sb.mem.fetch = fixed_fetch(sb.mem, selector, stats, True)
    base, micro = ck["state"]["update"], SB["micro_batches_at_64"]
    gen = torch.Generator(device=DEV)
    log, t0, losses = [], time.time(), []
    for key in ("mem_cells", "mem_shown", "learned_le8", "learned_n", "learned_entering"):
        stats[key] = 0
    stats["pool"] = []
    for u in range(1, updates + 1):
        chunk = streams.next(64)
        with torch.no_grad():
            with TR.autocast(DEV, cfg):
                Pc = model.perception(torch.as_tensor(chunk["frames"], device=DEV), torch.as_tensor(chunk["fixation"], device=DEV))
            bel = W.beliefs(model, chunk, carry, cache, record, cfg, np.array_split(np.arange(d["streams"]), W.BELIEF_GROUPS), Pc)
            gen.manual_seed(SB["explore_seed"] + 7 + base + u)
            pin, motion = sb.feats(chunk, Pc, bel, den.mem_score, gen, k=KP, explore=0)
            n, L = pin["fok"].shape[:2]
            uu = torch.rand((n, L, K, TOP + EXPLORE), device=DEV, generator=gen).clamp(1e-12, 1 - 1e-12)
            pin["gumbel"] = (-torch.log(-torch.log(uu))).half()
        del Pc, bel
        boot = TR.bootstrap_rows(cfg, ck["world_seed"], base + u)
        for grp in opt.param_groups:
            grp["lr"] = SB["lr"] * min(1.0, u / SB["warmup"])
        opt.zero_grad(set_to_none=True)
        for rows in np.array_split(np.arange(d["streams"]), micro):
            den.place_input = W.select(pin, torch.as_tensor(rows, device=DEV))
            den.motion_input = motion[rows]
            terms, c_new, cache_new, rec_new = TR.p1_losses(model, D.select(chunk, rows), M.carry_rows(carry, rows), cache[rows],
                                                            None, cfg, boot[rows], base + u, None, record[rows], None)
            (terms["g1"] / micro).backward()
            M.carry_put(carry, rows, c_new)
            cache[rows], record[rows] = cache_new, rec_new
            losses.append(float(terms["g1"].detach()))
        gn = float(torch.nn.utils.clip_grad_norm_(selector.parameters(), 1.0))
        opt.step()
        den.place_input = den.place_sub = None
        if u == 1:
            assert gn > 0, "no gradient reached the fetch score"
        if u % 50 == 0 or u == updates:
            wc = within_corr(stats["pool"])
            log.append({"update": u, "g1": float(np.mean(losses[-50 * micro:])), "grad_norm": gn, "prior_weight": float(selector.prior),
                        "out_norm": float(selector.out.weight.norm()), "within_pool_corr": wc,
                        "memory_cells_shown_by_4": stats["mem_shown"] / max(stats["mem_cells"], 1),
                        "learned_share_in_last_8": stats["learned_le8"] / max(stats["learned_n"], 1),
                        "learned_mean_entering": stats["learned_entering"] / max(stats["learned_n"], 1),
                        "sec_per_update": (time.time() - t0) / u})
            print(json.dumps(log[-1]), flush=True)
            (RUN / "train_fixed_log.json").write_text(json.dumps(log, indent=1) + "\n")
            for key in ("mem_cells", "mem_shown", "learned_le8", "learned_n", "learned_entering"):
                stats[key] = 0
            stats["pool"] = []
        if u in SAVES:
            torch.save({"selector": selector.state_dict(), "belief_dim": Bd, "update": u}, RUN / f"fixed_selector_{u}.pt")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 500)
