"""The fetch trained by Gumbel Reranking (Huang et al., ACL 2025, arXiv 2502.11116), in the score split's world at update
2000 with everything frozen except a separate fetch score (the user, 11-27: "if you think they're promising enough, feel
free to run a test immediately").

The question: does the world's own loss, given a selection gradient, train the fetch toward the frames that serve memory
cells (Codex's counterfactual selector and the starting rule) or toward recent frames (what the read's gradient did)?

**The method, as the paper states it:**
- Reranking is a document-wise top-k attention mask: a frame left out gets zero attention (eq. 3-4).
- **The mask is relaxed** (Algorithm 1, eq. 5-6). Draw k times M_j = softmax((G + kappa w) / tau), with Gumbel noise G.
  The mask is their elementwise max.
- **The read uses it multiplicatively** (eq. 7), M_i exp(q k): here, log M added to the frame's score in the logits.
- tau = 0.5 and kappa = 1.0, which "provide robust and stable performance across different model architectures and
  datasets" (Limitations).
- The reader is frozen and only the reranker learns ("we fix the parameters of the LLM in our experimental setup").
- The paper found the Gumbel noise necessary: without it NQ EM fell from 46.2 to 12.7.

**Here:**
- The candidate pool for each drawn frame is the fetch score's top 8 plus 8 frames sampled from the rest by score
  (Gumbel top-k, as the fetch already explores): 16 frames, k = 4. The paper's pool is a retriever's top 20.
- The fetch score is a fresh FrameScore. It has the original's architecture, facts and start: the entering share at
  weight 1, the MLP's output zero.
- The world's own G1 loss on every cell trains it, as Gumbel Reranking uses "the overall language loss". The world,
  its read and the read's own score are frozen.
- Training is stage B's: its streams, 4 micro-batches of 4 streams, AdamW at 1e-4, warmed over 100 updates, decay
  0.01, clip 1.0. 2,000 updates.
- In readings the fetch is the hard top 4 by the fetch score (parts["selector"], frames.py), with no mask.

Saves run/selector_{1000,2000}.pt and run/train_log.json.

    MAMBA_DETERMINISTIC=1 LOC_DEVICE=cuda JAX_PLATFORMS=cpu PYTHONPATH=$PWD .venv/bin/python -m \
        artifacts.experiments.20261127_gumbel_fetch.train [updates]
"""
import importlib, json, os, sys, time
from pathlib import Path

import numpy as np
import torch

W = importlib.import_module("artifacts.experiments.20261126_frame_read.world")
FR, PL, PR, S2, D, M, TR = W.FR, W.PL, W.PR, W.S2, W.D, W.M, W.TR
DEV, SB = W.DEV, W.SB
HERE = Path(__file__).resolve().parent
RUN = HERE / os.environ.get("GF_RUN", "run")
SPLIT = HERE.parent / "20261126_score_split" / "run"
TAU, KAPPA = 0.5, 1.0                  # Gumbel Reranking's defaults (Limitations, Appendix A)
K, TOP, EXPLORE = 4, 8, 8              # k = 4 as the read fetches; a pool of 16
DRAWS = K


def install_mask(den, selector):
    """den.fetch_mask(pin) -> log M [b, t, pool]: the relaxed top-k mask of Gumbel Reranking's Algorithm 1."""
    def fetch_mask(pin):
        w = selector(pin["facts"], pin["belief"])                        # [b, t, P]
        ok = pin["fok"][..., None, :]
        z = ((pin["gumbel"].float() + KAPPA * w[..., None, :]) / TAU).masked_fill(~ok, -1e4)
        m = z.softmax(-1).amax(-2)                                       # [b, t, P]
        return torch.log(m + 1e-6)
    den.fetch_mask = fetch_mask


def coverage(pin, w):
    """Memory cells shown by the top 4 of score w within the pool, and by any pool frame."""
    kok, mc = pin["kok"], pin["memcell"]
    s = w.masked_fill(~pin["fok"], -float("inf"))
    top = s.topk(K, -1).indices                                          # [n, L, 4]
    shown = torch.gather(kok, 2, top[..., None].expand(-1, -1, -1, kok.shape[-1])).any(2) & mc
    n = mc.sum()
    return float(shown.sum() / n.clamp(min=1)), float((kok.any(2) & mc).sum() / n.clamp(min=1)), int(n)


def main(updates=None, saves=(1000, 2000)):
    assert os.environ.get("MAMBA_DETERMINISTIC") == "1"
    updates = updates or SB["updates"]
    RUN.mkdir(parents=True, exist_ok=True)
    W.RUN = SPLIT
    model, cfg, parts = W.load_world(2000)
    ck = torch.load(S2.P15, map_location=DEV, weights_only=False)
    d, P = cfg["data"], cfg["data"]["context_prefix"]
    den = model.denoiser
    Bd = W.belief_dim(cfg)
    selector = FR.FrameScore(Bd).to(DEV)
    parts["selector"] = selector                                         # frames.FrameMemory.fetch: the pool and, in readings, the top 4
    install_mask(den, selector)
    model.gaze_forecast = None
    model.train()
    den.checkpoint = cfg["p1"]["activation_checkpointing"]
    params = list(selector.parameters())
    opt = torch.optim.AdamW(params, lr=SB["lr"], betas=tuple(cfg["optimizer"]["betas"]), eps=cfg["optimizer"]["eps"], weight_decay=0.01)
    split = D.load_split(cfg)
    streams = PR.PosStreams(split["train"], d["streams"], P, seed=ck["world_seed"], targets_offsets=D.frame_offsets(split["train"]))
    streams.load_state(ck["streams"])
    spos, start = PR.label_positions(split["train"])
    carry, cache, record = ck["carry"], ck["cache"].to(DEV), ck["record"].to(DEV)
    sb = FR.ChunkMemory(parts, d["streams"], split["train"], spos, start, Bd)
    sb.K = TOP + EXPLORE
    sb.cache = FR.empty_pin((d["streams"], 16), sb.K, FR.relations(parts)["nW"], Bd)
    base, micro = ck["state"]["update"], SB["micro_batches_at_64"]
    gen = torch.Generator(device=DEV)
    log, t0, losses, stats = [], time.time(), [], []
    for u in range(1, updates + 1):
        chunk = streams.next(64)
        fr = torch.as_tensor(chunk["frames"], device=DEV)
        fx = torch.as_tensor(chunk["fixation"], device=DEV)
        with torch.no_grad(), TR.autocast(DEV, cfg):
            Pc = model.perception(fr, fx)
        bel = W.beliefs(model, chunk, carry, cache, record, cfg, np.array_split(np.arange(d["streams"]), W.BELIEF_GROUPS), Pc)
        gen.manual_seed(SB["explore_seed"] + 7 + base + u)
        with torch.no_grad():
            pin, motion = sb.feats(chunk, Pc, bel, den.mem_score, gen, k=TOP, explore=EXPLORE)
            n, L = pin["fok"].shape[:2]
            uu = torch.rand((n, L, DRAWS, TOP + EXPLORE), device=DEV, generator=gen).clamp(1e-12, 1 - 1e-12)
            pin["gumbel"] = (-torch.log(-torch.log(uu))).half()
            w = selector(pin["facts"], pin["belief"])
            cs, cp, cn = coverage(pin, w)
            cprior, _, _ = coverage(pin, pin["facts"][..., 0].float())
            ok = pin["fok"]
            spread = float(torch.stack([w[b_][ok[b_]].std() for b_ in range(n) if ok[b_].any()]).mean()) if ok.any() else 0.0
            install_mask(den, selector)
            mk = den.fetch_mask(pin).exp()
            stats.append((cs, cprior, cp, spread, float(mk[ok].max()) if ok.any() else 0.0,
                          float((mk > 0.5).float().sum(-1)[ok.any(-1)].mean()) if ok.any() else 0.0))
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
        gn = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
        opt.step()
        den.place_input = den.place_sub = None
        if u == 1:
            print("peak GiB", torch.cuda.max_memory_allocated() / 2 ** 30, "grad norm", gn, flush=True)
            assert gn > 0, "no gradient reached the fetch score"
        if u % 50 == 0 or u == updates:
            st = np.array(stats[-50:])
            log.append({"update": u, "g1": float(np.mean(losses[-50 * micro:])), "grad_norm": gn,
                        "prior_weight": float(selector.prior), "out_norm": float(selector.out.weight.norm()),
                        "memory_cells_shown_by_fetch_top4": float(st[:, 0].mean()), "by_prior_top4_in_pool": float(st[:, 1].mean()),
                        "by_any_pool_frame": float(st[:, 2].mean()), "score_spread_in_pool": float(st[:, 3].mean()),
                        "mask_max": float(st[:, 4].mean()), "mask_above_half_per_frame": float(st[:, 5].mean()),
                        "sec_per_update": (time.time() - t0) / u, "peak_allocated_GiB": torch.cuda.max_memory_allocated() / 2 ** 30})
            print(json.dumps(log[-1]), flush=True)
            (RUN / "train_log.json").write_text(json.dumps(log, indent=1) + "\n")
        if u in saves:
            torch.save({"selector": selector.state_dict(), "belief_dim": Bd, "update": u}, RUN / f"selector_{u}.pt")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else None)
