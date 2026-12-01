"""Which way does Gumbel Reranking's selection gradient push, at the starting rule, by the scale of the score against the
Gumbel noise? (11-27, after level_split.py: the world's own G1 prefers the entering-share fetch by 1.5%, yet training
moved the fetch score toward view share and recency.)

**The claim.** I translated the paper's kappa = 1, which scales a reranker's logits (spreads of 1 or more), onto a
score that starts as a share with a spread of about 0.04 against Gumbel noise of standard deviation 1.28. So selection
starts nearly random. A frame's credit is then its average use in random subsets, which favours frames showing the
current view.
- **Competing explanation:** the first-order credit of the relaxed mask points toward view share whatever the scale.
- **Separating control:** the same streams and noise, kappa = 1 against kappa = 40 (the starting rule's spread then
  about 1.5, the paper's regime).

The script measures, without training, the gradient of G1 with respect to each pool frame's score:
`pin["delta"]`, a zero offset added to the fetch score.
- **The pool:** the starting rule's top 8 plus 8 sampled, as in training.
- **The world:** the score split's at update 2000, frozen.
- **The readout:** the within-pool correlation of the push (minus the gradient) with the entering share, the view
  share and the log age, pooled over drawn frames.

Output run/grad_direction.json.

    MAMBA_DETERMINISTIC=1 LOC_DEVICE=cuda JAX_PLATFORMS=cpu PYTHONPATH=$PWD .venv/bin/python -m \
        artifacts.experiments.20261127_gumbel_fetch.grad_direction
"""
import importlib, json, os
from pathlib import Path

import numpy as np
import torch

T = importlib.import_module("artifacts.experiments.20261127_gumbel_fetch.train")
W, FR, PR, S2, D, M, TR = T.W, T.FR, T.PR, T.S2, T.D, T.M, T.TR
DEV, SB = T.DEV, T.SB
RUN = T.RUN
CHUNKS, WARM = int(os.environ.get("GD_CHUNKS", 16)), int(os.environ.get("GD_WARM", 4))
KAPPAS = (1.0, 40.0)


def measure(kappa):
    W.RUN = T.SPLIT
    model, cfg, parts = W.load_world(2000)
    ck = torch.load(S2.P15, map_location=DEV, weights_only=False)
    d, P = cfg["data"], cfg["data"]["context_prefix"]
    den = model.denoiser
    Bd = W.belief_dim(cfg)
    selector = FR.FrameScore(Bd).to(DEV).requires_grad_(False)         # the starting rule: entering share at weight 1
    parts["selector"] = selector

    def fetch_mask(pin):
        w = selector(pin["facts"], pin["belief"]) + pin["delta"]
        ok = pin["fok"][..., None, :]
        z = ((pin["gumbel"].float() + kappa * w[..., None, :]) / T.TAU).masked_fill(~ok, -1e4)
        return torch.log(z.softmax(-1).amax(-2) + 1e-6)
    den.fetch_mask = fetch_mask
    model.gaze_forecast = None
    model.train()
    den.checkpoint = cfg["p1"]["activation_checkpointing"]
    split = D.load_split(cfg)
    streams = PR.PosStreams(split["train"], d["streams"], P, seed=ck["world_seed"], targets_offsets=D.frame_offsets(split["train"]))
    streams.load_state(ck["streams"])
    spos, start = PR.label_positions(split["train"])
    carry, cache, record = ck["carry"], ck["cache"].to(DEV), ck["record"].to(DEV)
    sb = FR.ChunkMemory(parts, d["streams"], split["train"], spos, start, Bd)
    sb.K = T.TOP + T.EXPLORE
    sb.cache = FR.empty_pin((d["streams"], 16), sb.K, FR.relations(parts)["nW"], Bd)
    base, micro = ck["state"]["update"], SB["micro_batches_at_64"]
    gen = torch.Generator(device=DEV)
    pushes, facts_ = [], []
    for u in range(1, CHUNKS + 1):
        chunk = streams.next(64)
        with torch.no_grad():
            with TR.autocast(DEV, cfg):
                Pc = model.perception(torch.as_tensor(chunk["frames"], device=DEV), torch.as_tensor(chunk["fixation"], device=DEV))
            bel = W.beliefs(model, chunk, carry, cache, record, cfg, np.array_split(np.arange(d["streams"]), W.BELIEF_GROUPS), Pc)
            gen.manual_seed(SB["explore_seed"] + 7 + base + u)            # train.py's draws
            pin, motion = sb.feats(chunk, Pc, bel, den.mem_score, gen, k=T.TOP, explore=T.EXPLORE)
            n, L = pin["fok"].shape[:2]
            uu = torch.rand((n, L, T.DRAWS, T.TOP + T.EXPLORE), device=DEV, generator=gen).clamp(1e-12, 1 - 1e-12)
            pin["gumbel"] = (-torch.log(-torch.log(uu))).half()
        del Pc, bel
        delta = torch.zeros(n, L, T.TOP + T.EXPLORE, device=DEV, requires_grad=True)
        pin["delta"] = delta
        boot = TR.bootstrap_rows(cfg, ck["world_seed"], base + u)
        for mi, rows in enumerate(np.array_split(np.arange(d["streams"]), micro)):
            den.place_input = W.select(pin, torch.as_tensor(rows, device=DEV))
            den.motion_input = motion[rows]
            torch.manual_seed(7_000_003 * u + mi)                        # the same noise for both kappas
            terms, c_new, cache_new, rec_new = TR.p1_losses(model, D.select(chunk, rows), M.carry_rows(carry, rows), cache[rows],
                                                            None, cfg, boot[rows], base + u, None, record[rows], None)
            (terms["g1"] / micro).backward()
            M.carry_put(carry, rows, c_new)
            cache[rows], record[rows] = cache_new, rec_new
        den.place_input = den.place_sub = None
        if u <= WARM:
            continue
        g = -delta.grad.detach()                                         # the push on each pool frame's score
        pushes.append(g[pin["fok"].any(-1)].cpu()); facts_.append(pin["facts"][pin["fok"].any(-1)].cpu())
        okk = pin["fok"][pin["fok"].any(-1)].cpu()
        facts_[-1] = (facts_[-1], okk)
        print(kappa, u, flush=True)
    G = torch.cat(pushes); F_ = torch.cat([f for f, _ in facts_]); OK = torch.cat([o for _, o in facts_])
    out = {}
    for name, x in (("entering", F_[..., 0]), ("view", F_[..., 1]), ("beyond_window", F_[..., 2]), ("age1_older_is_higher", F_[..., 7])):
        gm = torch.where(OK, G, torch.zeros_like(G)); xm = torch.where(OK, x, torch.zeros_like(x))
        cnt = OK.sum(-1, keepdim=True).clamp(min=1)
        gc = torch.where(OK, G - gm.sum(-1, keepdim=True) / cnt, torch.zeros_like(G))
        xc = torch.where(OK, x - xm.sum(-1, keepdim=True) / cnt, torch.zeros_like(x))
        out[f"push_corr_{name}"] = float((gc * xc).sum() / (gc.pow(2).sum().sqrt() * xc.pow(2).sum().sqrt() + 1e-12))
    # the push on the starting rule's own top 4 against the rest of the pool
    s = F_[..., 0].masked_fill(~OK, -1)
    top = torch.zeros_like(OK); top.scatter_(1, s.topk(4, -1).indices, True); top &= OK
    out["mean_push_top4"] = float(G[top].mean()); out["mean_push_rest"] = float(G[OK & ~top].mean())
    out["drawn_frames"] = int(len(G))
    return out


def main():
    res = {"world": "score split, update 2000", "chunks": CHUNKS, "warm": WARM, "tau": T.TAU}
    for k in KAPPAS:
        res[f"kappa_{k:g}"] = measure(k)
        torch.cuda.empty_cache()
        print(k, res[f"kappa_{k:g}"], flush=True)
    (RUN / "grad_direction.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
