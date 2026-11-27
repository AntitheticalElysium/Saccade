"""CovRAG's coverage-maximizing retrieval (Joo et al. 2026, arXiv 2606.02479, section 4.2 and Algorithm 1) as the place
memory's fetch: a rapid test, no training (the user, 11-27: "read the most recent SOTA paper with a similar
application to us and adapt it - and test it rapidly").

**CovRAG, as written:**
- m_ctx is the OR of the temporal context frames' target-view coverage maps.
- Greedily, n times, pick the frame with the largest residual coverage gain g_j = sum_v (1 - m_ctx(v)) m_{j->t}(v),
  then m_ctx <- m_ctx OR m_{j*->t}.
- "A simple strategy is to score each candidate frame independently ... and retrieve the top-n frames. However, this
  can select redundant frames that cover the same target-view regions."

**Here,** m_{j->t} is score_diag's cover: the drawn view's world cells that stored frame j shows, from the learned
location code. CovRAG uses depth warping instead. Ties go to the newest frame, as the read's own fetch breaks them.
The context, the only open choice:
- "window": the 8 frames before the drawn one. This is CovRAG's temporal context, as written.
- "previous": the previous frame only. Our memory cells are defined against it.
- "none": nothing is covered at the start. Our window attends by screen position and time, not place; the read is the
  only place-aligned route (`20261126_frame_read`, diagnosis 4).

**Readings,** in the score split's world at update 2000 (frozen), with the read and its own score unchanged:
1. Codex's panel (16 DEV episodes, 12 starts): reading 1 and the first-sighting guard;
2. on stage B's training streams, the same streams, noise and levels as level_split.py: the unweighted and G1-weighted
   flow error per level, all world cells and memory cells, against the entering-share fetch (E4) and the read's own
   score's fetch.

    MAMBA_DETERMINISTIC=1 LOC_DEVICE=cuda JAX_PLATFORMS=cpu PYTHONPATH=$PWD .venv/bin/python -m \
        artifacts.experiments.20261127_gumbel_fetch.covrag panel none,previous,window | loss none,previous,window
"""
import importlib, inspect, json, os, sys, time
from pathlib import Path

import numpy as np
import torch

LS = importlib.import_module("artifacts.experiments.20261127_gumbel_fetch.level_split")
SD = importlib.import_module("artifacts.experiments.20261126_frame_read.score_diag")
W, FR, PL, PR, S2, D, M, TR = LS.W, LS.FR, LS.PL, LS.PR, LS.S2, LS.D, LS.M, LS.TR
DEV, SB = LS.DEV, LS.SB
HERE = LS.HERE
RUN = LS.RUN
SPLIT = LS.SPLIT
WINDOW = FR.WINDOW
ORIG_FETCH = FR.FrameMemory.fetch


def greedy_fetch(mode):
    @torch.no_grad()
    def fetch(self, score, b, t, xq, belief, k, explore=0, gen=None, unc_now=None):
        Fm = max(int(t.max()), 1)
        f_, ok, mc = self.facts(b, t, xq, Fm, unc_now, memcell=True)
        cov, _ = SD.cover_of(self, b, t, xq, Fm)                         # [Q, Fm, nW] drawn cells each stored frame shows
        cov = cov & ok[..., None]
        Q = len(b)
        fr = torch.arange(Fm, device=DEV)
        if mode == "window":
            ctxf = (fr[None] >= (t - WINDOW).clamp(min=0)[:, None]) & (fr[None] < t[:, None])
        elif mode == "previous":
            ctxf = fr[None] == (t - 1)[:, None]
        else:
            ctxf = torch.zeros(Q, Fm, dtype=torch.bool, device=DEV)
        covered = (cov & ctxf[..., None]).any(1)                         # [Q, nW]
        avail = ok.clone()
        frames, fok = [], []
        for _ in range(k):
            gain = (cov & ~covered[:, None]).sum(-1).float()             # [Q, Fm]
            gain = gain + fr[None].float() * 1e-4                        # ties: the newest (gains are integers)
            gain = gain.masked_fill(~avail, -float("inf"))
            j = gain.argmax(1)
            o = torch.isfinite(gain.max(1).values)
            frames.append(j); fok.append(o)
            covered |= cov[torch.arange(Q, device=DEV), j] & o[:, None]
            avail[torch.arange(Q, device=DEV), j] = False
        frames = torch.stack(frames, 1); fok = torch.stack(fok, 1)
        frames = torch.where(fok, frames, torch.zeros_like(frames))
        facts = torch.gather(f_, 1, frames[..., None].expand(-1, -1, FR.NF)) * fok[..., None]
        c, fth, kok = self.content(b, frames, fok)
        return {"content": c.half(), "fth": fth.float(), "facts": facts.float(), "kok": kok, "xq": xq.float(),
                "belief": belief.half(), "frames": frames, "fok": fok, "memcell": mc}
    return fetch


def panel(modes):
    world_load = W.load_world
    source = inspect.getsource(W.LM.panel)                               # probe.reading's patch, as Codex ran it
    scope = vars(W.LM).copy()
    scope.update(AUDIT_EPISODES=16, AUDIT_STARTS=12)
    exec(source.replace("[:8 if smoke else 120]", "[:AUDIT_EPISODES]").replace("6 if smoke else 40", "AUDIT_STARTS"), scope)
    W.LM.panel = scope["panel"]
    for mode in modes:
        FR.FrameMemory.fetch = greedy_fetch(mode)
        W.RUN = SPLIT
        W.load_world = world_load

        def load(update, mode=mode):
            model, cfg, parts = world_load(update)
            W.RUN = RUN / f"covrag_{mode}"
            W.RUN.mkdir(parents=True, exist_ok=True)
            return model, cfg, parts
        W.load_world = load
        W.reading1(2000)
        FR.FrameMemory.fetch = ORIG_FETCH
        print("done", mode, flush=True)


def loss(modes):
    raw = {}
    for rule in ["shared", "entering"] + [f"covrag_{m}" for m in modes]:
        if rule.startswith("covrag"):
            FR.FrameMemory.fetch = greedy_fetch(rule.split("_", 1)[1])
            raw[rule] = LS.run("shared", 0)                              # the read's own score is passed but unused
            FR.FrameMemory.fetch = ORIG_FETCH
        else:
            raw[rule] = LS.run(rule, 0)
        torch.cuda.empty_cache()
    ramp = 0.9 * np.arange(8) / 8 + 0.1
    rng = np.random.default_rng(0)
    out = {"world": "score split, update 2000", "chunks": LS.CHUNKS, "warm": LS.WARM}
    for ref in ("entering", "shared"):
        for r in raw:
            if r == ref:
                continue
            o = {}
            for col, name in ((0, "all"), (2, "memory")):
                x, y = raw[r][:, :, col], raw[ref][:, :, col]
                wx, wy = (x * ramp).sum(1), (y * ramp).sum(1)
                dd = wx - wy
                bs = [dd[rng.integers(0, len(dd), len(dd))].sum() / wy.sum() for _ in range(2000)]
                o[f"{name}_ramp_weighted"] = [float(dd.sum() / wy.sum()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
                n = raw[ref][:, :, col + 1]
                o[f"{name}_by_level"] = [float((x[:, s] - y[:, s]).sum() / max(y[:, s].sum(), 1e-9)) for s in range(8)]
            out[f"{r}_vs_{ref}"] = o
    (RUN / "covrag_loss.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    modes = sys.argv[2].split(",")
    {"panel": panel, "loss": loss}[sys.argv[1]](modes)
