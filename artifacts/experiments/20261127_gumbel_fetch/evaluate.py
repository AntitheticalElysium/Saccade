"""The Gumbel-trained fetch score's readings (PLAN.md), on Codex's panel and bank.

1. **Panel** (`20261127_learned_selector/probe.py`'s reading, unchanged): reading 1 in the score split's world at update
   2000, 16 DEV episodes, 12 starts. The read and its own score are unchanged; the fetch is the hard top 4 by:
   - the Gumbel-trained fetch score at an update ("gumbel_1000", "gumbel_2000");
   - the starting rule alone, entering share ("prior_rank": the fetch score's start).
   Output run/<arm>/eval_2000.json.
2. **Bank** (CPU): Codex's held-out fourth-slot counterfactuals (`predictive_bank.pt`, episode % 5 == 0: 374 requests,
   10 episodes). Each fetch score picks one of the five alternatives; its loss is compared with the original fourth.
   Output run/bank.json.

    MAMBA_DETERMINISTIC=1 LOC_DEVICE=cuda JAX_PLATFORMS=cpu PYTHONPATH=$PWD .venv/bin/python -m \
        artifacts.experiments.20261127_gumbel_fetch.evaluate panel gumbel_2000,gumbel_1000,prior_rank | bank
"""
import importlib, inspect, json, os, sys
from pathlib import Path

import numpy as np
import torch

W = importlib.import_module("artifacts.experiments.20261126_frame_read.world")
FR, DEV = W.FR, W.DEV
HERE = Path(__file__).resolve().parent
RUN = HERE / "run"
SPLIT = HERE.parent / "20261126_score_split" / "run"
LS = HERE.parent / "20261127_learned_selector" / "run"
EPISODES, STARTS = 16, 12                                                # Codex's panel (its RESULTS.md and eval files)


def load_selector(update, prefix="selector"):
    st = torch.load(RUN / f"{prefix}_{update}.pt", map_location=DEV, weights_only=False)
    s = FR.FrameScore(st["belief_dim"]).to(DEV)
    s.load_state_dict(st["selector"]); s.eval().requires_grad_(False)
    return s


def panel(arms):
    world_load = W.load_world
    source = inspect.getsource(W.LM.panel)                               # probe.reading's panel patch, as Codex ran it
    scope = vars(W.LM).copy()
    scope.update(AUDIT_EPISODES=EPISODES, AUDIT_STARTS=STARTS)
    exec(source.replace("[:8 if smoke else 120]", "[:AUDIT_EPISODES]").replace("6 if smoke else 40", "AUDIT_STARTS"), scope)
    W.LM.panel = scope["panel"]
    TF = importlib.import_module("artifacts.experiments.20261127_gumbel_fetch.train_fixed")
    orig_fetch = FR.FrameMemory.fetch
    for arm in arms:
        FR.FrameMemory.fetch = orig_fetch
        route = 0
        if arm.startswith("pool16"):                                     # pool_audit.py: the 16-frame pool, dense or routed per cell
            PA = importlib.import_module("artifacts.experiments.20261127_gumbel_fetch.pool_audit")
            FR.FrameMemory.fetch = PA.panel_fetch()
            route = int(arm.split("route")[1]) if "route" in arm else 0
            sel = None
        elif arm.startswith("fixed"):                                    # 2 newest + 2 chosen (train_fixed.py)
            fsel = (lambda f, _: f[..., 0].float()) if arm == "fixedrule" else load_selector(int(arm.split("_")[1]), "fixed_selector")
            FR.FrameMemory.fetch = TF.panel_fetch(fsel)
            sel = None
        elif arm == "prior_rank":
            sel = lambda f, _: f[..., 0].float()
        elif arm.startswith("exact"):
            tag, upd = arm.rsplit("_", 1)
            sel = load_selector(int(upd), f"{tag}_selector")
        else:
            sel = load_selector(int(arm.split("_")[1]))
        W.RUN = SPLIT
        W.load_world = world_load

        def load(update, sel=sel, arm=arm, route=route):
            model, cfg, parts = world_load(update)
            model.denoiser.route_k, model.denoiser.mem_explicit = route, bool(route)
            if sel is not None:
                parts["selector"] = sel
            W.RUN = RUN / arm
            W.RUN.mkdir(parents=True, exist_ok=True)
            return model, cfg, parts
        W.load_world = load
        W.reading1(2000)
        FR.FrameMemory.fetch = orig_fetch
        print("done", arm, flush=True)


def bank():
    data = torch.load(LS / "predictive_bank.pt", map_location="cpu", weights_only=True)
    X, B, Y, ids = (torch.stack([r[k] for r in data]).to(DEV) for k in ("facts", "belief", "loss", "frames"))
    episode = torch.tensor([r["episode"] for r in data], device=DEV)
    te = torch.where(episode % 5 == 0)[0]
    y = Y.mean(1)
    valid = ~(ids[:, :, None] == ids[:, None, :]).tril(-1).any(-1)
    st = torch.load(SPLIT / "denoiser_2000.pt", map_location=DEV, weights_only=False)
    shared = FR.FrameScore(B.shape[-1]).to(DEV)
    shared.load_state_dict({k.removeprefix("mem_score."): v for k, v in st["read"].items() if k.startswith("mem_score.")})
    sp = torch.load(LS / "utility_selector.pt", map_location=DEV, weights_only=True)
    pred = FR.FrameScore(sp["belief_dim"]).to(DEV); pred.load_state_dict(sp["weights"])
    scores = {"shared": lambda x, b: shared(x, b), "codex_counterfactual": lambda x, b: pred(x, b),
              "entering_share": lambda x, b: x[..., 0].float()}
    for u in (1000, 2000):
        if (RUN / f"selector_{u}.pt").exists():
            g = load_selector(u)
            scores[f"gumbel_{u}"] = lambda x, b, g=g: g(x, b)
    out = {"validation": int(len(te)), "episodes": int(episode[te].unique().numel())}
    with torch.no_grad():
        for name, fn in scores.items():
            s = fn(X[te], B[te]).float()
            pick = s.masked_fill(~valid[te], -torch.inf).argmax(-1)
            loss = y[te].gather(-1, pick[:, None]).squeeze(-1)
            d = (loss - y[te, 0]).cpu().numpy()
            ee = episode[te].cpu().numpy(); u_ = np.unique(ee)
            sums = np.array([d[ee == e].sum() for e in u_]); counts = np.array([(ee == e).sum() for e in u_])
            ix = np.random.default_rng(147).integers(len(u_), size=(3000, len(u_)))
            paired = sums[ix].sum(1) / counts[ix].sum(1)
            out[name] = {"loss": float(loss.mean()), "relative_to_original_fourth": float(d.mean() / y[te, 0].mean()),
                         "episode_ci95": (np.quantile(paired, [.025, .975]) / float(y[te, 0].mean())).tolist(),
                         "pick_share": np.bincount(pick.cpu().numpy(), minlength=5).tolist()}
    (RUN / "bank.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "panel":
        panel(sys.argv[2].split(","))
    else:
        bank()
