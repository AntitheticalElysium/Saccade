"""The premise test's training (PLAN.md step 2): P1.5 checkpoint 10 frozen, the plastic layer (plastic.py) learned on
natural streams with its writes running inside the world's G1 loss. That is the outer loop through the inner one.

- The streams, seeds and carried states are stage B's (P1.5's own training streams from its checkpoint), 2,000 updates
  of 4 micro-batches of 4 streams. G1 is the full shortcut-forcing loss: flow rows and bootstrap rows.
- The write's error on every row is the flow error against the observed frame (the observed frame is the only target
  life gives).
- Only the layer and its gates learn, with stage B's treatment of new weights: AdamW at 1e-4, warmed over 100 updates,
  decay 0.01, clip 1.0.
- The fast state is carried across chunks per stream and reset at each episode's start. Gradients flow through the
  writes within a chunk (truncated at chunk starts, as the world's own carried states are).

Saves run/plastic_{1000,2000}.pt and run/train_log.json.

    MAMBA_DETERMINISTIC=1 LOC_DEVICE=cuda JAX_PLATFORMS=cpu PYTHONPATH=$PWD .venv/bin/python \
        -m artifacts.experiments.20261126_plastic_layer.train [updates]
"""
import importlib, json, os, sys, time
from pathlib import Path

import numpy as np
import torch

W = importlib.import_module("artifacts.experiments.20261126_frame_read.world")
PLS = importlib.import_module("artifacts.experiments.20261126_plastic_layer.plastic")
PR, S2, D, M, TR = W.PR, W.S2, W.D, W.M, W.TR
DEV, SB = W.DEV, W.SB
HERE = Path(__file__).resolve().parent
RUN = HERE / os.environ.get("PL_RUN", "run")
LAYER = {"heads": 4, "dk": 32, "dv": 32}


def build():
    model, cfg = S2.AI.load(S2.P15)
    model.requires_grad_(False)
    den = model.denoiser
    pl = PLS.Plastic(den.W, LAYER["heads"], LAYER["dk"], LAYER["dv"]).to(DEV)
    PLS.install(den, pl)
    return model, cfg, den, pl


def main(updates=None, saves=(1000, 2000)):
    assert os.environ.get("MAMBA_DETERMINISTIC") == "1"
    updates = updates or SB["updates"]
    RUN.mkdir(parents=True, exist_ok=True)
    ck = torch.load(S2.P15, map_location=DEV, weights_only=False)
    model, cfg, den, pl = build()
    d, P = cfg["data"], cfg["data"]["context_prefix"]
    model.gaze_forecast = None
    model.train()
    den.checkpoint = False                                               # the base is frozen: nothing to recompute
    params = list(pl.parameters())
    opt = torch.optim.AdamW(params, lr=SB["lr"], betas=tuple(cfg["optimizer"]["betas"]), eps=cfg["optimizer"]["eps"], weight_decay=0.01)
    n = d["streams"]
    state = {"S": pl.S0.detach()[None].repeat(n, 1, 1, 1).clone(), "ep": torch.full((n,), -2, dtype=torch.long, device=DEV)}
    cur = {}
    shortcut = M.shortcut_loss

    def plastic_loss(dd, x0, prev_action, memory, fix, episode, valid, sc, bootstrap, start, levels=None, noise=None):
        k = sc["k_max"]
        B, T = x0[0].shape[:2]
        levels = levels or [M.shortcut_levels((B, T), k, bootstrap, x0[0].device) for _ in range(2)]
        wp = sc["ramp"][0] * levels[0][0].float() / k + sc["ramp"][1]   # the periphery's ramp weight per frame
        on = valid.float().clone(); on[:, :P] = 0                        # the trained frames
        rows = cur["rows"]
        den._pl.update(mode="train", P=P, x0p=x0[0], wp=wp, on=on, S=state["S"][rows], ep=state["ep"][rows],
                       episode=episode.long(), create_graph=True, update_rms=True, rows=bootstrap.nonzero()[:, 0])
        loss = shortcut(dd, x0, prev_action, memory, fix, episode, valid, sc, bootstrap, start, levels, noise)
        state["S"][rows] = den._pl["S_end"]; state["ep"][rows] = den._pl["ep_end"]
        cur["stats"] = den._pl["stats"]
        den._pl["mode"] = "off"
        return loss
    M.shortcut_loss = plastic_loss
    split = D.load_split(cfg)
    streams = PR.PosStreams(split["train"], n, P, seed=ck["world_seed"], targets_offsets=D.frame_offsets(split["train"]))
    streams.load_state(ck["streams"])
    carry, cache, record = ck["carry"], ck["cache"].to(DEV), ck["record"].to(DEV)
    base, micro = ck["state"]["update"], SB["micro_batches_at_64"]
    log, t0, losses, st_ = [], time.time(), [], {"eta": [], "alpha": [], "err": []}
    for u in range(1, updates + 1):
        chunk = streams.next(64)
        boot = TR.bootstrap_rows(cfg, ck["world_seed"], base + u)
        for grp in opt.param_groups:
            grp["lr"] = SB["lr"] * min(1.0, u / SB["warmup"])
        opt.zero_grad(set_to_none=True)
        for rows in np.array_split(np.arange(n), micro):
            cur["rows"] = torch.as_tensor(rows, device=DEV)
            terms, c_new, cache_new, rec_new = TR.p1_losses(model, D.select(chunk, rows), M.carry_rows(carry, rows), cache[rows],
                                                            None, cfg, boot[rows], base + u, None, record[rows], None)
            (terms["g1"] / micro).backward()
            M.carry_put(carry, rows, c_new)
            cache[rows], record[rows] = cache_new, rec_new
            losses.append(float(terms["g1"].detach()))
            for key in st_:
                st_[key] += cur["stats"][key]
        gn = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
        opt.step()
        if u == 1:
            print("peak GiB", torch.cuda.max_memory_allocated() / 2 ** 30, flush=True)
        if u % 100 == 0 or u == updates:
            log.append({"update": u, "g1": float(np.mean(losses[-100 * micro:])), "grad_norm": gn,
                        "out_norm": float(pl.out.weight.norm()), "q_norm": float(pl.q.weight.norm()), "S0_norm": float(pl.S0.norm()),
                        "S_norm_mean": float(state["S"].flatten(1).norm(dim=1).mean()), "err_rms": float(pl.err_rms),
                        "eta_mean": float(np.mean(st_["eta"])), "alpha_mean": float(np.mean(st_["alpha"])),
                        "sec_per_update": (time.time() - t0) / u})
            st_ = {"eta": [], "alpha": [], "err": []}
            print(json.dumps(log[-1]), flush=True)
            (RUN / "train_log.json").write_text(json.dumps(log, indent=1) + "\n")
        if u in saves or (updates < saves[0] and u == updates):         # a short (smoke) run saves its last update
            torch.save({"plastic": pl.state_dict(), "layer": LAYER, "update": u}, RUN / f"plastic_{u}.pt")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else None)
