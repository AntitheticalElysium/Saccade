"""Does the record -> read hand-over need stage B's optimizer shock? (the user, 11-26: run it)

Stage B, and its no-read control, started a fresh AdamW at 1e-4. That is P1.5's peak rate and ten times its final one,
and it breaks the 11-19 rule (fine-tunes continue the checkpoint's optimizer). The control showed the read's presence
caused the hand-over under that recipe. This run asks whether it happens without the shock.

**The recipe** is world.train's (stage B), the read installed and used, with one change: the optimizer.
- **The denoiser's own weights continue P1.5 checkpoint 10's AdamW**, as in 20261119_switching/switch_ft.py: its
  groups, decay only where P1.5 applied it (linear and conv weights), the rates its schedule ended at (1e-5), and its
  moments and step counts. No re-warm.
- **The read's new weights** (the install's mem_* modules: no moments exist) get stage B's own treatment: lr 1e-4,
  warmed over 100 updates, decay 0.01. So the read learns as in stage B, and only the denoiser's treatment changes.
- Everything else is stage B's: streams, seeds, 2,000 updates, 4 micro-batches, clip 1.0, the calibration refits.

**Read with routes.py `continued:<u>`**, against P1.5, stage B and the control:
- the record's reliance (another stream's record);
- the denoiser's own route on previous cells (the read nulled);
- the read's gain on memory cells (it must still learn its job, or "no hand-over" means nothing).

Saves run_continued/denoiser_{1000,2000}.pt and train_log.json.

    MAMBA_DETERMINISTIC=1 LOC_DEVICE=cuda JAX_PLATFORMS=cpu PYTHONPATH=$PWD .venv/bin/python \
        -m artifacts.experiments.20261126_frame_read.continued_stage_b
"""
import importlib, json, os, time

import numpy as np
import torch

W = importlib.import_module("artifacts.experiments.20261126_frame_read.world")
FR, PL, PR, S2, D, M, TR = W.FR, W.PL, W.PR, W.S2, W.D, W.M, W.TR
DEV, SB, HERE = W.DEV, W.SB, W.HERE
RUN = HERE / "run_continued"


def continued_groups(model, ck):
    """P1.5's AdamW groups (rates, decay) and moments for the denoiser's own weights: switch_ft.py's construction, run
    before the read is installed, so the model's parameter order matches the checkpoint's optimizer."""
    decayed = {id(x.weight) for x in model.modules() if isinstance(x, (torch.nn.Linear, torch.nn.Conv1d, torch.nn.Conv2d))}
    order = {}
    for name, q in model.named_parameters():
        order.setdefault((name.startswith("perception."), id(q) in decayed), []).append((name, q))
    groups, moments = [], {}
    for members, g in zip(order.values(), ck["opt"]["param_groups"], strict=True):
        assert len(members) == len(g["params"])
        mine = [(q, i) for (name, q), i in zip(members, g["params"]) if name.startswith("denoiser.")]
        if mine:
            groups.append({"params": [q for q, _ in mine], "lr": g["lr"], "weight_decay": g["weight_decay"], "continued": True})
            moments.update({q: ck["opt"]["state"][i] for q, i in mine})
    return groups, moments


def main(updates=None, saves=(1000, 2000)):
    assert os.environ.get("MAMBA_DETERMINISTIC") == "1"
    updates = updates or SB["updates"]
    RUN.mkdir(parents=True, exist_ok=True)
    parts = PL.load()
    ck = torch.load(S2.P15, map_location=DEV, weights_only=False)
    model, cfg = S2.AI.load(S2.P15)
    d, P = cfg["data"], cfg["data"]["context_prefix"]
    den = model.denoiser
    groups, moments = continued_groups(model, ck)
    own = {id(q) for g in groups for q in g["params"]}
    assert own == {id(q) for q in den.parameters()} and len(moments) == len(own)
    for prm in model.parameters():
        prm.requires_grad_(False)
    Bd = W.belief_dim(cfg)
    W.install(den, parts, Bd)
    new = [q for q in den.parameters() if id(q) not in own]               # the read, the score, the motion input
    groups.append({"params": new, "lr": SB["lr"], "weight_decay": 0.01, "continued": False})
    params = list(den.parameters())
    for prm in params:
        prm.requires_grad_(True)
    model.gaze_forecast = None
    model.train()
    den.checkpoint = cfg["p1"]["activation_checkpointing"]
    opt = torch.optim.AdamW(groups, betas=tuple(cfg["optimizer"]["betas"]), eps=cfg["optimizer"]["eps"])
    for q, s_ in moments.items():
        assert s_["exp_avg"].shape == q.shape
        opt.state[q] = {"step": s_["step"].clone(), "exp_avg": s_["exp_avg"].to(DEV).clone(), "exp_avg_sq": s_["exp_avg_sq"].to(DEV).clone()}
    rates = [(g["lr"], g["weight_decay"], len(g["params"]), g["continued"]) for g in opt.param_groups]
    print("optimizer", rates, "step", float(next(iter(moments.values()))["step"]), flush=True)
    split = D.load_split(cfg)
    streams = PR.PosStreams(split["train"], d["streams"], P, seed=ck["world_seed"], targets_offsets=D.frame_offsets(split["train"]))
    streams.load_state(ck["streams"])
    spos, start = PR.label_positions(split["train"])
    carry, cache, record = ck["carry"], ck["cache"].to(DEV), ck["record"].to(DEV)
    sb = FR.ChunkMemory(parts, d["streams"], split["train"], spos, start, Bd)
    calib = parts["calib"]
    base, micro = ck["state"]["update"], SB["micro_batches_at_64"]
    gen = torch.Generator(device=DEV)
    log, t0, losses = [], time.time(), []
    for u in range(1, updates + 1):
        chunk = streams.next(64)
        fr = torch.as_tensor(chunk["frames"], device=DEV)
        fx = torch.as_tensor(chunk["fixation"], device=DEV)
        with torch.no_grad(), TR.autocast(DEV, cfg):
            Pc = model.perception(fr, fx)
        bel = W.beliefs(model, chunk, carry, cache, record, cfg, np.array_split(np.arange(d["streams"]), W.BELIEF_GROUPS), Pc)
        gen.manual_seed(SB["explore_seed"] + base + u)
        pin, motion = sb.feats(chunk, Pc, bel, den.mem_score, gen)
        del Pc, bel
        if u % 100 == 0:
            sb.flush_calibration(calib); calib.fit()
        boot = TR.bootstrap_rows(cfg, ck["world_seed"], base + u)
        for grp in opt.param_groups:                                     # only the new weights warm up
            if not grp["continued"]:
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
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        den.place_input = den.place_sub = None
        if u % 100 == 0 or u == updates:
            log.append({"update": u, "g1": float(np.mean(losses[-100 * micro:])), "read_out_norm": float(den.mem_out.weight.norm()),
                        "motion_input_norm": float(den.mem_motion[-1].weight.norm()), "score_out_norm": float(den.mem_score.out.weight.norm()),
                        "null_key_norm": float(den.mem_null.norm()), "rates": [g["lr"] for g in opt.param_groups],
                        "sec_per_update": (time.time() - t0) / u})
            print(json.dumps(log[-1]), flush=True)
            (RUN / "train_log.json").write_text(json.dumps(log, indent=1) + "\n")
        if u in saves:
            torch.save({"read": {k: v for k, v in den.state_dict().items()}, "update": u, "calib": calib.state()}, RUN / f"denoiser_{u}.pt")


if __name__ == "__main__":
    main()
