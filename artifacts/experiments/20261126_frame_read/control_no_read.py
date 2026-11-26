"""The separating control for diagnosis 4: stage B's recipe with the read never used.

The question: after stage B, the denoiser's own route for the previous frame's content is 29-31% worse than P1.5's
(diagnosis 3). Is that because the read took the work over, or because stage B's fine-tune drifts the denoiser
whatever is added? Stage B trains at 1e-4, 10-30 times P1.5's final learning rate (3e-6 to 1e-5).

The recipe is world.train's, identical except that the denoiser is never given the read's input:
- the same streams and seeds;
- 2,000 updates, lr 1e-4, warm-up 100, 4 micro-batches of 4 streams;
- the whole denoiser trainable;
- the committed motion input kept, with the calibration refits.

The read's weights exist but receive no gradient, so AdamW skips them.

    MAMBA_DETERMINISTIC=1 LOC_DEVICE=cuda JAX_PLATFORMS=cpu PYTHONPATH=$PWD .venv/bin/python \
        -m artifacts.experiments.20261126_frame_read.control_no_read
"""
import importlib, json, os, time

import numpy as np
import torch

W = importlib.import_module("artifacts.experiments.20261126_frame_read.world")
FR, PL, PR, S2, D, M, TR = W.FR, W.PL, W.PR, W.S2, W.D, W.M, W.TR
DEV, SB, HERE = W.DEV, W.SB, W.HERE
RUN = HERE / "run_no_read"


def main(updates=None, saves=(1000, 2000)):
    assert os.environ.get("MAMBA_DETERMINISTIC") == "1"
    updates = updates or SB["updates"]
    RUN.mkdir(parents=True, exist_ok=True)
    parts = PL.load()
    ck = torch.load(S2.P15, map_location=DEV, weights_only=False)
    model, cfg = S2.AI.load(S2.P15)
    d, P = cfg["data"], cfg["data"]["context_prefix"]
    for prm in model.parameters():
        prm.requires_grad_(False)
    den = model.denoiser
    Bd = W.belief_dim(cfg)
    W.install(den, parts, Bd)
    wrapped = M.shortcut_loss

    def shortcut_loss(d, x0, prev_action, memory, fix, episode, valid, sc, bootstrap, start, levels=None, noise=None):
        # world.install's wrapper sets the bootstrap rows' motion only alongside the read's input; here there is no read
        if getattr(d, "motion_input", None) is not None:
            d.motion_sub = d.motion_input[bootstrap]
        return wrapped(d, x0, prev_action, memory, fix, episode, valid, sc, bootstrap, start, levels, noise)
    M.shortcut_loss = shortcut_loss
    params = list(den.parameters())
    for prm in params:
        prm.requires_grad_(True)
    model.gaze_forecast = None
    model.train()
    den.checkpoint = cfg["p1"]["activation_checkpointing"]
    opt = torch.optim.AdamW(params, lr=SB["lr"], betas=tuple(cfg["optimizer"]["betas"]), eps=cfg["optimizer"]["eps"], weight_decay=0.01)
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
        _, motion = sb.feats(chunk, Pc, bel, den.mem_score, gen)       # the committed motion (the memory side runs as in stage B)
        del Pc, bel
        if u % 100 == 0:
            sb.flush_calibration(calib); calib.fit()
        boot = TR.bootstrap_rows(cfg, ck["world_seed"], base + u)
        for grp in opt.param_groups:
            grp["lr"] = SB["lr"] * min(1.0, u / SB["warmup"])
        opt.zero_grad(set_to_none=True)
        for rows in np.array_split(np.arange(d["streams"]), micro):
            den.place_input = None                                       # the only difference from stage B: no read
            den.motion_input = motion[rows]
            terms, c_new, cache_new, rec_new = TR.p1_losses(model, D.select(chunk, rows), M.carry_rows(carry, rows), cache[rows],
                                                            None, cfg, boot[rows], base + u, None, record[rows], None)
            (terms["g1"] / micro).backward()
            M.carry_put(carry, rows, c_new)
            cache[rows], record[rows] = cache_new, rec_new
            losses.append(float(terms["g1"].detach()))
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        if u % 100 == 0 or u == updates:
            log.append({"update": u, "g1": float(np.mean(losses[-100 * micro:])), "motion_input_norm": float(den.mem_motion[-1].weight.norm()),
                        "read_out_norm": float(den.mem_out.weight.norm()), "sec_per_update": (time.time() - t0) / u})
            print(json.dumps(log[-1]), flush=True)
            (RUN / "train_log.json").write_text(json.dumps(log, indent=1) + "\n")
        if u in saves:
            torch.save({"read": {k: v for k, v in den.state_dict().items()}, "update": u, "calib": calib.state()}, RUN / f"denoiser_{u}.pt")


if __name__ == "__main__":
    main()
