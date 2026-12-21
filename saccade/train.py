"""M0 training phases (saccade/design/M0_CODE.md; CURRICULUM.md; LOSSES.md). P1 = one-step world training on
episode streams with carried Mamba state (TBTT), diffusion forcing over chunks with an 8-frame context prefix, and
harmonised groups G1 (next percept, shortcut forcing), G2 (TSP, fovea reconstruction), G3 (reward, continuation), G4
(forecasts). AP1 (12-10, AGENT.md decision 3 item 7): the predictive eye (saccade/predictive_eye.py) chooses each target
frame's glimpse, taught throughout and released at checkpoints. Earlier recipes run from commits edc2e22d (P1-F4 with the
chooser) and fa6edd1a. P2 / P3 are written against these interfaces.
Usage (project venv, GPU, MAMBA_DETERMINISTIC=1, PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; long runs via
systemd-run): python -m saccade.train p1 WORLD_SEED [--updates N] [--steps S] [--episodes N] [--out DIR] [--no-checkpoints]
"""
import argparse, hashlib, json, math, os, subprocess, time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from saccade import chooser as C, data as D, model as M

ROOT = Path(__file__).resolve().parents[1]


def load_cfg() -> dict:
    return yaml.safe_load((ROOT / "saccade/m0.yaml").read_text())


def file_sha256(path) -> str:
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def run_provenance(cfg) -> dict:
    """Small, content-based identity; unrelated repository commits may change without changing a run."""
    sources = ("saccade/model.py", "saccade/fused.py", "saccade/train.py", "saccade/data.py", "saccade/chooser.py",
               "saccade/m0.yaml")
    if cfg["fixation"].get("predictive_eye"):
        sources += ("saccade/predictive_eye.py", "saccade/gaze_rollout.py", "saccade/gaze_credit.py")
    mem = cfg.get("memory")                                              # the place memory's frozen inputs (Codex's review)
    inputs = (mem["location"], *(f"{mem['sensor']}/{n}" for n in ("s0_train_labels.npz", "s0_dev_labels.npz"))) if mem else ()
    return {"git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
            "source_sha256": {p: file_sha256(ROOT / p) for p in sources},
            "inputs_sha256": {p: file_sha256(ROOT / p) for p in inputs},
            "manifest_sha256": file_sha256(ROOT / cfg["data"]["corpus"] / "manifest.json"),
            "targets_sha256": file_sha256(D.targets_dir(cfg) / "change_targets.npy") if cfg["heads"].get("change_map") else None,
            "torch": str(torch.__version__)}


def validate_resume(checkpoint, cfg, world_seed, provenance):
    """Fail before restoring any state if this is a different recipe, seed, source or corpus."""
    if checkpoint.get("cfg") != cfg or checkpoint.get("world_seed") != world_seed:
        raise ValueError("Resume configuration or world seed differs from the checkpoint")
    saved = checkpoint.get("provenance", {})
    for key in ("source_sha256", "inputs_sha256", "manifest_sha256", "targets_sha256", "torch"):
        if saved.get(key) != provenance[key]:
            raise ValueError(f"Resume identity differs: {key}")


def pin_kernels() -> dict:
    """Mamba-3's Triton kernels at one launch configuration each (Codex, 20261221_phase5/replay.py). Their autotuners time
    the candidates at first use and ignore MAMBA_DETERMINISTIC, so a restarted run could take another configuration,
    with another speed and rounding."""
    from importlib import import_module
    from triton.runtime.autotuner import Autotuner

    chosen = {}
    for name in ("angle_dt", "mamba3_siso_fwd", "mamba3_siso_bwd"):
        for k, tuner in vars(import_module("mamba_ssm.ops.triton.mamba3." + name)).items():
            if isinstance(tuner, Autotuner):
                tuner.configs = [next(c for c in tuner.configs if c.num_warps == 4 and c.num_stages == 2 and getattr(c, "maxnreg", None) is None)]
                chosen[k] = str(tuner.configs[0])
    return chosen


def encoder_grad_norms(model, terms):
    """Raw per-loss encoder gradient norms, without changing .grad or consuming training RNG."""
    params = tuple(model.perception.parameters())
    result = {}
    for name, loss in terms.items():
        grads = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
        squares = [g.detach().float().square().sum() for g in grads if g is not None]
        result[name] = float(torch.stack(squares).sum().sqrt()) if squares else 0.0
    return result


def encoder_diagnostics(model, chunk, carry, cache, targets, cfg, bootstrap=None, update=None, forecast_windows=None,
                        record=None, gaze=None, place=None):
    """One stream, at most 64 new frames, after training backward. Preserve RNG and accumulated .grad.

    Reusing the full retained training graph for six extra backwards exceeded the 6 GB device budget.
    The bounded recomputation uses the same pre-update parameters and incoming history, not a new data draw.
    P1.5: that stream's spatial-history state and gaze rows (gaze_rows) when the recipe has them.
    """
    n = cfg["data"]["context_prefix"] + 64
    bounded = {k: v[:1, :n] for k, v in chunk.items()}
    with torch.random.fork_rng(devices=[cache.device.index]):
        fw = None if forecast_windows is None else forecast_windows[:1, :n - cfg["data"]["context_prefix"]]
        terms = p1_losses(model, bounded, carry, cache, targets, cfg, bootstrap[:1], update, fw, record, gaze, place)[0]
        return encoder_grad_norms(model, terms)


def gaze_rows(controller, rows, steps, limit=None):
    """P1.5: the gaze forecast's inputs for the streams `rows` (sorted): the chooser's inputs and teacher distribution
    of their eligible new frames (Controller.prepare, before the world's update) and their local flat rows [len(rows) *
    steps]; `limit` keeps the first frames of each stream (encoder_diagnostics' bounded chunk)."""
    xx, _, ids = controller.pending
    r = torch.as_tensor(rows, device=ids.device)
    sid, tid = ids // steps, ids % steps
    keep = torch.isin(sid, r) & (tid < (limit or steps))
    local = torch.searchsorted(r, sid[keep]) * (limit or steps) + tid[keep]
    return tuple(z[ids[keep]] for z in xx), controller.teacher[keep], local


def bootstrap_rows(cfg, world_seed, update) -> np.ndarray:
    """Shortcut forcing: the update's bootstrap (self-consistency) streams, a fraction of the batch as in both Dreamer 4
    reimplementations (self_fraction 0.25, round, at most B - 1). They pick the batch's last rows of random sequences;
    here streams persist, so a fresh random subset per update (its own seed: resumable, the training RNG untouched)."""
    n = cfg["data"]["streams"]
    k = max(0, min(n - 1, round(cfg["edm"]["shortcut"]["self_fraction"] * n)))
    rows = np.zeros(n, bool)
    rows[np.random.default_rng([world_seed, update]).choice(n, k, replace=False)] = True
    return rows


def set_reward_values(model: M.M0, episodes):
    """LOSSES G3: a sampled bin decodes to the mean of the train-split rewards falling in it (bin centre if none)."""
    r = torch.as_tensor(np.concatenate([D.episode_fields(e)["rewards"].numpy() for e in episodes]))
    out = model.outcome
    k = out.bin_of(r.to(out.edges.device))
    total = torch.zeros(out.bins, dtype=torch.float64, device=k.device).index_add_(0, k, r.double().to(k.device))
    count = torch.bincount(k, minlength=out.bins)
    out.bin_value.copy_(torch.where(count > 0, total / count.clamp(min=1), out.bin_value.double()).float())


def set_location(model: M.M0, cfg):
    """The place memory's location code: stage A's (AGENT.md decision 6), frozen in the model's buffers, and the address
    of every sighting read from it (Location.calibrate)."""
    st = torch.load(ROOT / cfg["memory"]["location"], map_location="cpu", weights_only=False)
    loc = model.denoiser.place.location
    loc.W.copy_(st["code"]["W"]), loc.psi.copy_(st["code"]["psi"]), loc.world.copy_(st["calib"]["world"])
    loc.calibrate(cfg["memory"]["null_score"])


def lr_factor(frames: float, cfg) -> float:
    """Linear warm-up, then cosine to min_lr_ratio, both indexed by frames seen (CURRICULUM, Budgets)."""
    o, total = cfg["optimizer"], cfg["p1"]["frames"]
    if frames < o["warmup_frames"]:
        return frames / o["warmup_frames"]
    u = min(1.0, (frames - o["warmup_frames"]) / (total - o["warmup_frames"]))
    return o["min_lr_ratio"] + (1 - o["min_lr_ratio"]) * 0.5 * (1 + math.cos(math.pi * u))


def autocast(dev, cfg):
    return torch.autocast(dev.type, torch.bfloat16, enabled=dev.type == "cuda" and cfg["p1"]["precision"] == "bf16_autocast")


def tensors(chunk: dict, device) -> dict:
    return {k: torch.as_tensor(v, device=device) for k, v in chunk.items() if k != "target"}


def p1_losses(model: M.M0, chunk: dict, carry, cache, targets, cfg, bootstrap=None, update=None, forecast_windows=None,
              record=None, gaze=None, place=None, gaze_credit=None):
    """One microbatch of streams: chunk arrays [B, P + T, ...] (prefix = context only), carried Mamba state, cache =
    predicted beliefs [B, P + 1, W] of the prefix frames and of chunk frame 0 (computed in the previous chunk,
    detached; never replayed through Mamba), these streams' bootstrap rows (bootstrap_rows), the update index (the
    bootstrap start) and, with heads.forecast, the TSP forecast's window index per new frame [B, T] (forecast_windows).
    Returns (loss terms, new carry, new cache).
    P1.5: with the spatial history (model.record), `record` [B, 81, dim] is its state after the frame before chunk
    frame 0, and a 4th value is returned, the state after chunk frame T - 1 (the frame before the next chunk's frame 0).
    With heads.gaze_forecast, `gaze` = (the chooser's inputs, its window distribution, local flat rows [B * T]) of these
    streams' eligible new frames. With losses.route_by_role the reward, continuation, forecast and gaze heads read a
    second Mamba pass over detached percepts: their gradients reach Mamba and its input maps, never the encoder
    (Dreamer 4's frozen tokenizer; IRIS); G1 and TSP keep the attached pass.
    AP1: with the memory (cfg memory), `place` is these streams' store (PlaceStore, before the chunk): the G1 pass reads it
    and writes the chunk's rows (the one-pass writer); the caller advances its cursor. Mamba's own memory is in `carry`."""
    P = cfg["data"]["context_prefix"]
    dev = cache.device
    t = tensors(chunk, dev)
    first, fix = t["first"], t["fixation"]
    L = first.shape[1]
    with autocast(dev, cfg):
        Pc = model.perception(t["frames"][:, P:], fix[:, P:])
        with torch.no_grad():
            Pp = model.perception(t["frames"][:, :P], fix[:, :P])
        rin = rst = new_record = None
        if model.record is not None:
            rin, rst = model.record.scan(torch.cat([model.record.input(Pp.p, Pp.g, Pp.fix),       # P1.6: with the glimpse
                                                    model.record.input(Pc.p, Pc.g, Pc.fix).detach()], 1), first, record)
            new_record = rst[:, L - P - 1].clone()                       # carried in fp32; Mamba reads the state after each
            half = lambda z: z.to(torch.bfloat16) if torch.is_autocast_enabled(dev.type) else z   # new frame. Both reads are
            rin, rst = half(rin), half(rst[:, P:]).contiguous()          # linear: autocast's bf16, kept once (6 GB card)
        emb = model.belief.percept_embed(Pc, rst)
        x = model.belief.tokens(emb, t["reward"][:, P:], t["terminated"][:, P:], t["action"][:, P:])
        seq = first[:, P:].long().cumsum(1).repeat_interleave(2, 1)
        fresh = first[:, P:] & (t["world"][:, P:] != t["world"][:, P - 1:-1])   # a life in a new world: nothing remembered
        y, carry_out = model.belief(x, carry, seq, fresh=fresh)
        nxt = y[:, 1::2]                                                 # predicted belief of frame t + 1
        b_pred = torch.cat([cache.to(nxt.dtype), nxt[:, :-1]], 1) * (~first)[..., None]   # zero belief at resets
        new_cache = torch.cat([b_pred[:, -P:], nxt[:, -1:]], 1).detach().float()
        emb_d, b_pred_d = emb, b_pred
        if cfg["losses"].get("route_by_role"):
            emb_d = model.belief.percept_embed(Pc.replace(*(z.detach() for z in Pc.parts())), rst)
            y_d, _ = model.belief(model.belief.tokens(emb_d, t["reward"][:, P:], t["terminated"][:, P:], t["action"][:, P:]), carry, seq, fresh=fresh)
            b_pred_d = torch.cat([cache.to(y_d.dtype), y_d[:, 1::2][:, :-1]], 1) * (~first)[..., None]
        carry = carry_out
        x0 = tuple(torch.cat([a, b.detach()], 1) for a, b in zip(Pp.parts(), Pc.parts()))
        sc = cfg["edm"]["shortcut"]                                      # Dreamer 4's shortcut forcing (P1-F4)
        memory = model.belief.memory(b_pred) if rin is None else (model.belief.memory(b_pred), rin)
        run = None if place is None else model.denoiser.place.run(place, Pc, t, P)
        hid = None if model.movement is None else []
        g1 = M.shortcut_loss(model.denoiser, x0, t["prev_action"], memory, fix, t["episode"], t["valid"], sc,
                             torch.as_tensor(bootstrap, device=dev), update >= sc["bootstrap_start"], place=run,
                             pos=t.get("position"), hidden=hid)[:, P:].mean()
        if gaze_credit is not None:
            gaze_credit(x0, t["prev_action"], memory, fix, run)
        bp, cells = b_pred[:, P:], M.window(fix[:, P:])
        bpd = b_pred_d[:, P:]
        pix = M.cell_pixels(M.crop(t["frames"][:, P:], fix[:, P:]))
        assert cfg["heads"]["pixel_decoder"]["mean_loss"] == "faithful"   # LOSSES G2 (10-31): Stirn et al. 2023
        vs = Pc.v.detach()                                               # the scale's lighting input (the mean never reads it)
        mt, st = model.pixels(model.tsp.predict(bp, Pc.p, Pc.v, cells), vs, cells)
        mr, sr = model.pixels(model.tsp.reconstruct(Pc.g, Pc.v, cells), vs, cells)
        y = pix.float() / 127.5 - 1
        tsp, rec = (mt.float() - y).square().mean(), (mr.float() - y).square().mean()
        noise = M.pixel_nll(mt.detach(), st, pix).mean() + M.pixel_nll(mr.detach(), sr, pix).mean()
        terms = {}
        if model.change is not None:                                     # historical recipes (P1-F5 removed it)
            logit = model.change(torch.cat([Pp.p, Pc.p], 1)[:, P - 1:L - 1], Pc.p, bp)
            idx = chunk["target"][:, P:]
            tgt = np.full((*idx.shape, D.GRID, D.GRID, len(D.CHANGE_MODES)), np.nan, np.float32)
            tgt[idx >= 0] = targets[idx[idx >= 0]] if targets is not None else np.nan
            tgt = torch.as_tensor(tgt, device=dev)
            ok = torch.isfinite(tgt)
            terms["change"] = F.binary_cross_entropy_with_logits(logit.float()[ok], tgt[ok]) if ok.any() else logit.sum() * 0
        if hid:                                                          # the movement head (AGENT.md decision 6 item 8): frame
            tok, ramp = hid                                              # t's scored-pass tokens, detached, and the command at t ->
            d = t["position"][:, P + 1:] - t["position"][:, P:-1]        # the sensed displacement into t + 1, each frame weighted
            hit = (d[:, :, None] == model.movement.codes).all(-1)        # by its physical loss ramp
            ok = t["valid"][:, P:-1] & t["valid"][:, P + 1:] & ~first[:, P + 1:] & hit.any(-1)
            ce = F.cross_entropy(model.movement(tok[:, P:-1].detach()[ok], t["action"][:, P:-1][ok]).float(),
                                 hit[ok].float().argmax(-1), reduction="none")
            terms["movement"] = (ce * ramp[:, P:-1][ok]).sum() / ramp[:, P:-1][ok].sum().clamp(min=1e-6)
        nf = ~first[:, P:] & t["valid"][:, P:]
        h = model.outcome.features(bpd, emb_d)[nf]
        r = t["reward"][:, P:][nf]
        alive = (~t["terminated"][:, P:][nf]).float()
        reward = -model.outcome.reward_logp(h, r).mean()
        cont = F.binary_cross_entropy_with_logits(model.outcome.cont_logit(h, r).float(), alive)
        if fcfg := cfg["heads"].get("forecast"):                         # P1-F5: training-only forecast modes, no frame-t input
            if forecast_windows is None:                                 # other callers: a deterministic gaze-independent draw
                forecast_windows = np.random.default_rng([fcfg["seed"], int(update or 0)]).integers(49, size=tuple(nf.shape))
            if model.token_forecast is not None:                         # change form, every cell, in place of TSP's forecast:
                with torch.autocast(dev.type, enabled=False):            # observed previous tokens + head(belief), plain MSE,
                    prev = torch.cat([Pp.p, Pc.p], 1)[:, P - 1:L - 1].detach().float()   # both token sets detached (fp32 head)
                    tf = prev + model.token_forecast(bp.float())
                    terms["token_forecast"] = (tf - Pc.p.detach().float()).square()[nf].mean()
            elif fcfg.get("tsp", True):                                  # P1-F6.1 (tsp: false): no visual forecast at all
                fx = C.CENTRES.to(dev)[torch.as_tensor(forecast_windows, device=dev)]   # one window per frame, gaze-independent
                fc = M.window(fx)
                mf = model.pixels.mean(model.tsp.predict(bp, None, None, fc))
                yf = M.cell_pixels(M.crop(t["frames"][:, P:], fx)).float() / 127.5 - 1
                terms["tsp_forecast"] = (mf.float() - yf).square()[nf].mean()
            hf = model.outcome.features(bpd, None)[nf]
            rf = -model.outcome.reward_logp(hf, r).mean()
            if fcfg.get("reward_distances", 1) > 1:                      # P1-F6.1, Dreamer 4 MTP (Eq. 9, unweighted sum):
                terms["reward_forecast_1"] = rf                          # frame t's reward from the belief predicted before
                ha = model.outcome.features(b_pred_d, None)              # frame t - d + 1 (prefix rows: the cache, detached),
                seg = first.long().cumsum(1)                             # only when no episode starts in [t - d + 1, t]
                ahead = 0
                for d in range(2, fcfg["reward_distances"] + 1):
                    s = slice(P - d + 1, L - d + 1)
                    ok = nf & (seg[:, P:] == seg[:, s]) & ~first[:, s] & t["valid"][:, s]
                    ld = -model.outcome.ahead_logp(ha[:, s][ok], t["reward"][:, P:][ok], d).mean() if ok.any() else ha.sum() * 0
                    terms[f"reward_forecast_{d}"] = ld       # logged per distance; only the combination is grouped
                    ahead = ahead + ld
                if fcfg.get("reward_ahead_reduction", "sum") == "mean":  # P1-F6.1 review (Codex): distance 1 at full weight,
                    ahead = ahead / (fcfg["reward_distances"] - 1)       # distances 2-8 together one term's worth (LOSSES 1)
                rf = rf + ahead
            terms.update(reward_forecast=rf,
                         cont_forecast=F.binary_cross_entropy_with_logits(model.outcome.cont_logit(hf, r).float(), alive))
        if model.gaze_forecast is not None:                              # P1.5: the chooser's distribution, before frame t
            xx, q, rows = gaze                                           # (gaze.py's loss: cross-entropy to the teacher)
            logit = model.gaze_forecast(xx, bpd.reshape(-1, bpd.shape[-1])[rows])
            terms["gaze_forecast"] = -(q * logit.float().log_softmax(-1)).sum(-1).mean() if len(rows) else logit.sum() * 0
    terms.update(g1=g1, tsp=tsp, rec=rec, reward=reward, cont=cont,
                 noise=noise)                                            # noise reaches only the scale network: outside the groups
    out = ({k: v.float() for k, v in terms.items()}, carry, new_cache)
    return out if model.record is None else (*out, new_record)


def groups(terms: dict) -> dict:
    """LOSSES terms table: G1 next percept; G2 grounding (TSP, fovea reconstruction; the change map in historical
    recipes); G3 consequences; G4 forecasts (P1-F5: TSP or, with heads.forecast.tokens, the token forecast; reward and
    continuation before the frame)."""
    g = {"G1": terms["g1"], "G2": terms.get("change", 0) + terms["tsp"] + terms["rec"], "G3": terms["reward"] + terms["cont"]}
    if "reward_forecast" in terms:
        g["G4"] = terms.get("tsp_forecast", terms.get("token_forecast", 0)) + terms["reward_forecast"] + terms["cont_forecast"]
    if "gaze_forecast" in terms:                                         # P1.5: its own group (a task of its own,
        g["G5"] = terms["gaze_forecast"]                                 # HarmonyDream's grouping; nats per frame)
    return g


@torch.no_grad()
def monitor(model: M.M0, cfg, episodes, n_windows=None) -> dict:
    """Fixed held-out reading, with temporary raw-token diagnostics and no training-state changes."""
    stats = {}

    def capture(name):
        def hook(module, inputs, output):
            x = output.float()
            if name == "fovea":
                x = x.movedim(1, -1)
            x = x.reshape(-1, x.shape[-1])
            total, squares = x.sum(0).double(), x.square().sum(0).double()
            if name not in stats:
                stats[name] = [0, torch.zeros_like(total), torch.zeros_like(squares)]
            stats[name][0] += len(x)
            stats[name][1] += total
            stats[name][2] += squares
        return hook

    hooks = [module.register_forward_hook(capture(name)) for name, module in
             (("periphery", model.perception.p_out), ("fovea", model.perception.fovea), ("lighting", model.perception.light))]
    was = model.training
    model.eval()
    try:
        result = _monitor(model, cfg, episodes, n_windows)
    finally:
        for hook in hooks:
            hook.remove()
        model.train(was)
    result["raw_token_statistics"] = {
        name: {"tokens": n, "mean_channel_std": float((sq / n - (s / n).square()).clamp(min=0).sqrt().mean()),
               "rms": float((sq.mean() / n).sqrt())} for name, (n, s, sq) in stats.items()}
    return result


@torch.no_grad()
def _monitor(model: M.M0, cfg, episodes, n_windows=None) -> dict:
    """The fixed P1 monitor (CURRICULUM, Budgets): the flow term of G1 (ramp-weighted x-space error) on the target frame
    of fixed held-out windows at every finest-grid signal level (8 context frames at the context signal level), fixed
    noise draws, fixed fixations; beliefs from Mamba over each whole episode. Also token diagnostics (never gates):
    effective rank of the periphery tokens. AP1: the store written over each whole episode in 64-frame chunks in their
    context role (as in life; fixed noise), every window's frames reading it at each level; the clock's interpolation error."""
    m, e = cfg["p1"]["monitor"], cfg["edm"]
    place = model.denoiser.place
    P, dev = cfg["data"]["context_prefix"], next(model.parameters()).device
    lengths = np.array([ep.T for ep in episodes])
    rng = np.random.default_rng(m["fixed_noise_seed"])
    picks = rng.choice(int(lengths.sum()), n_windows or m["windows"], replace=False)
    off = np.r_[0, np.cumsum(lengths)]
    ep_of = np.searchsorted(off, picks, side="right") - 1
    k = e["shortcut"]["k_max"]
    levels = torch.arange(k, device=dev)
    losses, toks = [], []
    for i in np.unique(ep_of):
        ep = episodes[i]
        recs = [[(i, 1, t, *D.fixation_prior(np.random.default_rng([m["fixed_fixation_seed"], int(i), t]), ()))
                 for t in range(ep.T + 1)]]
        parts, pes = [], []                                              # gathered and perceived 512 frames at a time: a
        for a in range(0, ep.T + 1, 512):                                # long Pac-Man game's frames are 3.4 GB
            g = D.gather(episodes, [recs[0][a:a + 512]], sensor=place and cfg["memory"]["sensor"])
            with autocast(dev, cfg):
                pes.append(model.perception(torch.as_tensor(g.pop("frames")).to(dev), torch.as_tensor(g["fixation"], device=dev)).parts())
            parts.append(g)
        c = tensors({k: np.concatenate([g[k] for g in parts], 1) for k in parts[0]}, dev)
        with autocast(dev, cfg):
            Pe = M.Percept(*(torch.cat(z_, 1) for z_ in zip(*pes)), c["fixation"])
            toks.append(Pe.p[0, ::8].reshape(-1, Pe.p.shape[-1]).float())
            rin = None                                                   # P1.5: the spatial history from the episode's start,
            if model.record is None:                                     # scanned in 256-frame pieces (P1.6's 2,048-dim record
                emb = model.belief.percept_embed(Pe)                     # over a whole long episode exceeded 6 GB); the
            else:                                                        # denoiser's read kept for the windows' frames only
                start = torch.zeros(Pe.p.shape[:2], dtype=torch.bool, device=dev); start[:, 0] = True
                xr, state, embs, rin = model.record.input(Pe.p, Pe.g, Pe.fix), model.record.zero(1, dev), [], {}
                need = {u for t in (picks[ep_of == i] - off[i] + 1).tolist() for u in range(max(0, t - P), t + 1)}
                need = set(range(ep.T + 1)) if place else need               # AP1: the memory's context passes
                for a in range(0, ep.T + 1, 256):
                    ri, rs = model.record.scan(xr[:, a:a + 256], start[:, a:a + 256], state)
                    embs.append(model.belief.percept_embed(M.Percept(*(z[:, a:a + 256] for z in Pe.parts()), Pe.fix[:, a:a + 256]), rs))
                    ri = ri.cpu()                                        # on the host: with the memory every frame's read is
                    rin.update({u: ri[:, u - a].clone() for u in need if a <= u < a + 256})   # kept (331 KB each: a Pac-Man
                                                                         # game's 3.7 GB); copies: a view keeps its chunk (Codex)
                    state = rs[:, -1]
                emb = torch.cat(embs, 1)
            x = model.belief.tokens(emb, c["reward"], c["terminated"], c["action"])
            y, _ = model.belief(x, model.belief.initial(1, dev))
            b_pred = torch.cat([torch.zeros_like(y[:, :1]), y[:, 1::2][:, :-1]], 1)
            if place is not None:
                st = place.store(1, P + ep.T + 1, dev, blank=P)
                gc = torch.Generator(device=dev).manual_seed(m["fixed_noise_seed"] * 1_000_003 + int(i) * 4_099 + 4_098)
                for a in range(0, ep.T + 1, 64):
                    j = torch.arange(a - P, min(a + 64, ep.T + 1), device=dev)
                    ok, j = j[None] >= 0, j.clamp(min=0)
                    get = lambda z: z[:, j]
                    mc = model.belief.memory(get(b_pred))
                    cc = {**{n: get(c[n]) for n in ("position", "episode", "world", "first", "prev_action", "fixation")}, "valid": ok}
                    run = place.run(st, M.Percept(*(z[:, j[P:]] for z in (*Pe.parts(), Pe.fix))), cc, P)
                    M.place_context(model.denoiser, tuple(get(z) for z in Pe.parts()), get(c["prev_action"]),
                                    mc if rin is None else (mc, torch.stack([rin[u] for u in j.tolist()], 1).to(dev)),
                                    get(c["fixation"]), get(c["episode"]), ok, run, cfg, gc, pos=get(c["position"]))
                    st.t += len(j) - P
            for t in (picks[ep_of == i] - off[i] + 1).tolist():                     # target frame t >= 1
                sl = slice(max(0, t - P), t + 1)
                n = sl.stop - sl.start
                rep = lambda a: a[:, sl].expand(len(levels), *a[:, sl].shape[1:])
                g = torch.Generator(device=dev).manual_seed(m["fixed_noise_seed"] * 1_000_003 + int(i) * 4_099 + t)
                x0 = tuple(rep(a) for a in Pe.parts())
                noise = tuple(torch.randn(a.shape, device=dev, generator=g) for a in x0)
                sg = torch.full((len(levels), n), e["shortcut"]["context_signal"], device=dev, dtype=torch.long)
                sg[:, -1] = levels
                lv = [(sg, torch.full_like(sg, k.bit_length() - 1))] * 2
                mem = model.belief.memory(rep(b_pred))
                rw = None if rin is None else torch.stack([rin[u] for u in range(sl.start, sl.stop)], 1).to(dev).expand(len(levels), -1, -1, -1)
                run = None
                if place is not None:
                    row = torch.arange(sl.start, sl.stop, device=dev).expand(len(levels), -1)
                    run = M.PlaceRun(place, st, torch.zeros_like(row), row + P, *(rep(c[k_]) for k_ in ("position", "world", "episode")), st.t)
                l = M.shortcut_loss(model.denoiser, x0, rep(c["prev_action"]), mem if rin is None else (mem, rw),
                                    rep(c["fixation"]), rep(c["episode"]), rep(c["valid"]), e["shortcut"],
                                    torch.zeros(len(levels), dtype=torch.bool, device=dev), False, lv, noise,
                                    place=run, pos=rep(c["position"]) if "position" in c else None)
                losses.append(l[:, -1].float().cpu())
    L = torch.stack(losses)                                              # [windows, levels]
    tok = torch.cat(toks)
    ev = torch.linalg.eigvalsh(torch.cov(tok.T)).clamp(min=0)
    return {"g1": float(L.mean()), "g1_by_level": L.mean(0).tolist(),
            "levels": (levels.float() / k).tolist(),
            "periphery_effective_rank": float(ev.sum() ** 2 / (ev ** 2).sum()), "windows": len(L),
            **({} if place is None else {"clock_error": place.clock_error()})}


def atomic_checkpoint(state, path):
    """A crash mid-save leaves the previous file whole (Codex, 12-05)."""
    partial = path.with_suffix(".pt.partial")
    torch.save(state, partial)
    os.replace(partial, path)


def initial_record(model, streams, prefix, device):
    """The carried spatial-history state at the streams' start: a tensor, or a dict of per-stream tensors for an arm
    that carries more (rows are taken and put back per key)."""
    return model.record.zero(streams, device) if model.record is not None else None


def p1(cfg, world_seed, out_dir: Path, updates=None, steps=None, n_episodes=None, checkpoints=True, log_every=25):
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda")
    torch.manual_seed(world_seed)
    split = D.load_split(cfg)
    eps = split["train"][:n_episodes] if n_episodes else split["train"]
    targets = None
    if cfg["heads"].get("change_map"):                                    # historical recipes only (P1-F5 removed it)
        targets = np.load(D.targets_dir(cfg) / "change_targets.npy", mmap_mode="r")
        D.validate_change_targets(targets, split["train"], D.targets_dir(cfg))
    offsets = D.frame_offsets(split["train"])
    provenance = {**run_provenance(cfg), "kernels": pin_kernels()}
    d, P = cfg["data"], cfg["data"]["context_prefix"]
    assert max(d["accumulate_at_64"], d["accumulate_at_256"]) <= d["streams"], "a microbatch without streams"
    mem = cfg.get("memory")                                              # AP1: the place memory (AGENT.md decision 6)
    streams = D.Streams(eps, d["streams"], P, seed=world_seed, targets_offsets=offsets, sensor=mem and mem["sensor"])
    model = M.M0(cfg).to(dev)
    model.denoiser.checkpoint = cfg["p1"]["activation_checkpointing"]
    set_reward_values(model, split["train"])
    if mem:
        set_location(model, cfg)
    o = cfg["optimizer"]
    opt = torch.optim.AdamW(model.param_groups(), lr=o["lr"], betas=tuple(o["betas"]), eps=o["eps"])
    controller = C.Controller(model, cfg, out_dir, dev) if cfg["fixation"].get("chooser") else None   # without a chooser
    predictive = bool(cfg["fixation"].get("predictive_eye"))
    if predictive:
        from saccade.predictive_eye import Controller

        if controller is not None:
            raise ValueError("Choose a single fixation controller")
        controller = Controller(model, cfg, out_dir, dev, world_seed)
    assert controller or model.gaze_forecast is None, "the gaze forecast learns the chooser's distribution"   # every frame
                                                                         # keeps its streams' uniform draw (D.fixation_prior)
    W = cfg["belief"]["width"]
    st = {"frames": 0, "update": 0, "next_ckpt": 1}
    carry = model.belief.initial(d["streams"], dev)
    cache = torch.zeros(d["streams"], P + 1, W, device=dev)
    record = initial_record(model, d["streams"], P, dev)                 # P1.5: spatial history
    place = None
    if mem:                                                              # room for the longest world, its context and a chunk
        place = model.denoiser.place.store(d["streams"], max(e.T + 1 for e in eps) + P + (steps or max(d["chunk_steps"])), dev, blank=P)
    latest = out_dir / "latest.pt"
    if latest.exists():
        ck = torch.load(latest, weights_only=False, map_location=dev)
        validate_resume(ck, cfg, world_seed, provenance)
        model.load_state_dict(ck["model"]), opt.load_state_dict(ck["opt"]), streams.load_state(ck["streams"])
        carry, cache, st, record = ck["carry"], ck["cache"], ck["state"], ck.get("record")
        if mem:
            place.load(ck["place"])
        torch.set_rng_state(ck["rng"]["cpu"].cpu()), torch.cuda.set_rng_state(ck["rng"]["cuda"].cpu())
        if controller:
            controller.load_state(ck["fixation_controller"])
        del ck
        print(f"resumed at update {st['update']}, frames {st['frames']}", flush=True)
    total, every = cfg["p1"]["frames"], cfg["p1"]["frames"] * cfg["p1"]["checkpoint_every_fraction"]
    done = {r["checkpoint"] for r in map(json.loads, (out_dir / "log.jsonl").read_text().splitlines()) if "monitor" in r} \
        if (out_dir / "log.jsonl").exists() else set()
    log = open(out_dir / "log.jsonl", "a")
    for k in [k for k in range(1, st["next_ckpt"]) if k not in done]:  # a monitor that failed after its checkpoint was
        ck_k = torch.load(out_dir / f"ckpt_{k:02d}.pt", weights_only=False, map_location="cpu")   # saved (Codex 11-20):
        keep = {n: v.detach().cpu().clone() for n, v in model.state_dict().items()}   # backfilled from that checkpoint
        model.load_state_dict(ck_k["model"])
        mon = monitor(model, cfg, split["monitor"])
        model.load_state_dict(keep)
        log.write(json.dumps({"update": ck_k["state"]["update"], "frames": ck_k["state"]["frames"], "checkpoint": k,
                              "monitor": mon, "encoder_grad_norms": None, "backfilled": True}) + "\n"), log.flush()
        print("monitor (backfilled)", k, json.dumps(mon), flush=True)
        del ck_k, keep
    def snapshot():
        ck = {"model": model.state_dict(), "opt": opt.state_dict(), "streams": streams.state(), "carry": carry,
              "cache": cache, "record": record, "place": place and place.state(P), "state": dict(st), "cfg": cfg, "world_seed": world_seed,
              "provenance": provenance, "rng": {"cpu": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state()}}
        ck["fixation_controller"] = controller.state() if controller else None
        return ck

    if checkpoints and not latest.exists():                              # a fresh run's recovery point, before any trace
        atomic_checkpoint(snapshot(), latest)                            # row: a restart before the first checkpoint
    t0, u0 = time.time(), st["update"]                                   # resumes (Codex's review, 20261211_ap1_review)
    def record_rows(rows):
        if isinstance(record, dict):
            return {k: v[rows] for k, v in record.items()}
        return None if record is None else record[rows]

    while st["frames"] < total and (updates is None or st["update"] < updates):
        S = steps or (d["chunk_steps"][0] if st["frames"] < total / 2 else d["chunk_steps"][1])
        micro = d["accumulate_at_64"] if S == d["chunk_steps"][0] else d["accumulate_at_256"]
        chunk = streams.next(S)
        if mem:
            place.room(S, P)
        if predictive:
            controller.prepare(chunk, streams, carry, cache, record, st["frames"], st["update"])
        elif controller:
            controller.prepare(chunk, streams)
        at_checkpoint = checkpoints and st["frames"] + int(chunk["valid"][:, P:].sum()) >= st["next_ckpt"] * every
        f = lr_factor(st["frames"], cfg)
        for g in opt.param_groups:
            g["lr"] = o["lr"] * g["lr_scale"] * f
        opt.zero_grad(set_to_none=True)
        rows_all = np.array_split(np.arange(d["streams"]), micro)
        boot = bootstrap_rows(cfg, world_seed, st["update"])
        fw = None                                                        # TSP forecast windows: own seed, resumable
        if cfg["heads"].get("forecast"):
            fw = np.random.default_rng([cfg["heads"]["forecast"]["seed"], world_seed, st["update"]]).integers(49, size=(d["streams"], S))
        logs = []
        route_norms = None
        gazing = model.gaze_forecast is not None                         # P1.5
        if at_checkpoint:
            diagnostic_carry = M.carry_rows(carry, [0])
            diagnostic_cache = cache[:1].clone()
            diagnostic_record=record_rows([0])
            diagnostic_gaze = gaze_rows(controller, [0], S, 64) if gazing else None
            diagnostic_place = None if place is None else place.lanes(slice(0, 1)).clone()
        for rows in rows_all:
            out = p1_losses(model, D.select(chunk, rows), M.carry_rows(carry, rows), cache[rows], targets, cfg, boot[rows],
                            st["update"], None if fw is None else fw[rows], record_rows(rows),
                            gaze_rows(controller, rows, S) if gazing else None,
                            None if place is None else place.lanes(slice(rows[0], rows[-1] + 1)),
                            gaze_credit=controller.capture(rows) if predictive else None)
            terms, c_new, cache_new = out[:3]
            ((model.harmoniser(groups(terms)) + terms["noise"] + terms.get("movement", 0)) / micro).backward()   # the
            # scale network's and the movement head's terms reach only their own weights: outside the groups
            M.carry_put(carry, rows, c_new)
            cache[rows] = cache_new
            if isinstance(record,dict):
                for name,value in out[3].items():
                    record[name][rows]=value
            elif record is not None:
                record[rows] = out[3]
            logs.append({k: float(v.detach()) for k, v in terms.items()})
        del terms, c_new, cache_new, out
        if mem:
            place.t += S
        if at_checkpoint:
            route_norms = encoder_diagnostics(model, chunk, diagnostic_carry, diagnostic_cache, targets, cfg, boot, st["update"],
                                              fw, diagnostic_record, diagnostic_gaze, diagnostic_place)
        gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), o["grad_clip"], error_if_nonfinite=True))
        observed = int(chunk["valid"][:, P:].sum())
        if predictive:
            controller.learn(observed)
        opt.step()
        if controller and not predictive:
            controller.learn(observed)
        st["frames"] += observed
        st["update"] += 1
        if st["update"] % log_every == 0 or st["update"] == 1:
            rec = {"update": st["update"], "frames": st["frames"], "steps": S, "lr": o["lr"] * f, "grad_norm": gn,
                   "sigma": model.harmoniser.log_sigma.exp().tolist(),
                   **{k: float(np.mean([l[k] for l in logs])) for k in logs[0]},
                   "sec_per_update": (time.time() - t0) / (st["update"] - u0),
                   "peak_gib": torch.cuda.max_memory_allocated() / 2 ** 30}
            log.write(json.dumps(rec) + "\n"), log.flush()
            print(json.dumps(rec), flush=True)
            t0, u0 = time.time(), st["update"]
        if checkpoints and st["frames"] >= st["next_ckpt"] * every:
            if predictive:                                               # AP1's release, before the checkpoint holds it
                tr = time.time()
                with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                    controller.release(model, split["monitor"], st["frames"])
                log.write(json.dumps({"update": st["update"], "eye_release_seconds": time.time() - tr}) + "\n")
                log.flush(); t0, u0 = time.time(), st["update"]
            if st["next_ckpt"] in (cfg["fixation"].get("world_eye") or {}).get("refresh_after", ()):   # P1.6's world-eye
                tf = time.time()
                controller.refresh(eps, offsets, st["next_ckpt"])
                log.write(json.dumps({"update": st["update"], "world_eye_refresh": st["next_ckpt"], "seconds": time.time() - tf}) + "\n")
                log.flush(); t0, u0 = time.time(), st["update"]
            ck = snapshot()
            ck["state"]["next_ckpt"] += 1
            atomic_checkpoint(ck, out_dir / f"ckpt_{st['next_ckpt']:02d}.pt")
            atomic_checkpoint(ck, latest)
            mon = monitor(model, cfg, split["monitor"])
            log.write(json.dumps({"update": st["update"], "frames": st["frames"], "checkpoint": st["next_ckpt"],
                                  "monitor": mon, "encoder_grad_norms": route_norms}) + "\n"), log.flush()
            print("monitor", json.dumps(mon), flush=True)
            st["next_ckpt"] += 1
    if controller and not predictive:
        controller.close()
    return model


def main():
    a = argparse.ArgumentParser()
    a.add_argument("phase", choices=["p1"])
    a.add_argument("seed", type=int)
    a.add_argument("--updates", type=int)
    a.add_argument("--steps", type=int)
    a.add_argument("--episodes", type=int)
    a.add_argument("--out")
    a.add_argument("--no-checkpoints", action="store_true")
    args = a.parse_args()
    cfg = load_cfg()
    out = Path(args.out) if args.out else ROOT / cfg["p1"]["out_dir"] / f"p1_world{args.seed}"
    p1(cfg, args.seed, out, args.updates, args.steps, args.episodes, not args.no_checkpoints)


if __name__ == "__main__":
    main()
