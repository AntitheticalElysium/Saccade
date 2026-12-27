"""AP1's training (saccade/design/WORLD.md; AGENT.md): one-step world training on episode streams with
carried Mamba state (truncated backpropagation), diffusion forcing over chunks with an 8-frame context prefix, and
harmonised groups G1 (next percept, shortcut forcing), G2 (TSP, fovea reconstruction), G3 (reward, continuation) and G4
(their forecasts). The predictive eye (saccade/predictive_eye.py) chooses each target frame's glimpse, taught throughout
and released at checkpoints. AW1 goes on with the same training from an AP1's end, while the motor watches (motor.py).
Usage (project venv, GPU, MAMBA_DETERMINISTIC=1, PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; long runs via
systemd-run): python -m saccade.train p1|aw1 WORLD_SEED [--updates N] [--steps S] [--episodes N] [--out DIR] [--no-checkpoints]
"""
import argparse, hashlib, json, math, os, subprocess, time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from saccade import data as D, model as M
from saccade.motor import Watcher
from saccade.predictive_eye import Controller

ROOT = Path(__file__).resolve().parents[1]


def load_cfg() -> dict:
    return yaml.safe_load((ROOT / "saccade/m0.yaml").read_text())


def file_sha256(path) -> str:
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def run_provenance(cfg, watching=False) -> dict:
    """Small, content-based identity; unrelated repository commits may change without changing a run. watching: AW1's, which hangs on the motor too."""
    sources = [f"saccade/{n}" for n in ("asking.py", "model.py", "fused.py", "train.py", "data.py", "predictive_eye.py", "gaze_rollout.py",
                                        "gaze_credit.py", "m0.yaml", *(["motor.py"] if watching else []))]
    mem = cfg["memory"]                                                  # its frozen inputs
    inputs = (mem["location"], *(f"{mem['sensor']}/{n}" for n in ("s0_train_labels.npz", "s0_dev_labels.npz")))
    return {"git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
            "source_sha256": {p: file_sha256(ROOT / p) for p in sources},
            "inputs_sha256": {p: file_sha256(ROOT / p) for p in inputs},
            "manifest_sha256": {c["store"]: file_sha256(ROOT / c["store"] / "manifest.json") for c in cfg["data"]["corpora"]},
            "torch": str(torch.__version__)}


def validate_resume(checkpoint, cfg, world_seed, provenance):
    """Fail before restoring any state if this is a different recipe, seed, source or corpus."""
    if checkpoint.get("cfg") != cfg or checkpoint.get("world_seed") != world_seed:
        raise ValueError("Resume configuration or world seed differs from the checkpoint")
    saved = checkpoint.get("provenance", {})
    for key in ("source_sha256", "inputs_sha256", "manifest_sha256", "torch"):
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
                tuner.configs = [next(c for c in tuner.configs if (c.num_warps, c.num_stages, getattr(c, "maxnreg", None)) == (4, 2, None))]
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


def encoder_diagnostics(model, chunk, carry, cache, cfg, bootstrap, update, record, place):
    """encoder_grad_norms of one stream's first 64 new frames, recomputed after the training backward from the same
    pre-update weights and incoming history (the whole graph, kept for six more backwards, exceeds 6 GB). The training RNG
    and the accumulated .grad stay as they were."""
    bounded = {k: v[:1, :cfg["data"]["context_prefix"] + 64] for k, v in chunk.items()}
    with torch.random.fork_rng(devices=[cache.device.index]):
        terms = p1_losses(model, bounded, carry, cache, cfg, bootstrap[:1], update, record, place)[0]
        norms = encoder_grad_norms(model, terms)
        torch.autograd.grad(sum(terms.values()), [w for w in model.parameters() if w.requires_grad], allow_unused=True)
    return norms                                                         # (a last pass that keeps nothing: the memory's run
                                                                         # and its graph hold each other, 0.22 GiB a call)


def bootstrap_rows(cfg, world_seed, update) -> np.ndarray:
    """Shortcut forcing: the update's bootstrap (self-consistency) streams, a fraction of the batch as in both Dreamer 4
    reimplementations (self_fraction 0.25, round, at most B - 1). They pick the batch's last rows of random sequences;
    here streams persist, so a fresh random subset per update (its own seed: resumable, the training RNG untouched)."""
    n = cfg["data"]["streams"]
    k = max(0, min(n - 1, round(cfg["shortcut"]["self_fraction"] * n)))
    rows = np.zeros(n, bool)
    rows[np.random.default_rng([world_seed, update]).choice(n, k, replace=False)] = True
    return rows


def set_reward_values(model: M.M0, episodes):
    """A sampled bin decodes to the mean of the train-split rewards falling in it (bin centre if none)."""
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
    """Linear warm-up, then cosine to min_lr_ratio, both indexed by frames seen."""
    o, total = cfg["optimizer"], cfg["p1"]["frames"]
    if frames < o["warmup_frames"]:
        return frames / o["warmup_frames"]
    u = min(1.0, (frames - o["warmup_frames"]) / (total - o["warmup_frames"]))
    return o["min_lr_ratio"] + (1 - o["min_lr_ratio"]) * 0.5 * (1 + math.cos(math.pi * u))


def autocast(dev, cfg):
    return torch.autocast(dev.type, torch.bfloat16, enabled=dev.type == "cuda" and cfg["p1"]["precision"] == "bf16_autocast")


def tensors(chunk: dict, device) -> dict:
    return {k: torch.as_tensor(v, device=device) for k, v in chunk.items()}


def settle(model, place, t, at, belief):
    """Before frame `at` of the fields t is lived: what came of the last stored moment arrives with it, against what the belief predicted for it [B, W] expected."""
    model.denoiser.place.settle(place, t, at, model.outcome.surprise(belief, t["reward"][:, at], t["terminated"][:, at]))


def believed(model, place, x, carry, t, P, Pc=None, pasts=None, other=None):
    """Mamba over the new frames of a chunk (t: its fields [B, P + T], the first P context only; x [B, 2 T, W]: their tokens), `every` frames at a time: before each piece,
    what it may ask is renewed with the moments just lived, which are filed in `place` (a store's view; its cursor stays) as they come. Pc: the frames' percepts; pasts: what
    each piece may ask, from an earlier pass over the same frames, which filed them; other: a finished store whose moments of the same age it asks in place of its own.
    -> the outputs [B, 2 T, W], the carry after, and the pasts."""
    first, T, every, mind = t["first"][:, P:], x.shape[1] // 2, model.belief.recollection.every, model.belief.recollection
    fresh, life = first & (t["world"][:, P:] != t["world"][:, P - 1:-1]), first.long().cumsum(1)       # a life in a new world: nothing remembered
    st, new, out = place.lanes(slice(None)), pasts is None, []
    pasts = [] if new else pasts
    for i, a in enumerate(range(0, T, every)):
        s = slice(a, a + every)
        if new:
            pasts.append(mind.past(st if other is None else other, t=st.t))
        seq = (life[:, s] - (life[:, a - 1:a] if a else 0)).repeat_interleave(2, 1)
        y, carry = model.belief(x[:, 2 * a:2 * (a + every)], (*carry[:-1], pasts[i]), seq, fresh=fresh[:, s])
        out.append(y)
        if new and a + every < T:
            with torch.no_grad():
                c, z = {k: v[:, a:P + a + every] for k, v in t.items()}, y.detach()                     # (how the piece's first frame surprised is with the moment before it)
                model.denoiser.place.file(st, M.Percept(*(q[:, s] for q in (*Pc.parts(), Pc.fix))), c, P, z[:, ::2],
                                          model.outcome.surprise(F.pad(z[:, 1:-1:2], (0, 0, 1, 0)), c["reward"][:, P:], c["terminated"][:, P:]))
                st.t += every
                settle(model, st, t, P + a + every, z[:, -1])
    return torch.cat(out, 1), carry, pasts


def p1_losses(model: M.M0, chunk: dict, carry, cache, cfg, bootstrap, update, record, place, gaze_credit=None, aside=None):
    """One microbatch of streams: chunk arrays [B, P + T, ...] (prefix = context only); the state before it, carried from
    the previous chunk and detached: Mamba's, cache = the predicted beliefs [B, P + 1, W] of the prefix frames and of chunk
    frame 0, record [B, 81, dim] = the spatial history after the frame before the prefix, place = these streams' store
    (PlaceStore; its last moment settled: the chunk's moments are filed there, G1's pass asks it and writes the values, the
    one-pass writer; the caller advances its cursor). bootstrap: these streams' bootstrap rows (bootstrap_rows); update: its
    index (the bootstrap start). Returns (loss terms, the state after the chunk: carry, cache, record).
    aside: a list that receives what the motor watches (motor.Watcher), detached.
    The reward, continuation and forecast heads read a second Mamba pass over detached percepts: their gradients reach
    Mamba and its input maps, never the encoder (Dreamer 4's frozen tokenizer; IRIS); G1 and TSP keep the attached pass."""
    P, dev, sc = cfg["data"]["context_prefix"], cache.device, cfg["shortcut"]
    t = tensors(chunk, dev)
    first, fix = t["first"], t["fixation"]
    L = first.shape[1]
    with autocast(dev, cfg):
        Pc = model.perception(t["frames"][:, P:], fix[:, P:])
        with torch.no_grad():
            Pp = model.perception(t["frames"][:, :P], fix[:, :P])
        rin, rst = model.record.scan(torch.cat([Pp.p, Pc.p.detach()], 1), first, record)
        new_record = rst[:, L - P - 1].clone()                           # carried in fp32; Mamba reads the state after each
        half = lambda z: z.to(torch.bfloat16) if torch.is_autocast_enabled(dev.type) else z   # new frame. Both reads are
        rin, rst = half(rin), half(rst[:, P:]).contiguous()              # linear: autocast's bf16, kept once (6 GB card)

        def believe(percept, pasts=None):
            emb = model.belief.percept_embed(percept, rst)
            x = model.belief.tokens(emb, t["reward"][:, P:], t["terminated"][:, P:], t["action"][:, P:])
            y, after, pasts = believed(model, place, x, carry, t, P, Pc, pasts)
            nxt = y[:, 1::2]                                             # the predicted belief of frame t + 1
            pred = torch.cat([cache.to(nxt.dtype), nxt[:, :-1]], 1) * (~first)[..., None]   # zero belief at resets
            return emb, pred, nxt, after, pasts, y[:, ::2].detach()      # (last: once it has taken the frame in)
        _, b_pred, nxt, new_carry, pasts, state = believe(Pc)
        new_cache = torch.cat([b_pred[:, -P:], nxt[:, -1:]], 1).detach().float()
        emb_d, b_pred_d, *_ = believe(Pc.replace(*(z.detach() for z in Pc.parts())), pasts)
        x0 = tuple(torch.cat([a, b.detach()], 1) for a, b in zip(Pp.parts(), Pc.parts()))
        memory, hid = model.recall(b_pred, rin), []
        surprise = model.outcome.surprise(b_pred[:, P:].detach(), t["reward"][:, P:], t["terminated"][:, P:])
        run = model.denoiser.place.run(place, Pc, t, P, state, surprise)
        g1 = M.shortcut_loss(model.denoiser, x0, t["prev_action"], memory, fix, t["episode"], t["valid"], t["position"], sc,
                             torch.as_tensor(bootstrap, device=dev), update >= sc["bootstrap_start"], place=run,
                             hidden=hid)[:, P:].mean()
        if gaze_credit is not None:
            gaze_credit(x0, t["prev_action"], memory, fix, run)
        if aside is not None:
            aside.append(dict(x=x0, memory=tuple(z.detach() for z in memory), before=b_pred[:, P:].detach().float(), after=state.float(), c=t))
        bp, cells = b_pred[:, P:], M.window(fix[:, P:])
        pix = M.cell_pixels(M.crop(t["frames"][:, P:], fix[:, P:]))
        vs = Pc.v.detach()                                               # the scale's lighting input (the mean never reads it)
        mt, st = model.pixels(model.tsp.predict(bp, Pc.p, Pc.v, cells), vs, cells)   # G2: the mean by squared
        mr, sr = model.pixels(model.tsp.reconstruct(Pc.g, Pc.v, cells), vs, cells)   # error, the scale by the NLL at the
        y = pix.float() / 127.5 - 1                                                  # detached mean (Stirn et al. 2023)
        tsp, rec = (mt.float() - y).square().mean(), (mr.float() - y).square().mean()
        noise = M.pixel_nll(mt.detach(), st, pix).mean() + M.pixel_nll(mr.detach(), sr, pix).mean()
        tok, ramp = hid                                                  # the movement head (AGENT.md decision 6 item 8):
        d = t["position"][:, P + 1:] - t["position"][:, P:-1]            # frame t's scored-pass tokens, detached, and the
        hit = (d[:, :, None] == model.movement.codes).all(-1)            # command at t -> the sensed displacement into
        ok = t["valid"][:, P:-1] & t["valid"][:, P + 1:] & ~first[:, P + 1:] & hit.any(-1)   # t + 1, each frame weighted
        ce = F.cross_entropy(model.movement(tok[:, P:-1].detach()[ok], t["action"][:, P:-1][ok]).float(),   # by its
                             hit[ok].float().argmax(-1), reduction="none")                                  # physical ramp
        movement = (ce * ramp[:, P:-1][ok]).sum() / ramp[:, P:-1][ok].sum().clamp(min=1e-6)
        nf = ~first[:, P:] & t["valid"][:, P:]
        r = t["reward"][:, P:][nf]
        alive = (~t["terminated"][:, P:][nf]).float()
        end = lambda h: F.binary_cross_entropy_with_logits(model.outcome.cont_logit(h, r).float(), alive)
        h = model.outcome.features(b_pred_d[:, P:], emb_d)[nf]
        ha = model.outcome.features(b_pred_d, None)                      # the forecasts: before the frame's percept
        hf = ha[:, P:][nf]
        ahead = {1: -model.outcome.reward_logp(hf, r).mean()}            # Dreamer 4 MTP (Eq. 9): frame t's reward from the
        seg = first.long().cumsum(1)                                     # belief predicted before frame t - d + 1 (prefix
        for d in range(2, len(model.outcome.ahead) + 2):                 # rows: the cache, detached), only when no episode
            s = slice(P - d + 1, L - d + 1)                              # starts in [t - d + 1, t]
            ok = nf & (seg[:, P:] == seg[:, s]) & ~first[:, s] & t["valid"][:, s]
            ahead[d] = -model.outcome.ahead_logp(ha[:, s][ok], t["reward"][:, P:][ok], d).mean() if ok.any() else ha.sum() * 0
        terms = {"g1": g1, "tsp": tsp, "rec": rec, "reward": -model.outcome.reward_logp(h, r).mean(), "cont": end(h),
                 "cont_forecast": end(hf), **{f"reward_forecast_{d}": v for d, v in ahead.items()},   # each logged; the
                 "reward_forecast": ahead[1] + sum(v for d, v in ahead.items() if d > 1) / len(model.outcome.ahead),   # group
                 "movement": movement, "noise": noise}                   # takes distance 1 whole, the others as one term
    return {k: v.float() for k, v in terms.items()}, (*new_carry[:-1], carry[-1]), new_cache, new_record      # (what it may ask is made anew for each chunk)


@torch.no_grad()
def live(model, cfg, c, Pe, embs, rin, gen=None, other=None):
    """One world lived from its first moment, as in training. c: its fields [1, L]; Pe, embs: its percepts and their embeddings; rin: its spatial record as the denoiser reads it
    (on the host). gen: the noise of the denoiser's own passes, which write its values (None: no values). other: the finished store of another world, whose moments of the same age
    Mamba asks in place of its own. -> the belief predicted before each frame and Mamba's state after it [1, L, W], and the store."""
    place, P, dev, L = model.denoiser.place, cfg["data"]["context_prefix"], embs.device, embs.shape[1]
    j = torch.arange(-P, L, device=dev)
    t = {**{n: v[:, j.clamp(min=0)] for n, v in c.items() if n != "frames"}, "valid": j[None] >= 0}
    t["world"] = t["world"].masked_fill(~t["valid"], -1)
    st = place.store(1, P + L, dev, blank=P)
    x = model.belief.tokens(embs, *(c[k] for k in ("reward", "terminated", "action")))
    y = believed(model, st, x, model.belief.initial(1, dev), t, P, Pe, other=other)[0]
    before, after = F.pad(y[:, 1:-1:2], (0, 0, 1, 0)) * (~c["first"])[..., None], y[:, ::2]
    surprise = model.outcome.surprise(before, c["reward"], c["terminated"])
    for a in range(0, L, 64):
        s, cc = slice(a, min(a + 64, L)), {n: v[:, a:P + min(a + 64, L)] for n, v in t.items()}
        P_ = M.Percept(*(z[:, s] for z in (*Pe.parts(), Pe.fix)))
        if gen is None:
            place.file(st, P_, cc, P, after[:, s], surprise[:, s])
        else:
            run, i = place.run(st, P_, cc, P, after[:, s], surprise[:, s]), j[a:P + s.stop].clamp(min=0)
            M.place_context(model.denoiser, tuple(z[:, i] for z in Pe.parts()), cc["prev_action"], model.recall(before[:, i], rin[:, i.cpu()].to(dev)), cc["fixation"], cc["episode"],
                            cc["valid"], cc["position"], run, cfg, gen)
        st.t += s.stop - a
        if s.stop < L:
            settle(model, st, t, P + s.stop, before[:, s.stop])
    return before, after, st


def groups(terms: dict) -> dict:
    """G1 next percept; G2 grounding (TSP, fovea reconstruction); G3 consequences; G4 their forecasts
    before the frame. The scale network's term (noise) and the movement head's reach only their own weights: outside."""
    return {"G1": terms["g1"], "G2": terms["tsp"] + terms["rec"], "G3": terms["reward"] + terms["cont"],
            "G4": terms["reward_forecast"] + terms["cont_forecast"]}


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
    """The fixed held-out reading: the flow term of G1 (ramp-weighted x-space error) on the target
    frame of fixed windows at every finest-grid signal level (8 context frames at the context signal level), fixed noise
    draws, fixed fixations; beliefs, the spatial history and the store from the world's first moment, as in training (live),
    every window's frames reading the store at each level. Read on each corpus apart (`corpora`); `g1` is their mean by the
    streams' shares. Also a token diagnostic (never a gate): the effective rank of the periphery tokens."""
    corpora = [c for c in cfg["data"]["corpora"] if any(e.store == c["store"] for e in episodes)]
    out = {c["store"]: _read(model, cfg, [e for e in episodes if e.store == c["store"]], n_windows) for c in corpora}
    return {"g1": sum(c["share"] * out[c["store"]]["g1"] for c in corpora) / sum(c["share"] for c in corpora), "windows": next(iter(out.values()))["windows"],
            "corpora": out}


def _read(model: M.M0, cfg, episodes, n_windows) -> dict:
    """_monitor on one corpus's episodes."""
    m, sc = cfg["p1"]["monitor"], cfg["shortcut"]
    place = model.denoiser.place
    P, dev = cfg["data"]["context_prefix"], next(model.parameters()).device
    lengths = np.array([ep.T for ep in episodes])
    rng = np.random.default_rng(m["fixed_noise_seed"])
    picks = rng.choice(int(lengths.sum()), n_windows or m["windows"], replace=False)
    off = np.r_[0, np.cumsum(lengths)]
    ep_of = np.searchsorted(off, picks, side="right") - 1
    k = sc["k_max"]
    levels = torch.arange(k, device=dev)
    losses, toks = [], []
    for lives in D.worlds(episodes):
        if not np.isin(lives, ep_of).any():
            continue
        recs = [(i, 1, t, *D.fixation_prior(np.random.default_rng([m["fixed_fixation_seed"], int(i), t]), ()))
                for i in lives for t in range(episodes[i].T + 1)]
        L = len(recs)
        c = tensors(D.gather(episodes, [recs], cfg["memory"]["sensor"]), dev)
        with autocast(dev, cfg):
            parts, embs, rins, state = [], [], [], model.record.zero(1, dev)
            for a in range(0, L, 256):                                   # in pieces: a long world's frames and records
                s = slice(a, a + 256)                                    # exceed the 6 GB card; the denoiser's reads of the
                pe = model.perception(c["frames"][:, s], c["fixation"][:, s])   # record wait on the host
                ri, rs = model.record.scan(pe.p, c["first"][:, s], state)
                parts.append(pe.parts()), embs.append(model.belief.percept_embed(pe, rs)), rins.append(ri.bfloat16().cpu())
                state = rs[:, -1].clone()
            Pe, rin = M.Percept(*(torch.cat(z, 1) for z in zip(*parts)), c["fixation"]), torch.cat(rins, 1)
            toks.append(Pe.p[0, ::8].reshape(-1, Pe.p.shape[-1]).float())
            gc = torch.Generator(device=dev).manual_seed(m["fixed_noise_seed"] * 1_000_003 + int(lives[0]) * 4_099 + 4_098)
            b_pred, _, st = live(model, cfg, c, Pe, torch.cat(embs, 1), rin, gc)
            at = np.cumsum([0, *(episodes[i].T + 1 for i in lives)])       # each life's first frame
            for i, t in ((i, int(t)) for i in lives for t in picks[ep_of == i] - off[i] + 1):   # target: a life's frame t >= 1
                end = int(at[lives.index(i)]) + t
                sl = slice(max(0, end - P), end + 1)
                n = sl.stop - sl.start
                rep = lambda a: a[:, sl].expand(len(levels), *a[:, sl].shape[1:])
                g = torch.Generator(device=dev).manual_seed(m["fixed_noise_seed"] * 1_000_003 + int(i) * 4_099 + t)
                x0 = tuple(rep(a) for a in Pe.parts())
                noise = tuple(torch.randn(a.shape, device=dev, generator=g) for a in x0)
                sg = torch.full((len(levels), n), sc["context_signal"], device=dev, dtype=torch.long)
                sg[:, -1] = levels
                row = torch.arange(sl.start, sl.stop, device=dev).expand(len(levels), -1)
                run = M.PlaceRun(place, st, torch.zeros_like(row), row + P, *(rep(c[n]) for n in ("position", "world", "episode")), st.t)
                memory = tuple(z.expand(len(levels), *z.shape[1:]) for z in model.recall(b_pred[:, sl], rin[:, sl].to(dev)))
                l = M.shortcut_loss(model.denoiser, x0, rep(c["prev_action"]), memory, rep(c["fixation"]), rep(c["episode"]), rep(c["valid"]), rep(c["position"]), sc,
                                    torch.zeros(len(levels), dtype=torch.bool, device=dev), False,
                                    [(sg, torch.full_like(sg, k.bit_length() - 1))] * 2, noise, run)
                losses.append(l[:, -1].float().cpu())
    G1 = torch.stack(losses)                                             # [windows, levels]
    ev = torch.linalg.eigvalsh(torch.cov(torch.cat(toks).T)).clamp(min=0)
    return {"g1": float(G1.mean()), "g1_by_level": G1.mean(0).tolist(), "levels": (levels.float() / k).tolist(),
            "periphery_effective_rank": float(ev.sum() ** 2 / (ev ** 2).sum()), "windows": len(G1)}


def atomic_checkpoint(state, path):
    """A crash mid-save leaves the previous file whole (Codex, 12-05)."""
    partial = path.with_suffix(".pt.partial")
    with partial.open("wb") as f:
        torch.save(state, f)
        f.flush(), os.fsync(f.fileno())
    os.replace(partial, path)


def p1(cfg, world_seed, out_dir: Path, updates=None, steps=None, n_episodes=None, checkpoints=True, log_every=25, parent: Path | None = None):
    """AP1; with a parent (an AP1's last checkpoint), AW1: its training goes on where it stopped, at its final rate, and the motor watches."""
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda")
    torch.manual_seed(world_seed)
    split = D.load_split(cfg)
    eps = split["train"]
    if n_episodes:                                                       # each corpus's first episodes (smoke tests)
        eps = [e for c in cfg["data"]["corpora"] for e in [e for e in eps if e.store == c["store"]][:n_episodes]]
    single = [e for e in split["monitor"] if not e.world]
    provenance = {**run_provenance(cfg, parent is not None), "kernels": pin_kernels()}
    d, P, m = cfg["data"], cfg["data"]["context_prefix"], cfg["motor"]
    assert max(d["accumulate_at_64"], d["accumulate_at_256"]) <= d["streams"], "a microbatch without streams"
    streams = D.Streams(eps, d["streams"], P, seed=world_seed, sensor=cfg["memory"]["sensor"], corpora=d["corpora"], lessons=parent is not None)
    model = M.M0(cfg).to(dev)
    model.denoiser.checkpoint = cfg["p1"]["activation_checkpointing"]
    set_reward_values(model, split["train"])
    set_location(model, cfg)
    o = cfg["optimizer"]
    opt = torch.optim.AdamW(model.param_groups(), lr=o["lr"], betas=tuple(o["betas"]), eps=o["eps"])
    controller = Controller(model, cfg, out_dir, dev, world_seed)
    fields, W = model.denoiser.place.fields, cfg["belief"]["width"]
    st = {"frames": 0, "update": 0, "next_ckpt": 1, "from": 0}
    carry = model.belief.initial(d["streams"], dev)
    cache = torch.zeros(d["streams"], P + 1, W, device=dev)
    record = model.record.zero(d["streams"], dev)
    longest = max(sum(eps[i].T + 1 for i in w) for w in D.worlds(eps))
    place = model.denoiser.place.store(d["streams"], longest + P + (steps or max(d["chunk_steps"])), dev, blank=P)   # room for
                                                                         # the longest world, its context and a chunk
    model.belief.recollection.room = place.world.shape[1]                # (the eye's compiled pass needs a past of one size)
    latest, watcher = out_dir / "latest.pt", None if parent is None else Watcher(model, cfg, dev, world_seed)
    if latest.exists() or parent is not None:
        ck = torch.load(latest if latest.exists() else parent, weights_only=False, map_location=dev)
        if latest.exists():
            validate_resume(ck, cfg, world_seed, provenance)
        else:                                                            # AW1 begins: the parent's world, optimizer, games, memory and eye, with logs of its own
            validate_resume({**ck, "cfg": {**ck["cfg"], "motor": m}}, cfg, world_seed, run_provenance(cfg))
            assert ck["state"]["frames"] >= cfg["p1"]["frames"], "AW1 begins where an AP1 has ended"
            ck["state"] = {**ck["state"], "next_ckpt": 1, "from": ck["state"]["frames"]}
            ck["fixation_controller"].update(trace_rows=0, log_bytes=0)
        model.load_state_dict(ck["model"]), opt.load_state_dict(ck["opt"]), streams.load_state(ck["streams"])
        carry, cache, st, record = ck["carry"], ck["cache"], ck["state"], ck["record"]
        place.load(ck["place"])
        torch.set_rng_state(ck["rng"]["cpu"].cpu()), torch.cuda.set_rng_state(ck["rng"]["cuda"].cpu())
        controller.load_state(ck["fixation_controller"])
        if "motor" in ck:
            watcher.load_state(ck["motor"])
        del ck
        print(f"resumed at update {st['update']}, frames {st['frames']}", flush=True)
    recipe = cfg["p1"] if watcher is None else m
    total, every = st["from"] + recipe["frames"], recipe["frames"] * recipe["checkpoint_every_fraction"]
    trace = out_dir / "log.jsonl"                                        # rows after the checkpoint are written again
    rows = [r for r in map(json.loads, trace.read_text().splitlines()) if r["update"] <= st["update"]] if trace.exists() else []
    trace.write_text("".join(json.dumps(r) + "\n" for r in rows))
    done = {r["checkpoint"] for r in rows if "monitor" in r}
    log = trace.open("a")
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
              "cache": cache, "record": record, "place": place.state(P), "state": dict(st), "cfg": cfg, "world_seed": world_seed,
              "provenance": provenance, "rng": {"cpu": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state()},
              "fixation_controller": controller.state(), **({} if watcher is None else {"motor": watcher.state()})}
        return ck

    if checkpoints and not latest.exists():                              # a fresh run's recovery point, before any trace
        atomic_checkpoint(snapshot(), latest)                            # row: a restart before the first checkpoint
    t0, u0 = time.time(), st["update"]                                   # resumes (Codex's review, 20261211_ap1_review)
    while st["frames"] < total and (updates is None or st["update"] < updates):
        S = steps or (d["chunk_steps"][0] if st["frames"] < total / 2 or watcher else d["chunk_steps"][1])
        micro = m["accumulate"] if watcher else d["accumulate_at_64"] if S == d["chunk_steps"][0] else d["accumulate_at_256"]
        chunk = streams.next(S)
        place.room(S, P)
        fields.join(st["frames"])
        with torch.no_grad(), autocast(dev, cfg):
            settle(model, place, {k: torch.as_tensor(chunk[k][:, :P + 1], device=dev) for k in ("reward", "terminated", "first", "valid", "prev_action")}, P, cache[:, -1])
        controller.prepare(chunk, streams, carry, cache, record, st["frames"], st["update"], place)
        at_checkpoint = checkpoints and st["frames"] - st["from"] + int(chunk["valid"][:, P:].sum()) >= st["next_ckpt"] * every
        f = lr_factor(st["frames"], cfg)
        for g in opt.param_groups:
            g["lr"] = o["lr"] * g["lr_scale"] * f
        opt.zero_grad(set_to_none=True)
        rows_all = np.array_split(np.arange(d["streams"]), micro)
        boot = bootstrap_rows(cfg, world_seed, st["update"])
        logs, news = [], {}
        route_norms, fields.watching = None, True
        if watcher:
            watcher.begin(chunk, st["frames"] - st["from"] + S * d["streams"])
        if at_checkpoint:
            before = M.carry_rows(carry, [0]), cache[:1].clone()
            before_record, before_place = record[:1].clone(), place.lanes(slice(0, 1)).clone()
        for rows in rows_all:
            mine, aside = place.lanes(slice(rows[0], rows[-1] + 1)), None if watcher is None else []
            terms, carry_new, cache[rows], record[rows] = p1_losses(
                model, D.select(chunk, rows), M.carry_rows(carry, rows), cache[rows], cfg, boot[rows], st["update"], record[rows],
                mine, gaze_credit=controller.capture(rows), aside=aside)
            ((model.harmoniser(groups(terms)) + terms["noise"] + terms["movement"]) / micro).backward()
            M.carry_put(carry, rows, carry_new)
            logs.append({k: float(v.detach()) for k, v in terms.items()})
            if watcher:
                watcher.learn(aside[0], mine, rows)
        del terms, carry_new, mine, aside
        if watcher:
            news = watcher.step()
        fields.publish()
        place.t += S
        if at_checkpoint:
            route_norms = encoder_diagnostics(model, chunk, *before, cfg, boot, st["update"], before_record, before_place)
        gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), o["grad_clip"], error_if_nonfinite=True))
        observed = int(chunk["valid"][:, P:].sum())
        controller.learn(observed)
        opt.step()
        st["frames"] += observed
        st["update"] += 1
        if st["update"] % log_every == 0 or st["update"] == 1:
            rec = {"update": st["update"], "frames": st["frames"], "steps": S, "lr": o["lr"] * f, "grad_norm": gn,
                   "sigma": model.harmoniser.log_sigma.exp().tolist(),
                   **{k: float(np.mean([l[k] for l in logs])) for k in logs[0]}, **news,
                   "sec_per_update": (time.time() - t0) / (st["update"] - u0),
                   "peak_gib": torch.cuda.max_memory_allocated() / 2 ** 30}
            log.write(json.dumps(rec) + "\n"), log.flush()
            print(json.dumps(rec), flush=True)
            t0, u0 = time.time(), st["update"]
        if checkpoints and st["frames"] - st["from"] >= st["next_ckpt"] * every:
            tr = time.time()                                             # the eye's release, before the checkpoint holds it
            with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                controller.release(model, single, st["frames"])          # the eye's test: single lives, as world 1's
            log.write(json.dumps({"update": st["update"], "eye_release_seconds": time.time() - tr}) + "\n")
            log.flush(); t0, u0 = time.time(), st["update"]
            ck = snapshot()
            ck["state"]["next_ckpt"] += 1
            numbered, link = out_dir / f"ckpt_{st['next_ckpt']:02d}.pt", out_dir / "last.link"      # for reading: the weights and the eye
            eye = {k: v for k, v in ck["fixation_controller"].items() if k not in ("optimizer", "buffer", "anchor")}
            atomic_checkpoint({**{k: ck[k] for k in ("cfg", "world_seed", "state", "model", "provenance")}, "fixation_controller": eye, **({} if watcher is None else {"motor": {"motor": ck["motor"]["motor"]}})}, numbered)
            atomic_checkpoint(ck, latest)
            if st["frames"] >= total:                                    # the last one is `latest` itself, from which a run goes on
                link.unlink(missing_ok=True), os.link(latest, link), os.replace(link, numbered)
            del ck
            mon = monitor(model, cfg, split["monitor"])
            log.write(json.dumps({"update": st["update"], "frames": st["frames"], "checkpoint": st["next_ckpt"],
                                  "monitor": mon, "encoder_grad_norms": route_norms}) + "\n"), log.flush()
            print("monitor", json.dumps(mon), flush=True)
            st["next_ckpt"] += 1
    return model


def main():
    a = argparse.ArgumentParser()
    a.add_argument("phase", choices=["p1", "aw1"])
    a.add_argument("seed", type=int)
    a.add_argument("--updates", type=int)
    a.add_argument("--steps", type=int)
    a.add_argument("--episodes", type=int)
    a.add_argument("--out")
    a.add_argument("--no-checkpoints", action="store_true")
    args = a.parse_args()
    cfg = load_cfg()
    base = ROOT / cfg["p1"]["out_dir"]
    out = Path(args.out) if args.out else base / f"{args.phase}_world{args.seed}"
    parent = None if args.phase == "p1" else base / f"p1_world{args.seed}/latest.pt"
    p1(cfg, args.seed, out, args.updates, args.steps, args.episodes, not args.no_checkpoints, parent=parent)


if __name__ == "__main__":
    main()
