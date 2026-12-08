"""AP1-P4's fine-tune (PLAN.md), installed over saccade/ for this arm. Three pieces:
1. v4's record law (20261206_ap1_pacman_v4/capped_record.py, unchanged): the denoiser reads its own record, written
   x + c (eps - x) with the student's own draw; Mamba keeps the clean record.
2. Soft CAER in G1 (20261206_steering_culprit/pilot.py arm `caer`, the form with Pac-Man evidence; CAER 2608.30897
   sec. 2.2-2.3).
   - Per periphery cell, the norm of the x-prediction change when the action is removed (prev_action -1, the
     model's zero action embedding), at tau_S 0.5 with one shared draw and no gradient.
   - Normalised to mean 1 per stream; 0.9 rho + 0.1 on kept streams; 10% of streams drop the action (weight 1, the
     null branch trained).
   - On flow and bootstrap terms alike, as the pilot.
3. saccade's AP1 predictive eye (predictive_eye.py, gaze_rollout.py, gaze_credit.py) on v4's record law:
   - the eye's eight-block read takes the denoiser's capped record, written with its own context draw
     (x + c / (1 - s_ctx) (drawn - x), the dream law: 20261206_ap1_pacman_v4/session.py);
   - Mamba keeps the clean record;
   - the credit's denoiser passes read the training pass's capped reads.
   Plus the checkpoint evaluator `evaluate` that gates each publication (the trainer's evaluate_eye callback)."""
import importlib
import json

import numpy as np
import torch

from saccade import chooser as C, data as D, gaze_rollout as GR, model as M, predictive_eye as PE, train as TR
from saccade.gaze_credit import Credit

CR = importlib.import_module("artifacts.experiments.20261206_ap1_pacman_v4.capped_record")
ORIGINAL = {"p1_losses": CR.ORIGINAL["p1_losses"], "shortcut_loss": CR.ORIGINAL["shortcut_loss"],
            "initial_record": CR.ORIGINAL["initial_record"], "run_provenance": CR.ORIGINAL["run_provenance"],
            "rollout": GR.Rollout.__call__}
CHUNK = {}                                                               # the microbatch p1_losses is computing
EYE = {}                                                                 # the run's eye controller (the trainer builds it)


def weighted_loss(den, x0, prev_action, memory, fix, episode, valid, sc, bootstrap, start, levels, noise, cellw):
    """M.shortcut_loss on given levels and noise, the periphery's per-cell squared error weighted by cellw [B, T, 81, 1]
    in the flow and bootstrap terms (pilot.py's copy). cellw None: M.shortcut_loss itself."""
    if cellw is None:
        return ORIGINAL["shortcut_loss"](den, x0, prev_action, memory, fix, episode, valid, sc, bootstrap, start, levels, noise)
    k = sc["k_max"]
    tau = [s.float() / k for s in M._parts(tuple(l[0] for l in levels))]
    code = lambda s_, e_: tuple(M.shortcut_code(a, b, k) for a, b in zip(s_, e_))
    zt = tuple((1 - M._bcast(t, x)) * n + M._bcast(t, x) * x for x, n, t in zip(x0, noise, tau))
    w = [sc["ramp"][0] * t + sc["ramp"][1] for t in tau]
    scale = [cellw, 1.0, 1.0]
    out = den(zt, code(*zip(*levels)), prev_action, memory, fix, episode, valid)
    per_frame = lambda terms: sum(e.flatten(2).sum(-1) for e in terms) / sum(t[0, 0].numel() for t in x0)
    flow = per_frame([M._bcast(wt, x) * (o.float() - x) ** 2 * s for o, x, wt, s in zip(out, x0, w, scale)])
    loss = torch.where(bootstrap[:, None], torch.zeros_like(flow), flow)
    if start and bootstrap.any():
        r = bootstrap
        sub = lambda a: a[r]
        zr, tr, wr = tuple(sub(z).float() for z in zt), [sub(t) for t in tau], [sub(t) for t in w]
        half = [(sub(l[0]), sub(l[1]) + 1) for l in levels]
        plus = [(s_ + k // 2 ** e_, e_) for s_, e_ in half]
        mem = tuple(sub(m).detach() for m in memory)
        args = (sub(prev_action), mem, sub(fix), sub(episode), sub(valid))
        with torch.no_grad():
            h1 = den(tuple(z.to(t.dtype) for z, t in zip(zr, zt)), code(*zip(*half)), *args)
            b1 = tuple((h.float() - z) / M._bcast(1 - t, z) for h, z, t in zip(h1, zr, tr))
            dh = M._parts(tuple(2.0 ** -(l[1].float()) for l in half))
            z1 = tuple(z + b * M._bcast(d, z) for z, b, d in zip(zr, b1, dh))
            h2 = den(tuple(z.to(t.dtype) for z, t in zip(z1, zt)), code(*zip(*plus)), *args)
            b2 = tuple((h.float() - z) / M._bcast(1 - t - d, z) for h, z, t, d in zip(h2, z1, tr, dh))
            target = tuple((a + b) / 2 for a, b in zip(b1, b2))
        vhat = tuple((sub(o).float() - z) / M._bcast(1 - t, z) for o, z, t in zip(out, zr, tr))
        sb = [sub(cellw), 1.0, 1.0]
        boot = per_frame([M._bcast(wt * (1 - t) ** 2, z) * (v - g) ** 2 * s for v, g, z, t, wt, s in zip(vhat, target, zr, tr, wr, sb)])
        loss = loss.index_put((r.nonzero()[:, 0],), boot)
    return loss


@torch.no_grad()
def caer_weights(den, x0, prev_action, memory, fix, episode, valid, k, caer):
    """CAER's per-cell weights [B, T, 81, 1] and the dropped streams [B] (the pilot's soft form)."""
    B = x0[0].shape[0]
    zs = tuple(caer["tau_s"] * torch.randn_like(x) + (1 - caer["tau_s"]) * x for x in x0)   # one shared draw
    cs = torch.full_like(prev_action, M.shortcut_code(round(k * (1 - caer["tau_s"])), k.bit_length() - 1, k))
    with_a = den(zs, cs, prev_action, memory, fix, episode, valid)[0].float()
    without = den(zs, cs, torch.full_like(prev_action, -1), memory, fix, episode, valid)[0].float()
    S = (with_a - without).norm(dim=-1)                                  # [B, T, 81]
    rho = S / S.mean((1, 2), keepdim=True).clamp(min=1e-6)
    dropped = torch.rand(B, device=S.device) < caer["dropout"]
    kept = (1 - caer["floor"]) * rho + caer["floor"]
    return torch.where(dropped[:, None, None], torch.ones_like(rho), kept)[..., None], dropped


def shortcut_loss(den, x0, prev_action, memory, fix, episode, valid, sc, bootstrap, start, levels=None, noise=None,
                  place=None):
    """In p1_losses: the student's levels and noise drawn as M.shortcut_loss draws them, v4's capped record scanned
    with that noise (its reads kept for the eye's credit), then CAER's weights and the weighted loss. Elsewhere (the
    monitor, evaluators): M.shortcut_loss as called."""
    if not CHUNK:
        return ORIGINAL["shortcut_loss"](den, x0, prev_action, memory, fix, episode, valid, sc, bootstrap, start, levels,
                                         noise, place)
    assert levels is None and noise is None and place is None, "p1_losses draws through here; no place memory"
    k, (B, L) = sc["k_max"], x0[0].shape[:2]
    levels = [M.shortcut_levels((B, L), k, bootstrap, x0[0].device) for _ in range(2)]
    noise = tuple(torch.randn_like(t) for t in x0)
    model = CHUNK["model"]
    with torch.no_grad():
        reads, after = model.record.scan(model.record.input(*CR.capped(x0, noise, CHUNK["cap"]), fix), CHUNK["first"],
                                         CHUNK["carried"])
    CHUNK["next"], CHUNK["reads"] = after[:, L - CHUNK["prefix"] - 1], reads
    memory = (memory[0], reads)
    cellw = None
    if CHUNK["caer"] is not None:
        cellw, dropped = caer_weights(den, x0, prev_action, memory, fix, episode, valid, k, CHUNK["caer"])
        prev_action = torch.where(dropped[:, None], torch.full_like(prev_action, -1), prev_action)
    return weighted_loss(den, x0, prev_action, memory, fix, episode, valid, sc, bootstrap, start, levels, noise, cellw)


def p1_losses(model, chunk, carry, cache, targets, cfg, bootstrap=None, update=None, forecast_windows=None, record=None,
              gaze=None, place=None, gaze_credit=None, caer=True):
    """saccade's p1_losses on the clean record (Mamba), its G1 through shortcut_loss above; the eye's credit staged with
    the capped reads; the carried dict back. caer False: v4's loss (the evaluator)."""
    assert gaze is None and place is None, "the predictive eye, no chooser forecast or place memory"
    CHUNK.update(model=model, carried=record["capped"], prefix=cfg["data"]["context_prefix"],
                 cap=cfg["record"]["denoiser_noise"], caer=cfg["caer"] if caer else None,
                 first=torch.as_tensor(chunk["first"], device=record["raw"].device))
    stage = None if gaze_credit is None else \
        (lambda x0, pa, memory, fix, run: gaze_credit(x0, pa, (memory[0], CHUNK["reads"]), fix, run))
    try:
        out = ORIGINAL["p1_losses"](model, chunk, carry, cache, targets, cfg, bootstrap, update, forecast_windows,
                                    record["raw"], gaze_credit=stage)
        return (*out[:3], {"raw": out[3], "capped": CHUNK["next"]})
    finally:
        CHUNK.clear()


@torch.no_grad()
def rollout_call(self, data, pre, carry, belief, record, uniform, context, seed, audit):
    """Rollout.__call__ with v4's record law: the eye's physical read takes the denoiser's capped record, written with the
    context draw it already makes (x + c / (1 - s_ctx) (drawn - x)); Mamba's state takes the clean record. Everything
    else is saccade's."""
    den = self.model.denoiser
    with torch.autocast("cuda", torch.bfloat16, enabled=self.autocast):
        p, v = self.model.perception.periphery(data["frames"])
    tau = context / den.k_max
    code = torch.full_like(data["prev_action"], M.shortcut_code(context, den.k_max.bit_length() - 1, den.k_max))
    gen = torch.Generator(device=self.device).manual_seed(seed)
    pc = p * tau + (1 - tau) * torch.randn(p.shape, device=self.device, generator=gen)
    vc = v * tau + (1 - tau) * torch.randn(v.shape, device=self.device, generator=gen)
    g0 = (1 - tau) * torch.randn((*p.shape[:2], M.G, den.inp[1].in_features), device=self.device, generator=gen)
    scale = self.cap / (1 - tau)
    raw, capped = record["raw"], record["capped"]
    pred = belief[:, pre]
    selected, probability = [], []
    for left in range(0, p.shape[1], self.tile):
        right = min(left + self.tile, p.shape[1])
        s = slice(left, right)
        with torch.autocast("cuda", torch.bfloat16, enabled=self.autocast):
            _, rst = self.model.record.scan(self.model.record.input(p[:, s]), data["first"][:, s], raw)
            rin, cst = self.model.record.scan(self.model.record.input(p[:, s] + scale * (pc[:, s] - p[:, s])),
                                              data["first"][:, s], capped)
            raw, capped = rst[:, -1].clone(), cst[:, -1].clone()
            base = GR.physical_base(den, pc[:, s], vc[:, s], rin, code[:, s], data["prev_action"][:, s])
            base = tuple(z.transpose(0, 1).contiguous().unsqueeze(2) for z in base)
        for t in range(max(pre, left), right):
            prev = audit.before(t, carry, pred)
            sl = lambda q: q[:, t:t + 1].contiguous()
            current = rst[:, t - left:t - left + 1].contiguous()
            args = (data["frames"][:, t].contiguous(), sl(p), sl(v), current, pred, data["first"][:, t].contiguous(),
                    data["valid"][:, t].contiguous(), *(sl(data[k]) for k in ("reward", "terminated", "action")),
                    uniform[:, t - pre].contiguous())
            look, pr, pred, carry, feat = self.step(args, carry, tuple(z[t - left] for z in base))
            audit.after(t, prev, feat, (sl(pc), sl(g0), sl(vc)), current)
            selected.append(look.clone())
            probability.append(pr.gather(1, look[:, None]).squeeze(1))
        del rin, rst, cst, base
    return torch.stack(selected, 1), torch.stack(probability, 1)


EVAL = dict(streams=16, chunks=16, steps=64, sites=16, seed=20261207)


@torch.no_grad()
def evaluate(model, controller, episodes):
    """The trainer's evaluate_eye: held-out evidence for exactly the current candidate (predictive_eye.publish's contract).
    - Data: the monitor's games, read by fixed-seed streams with uniform looks, as training reads them. Each
      evaluation uses the same streams, sites and draws.
    - Labels: sites chosen by select_sites (half regular, half inverse reward frequency). Every one of the 49 looks
      is credited exactly as training credits it: the same rollout, G1 pass on v4's law (without CAER) and Credit.
    - Score: the candidate's look distribution against uniform. Expected next-reward and future-visual log-score
      gains per site, with 95% lower bounds by bootstrap over games.
      - visual_lower: over all sites;
      - rare_reward_lower: over sites whose next reward is not in the zero-reward bin (Codex's "changed reward" role,
        20261206_pacman_eye_cpu/measure.py; his "uncommon" role, the top reward decile, would leave far fewer sites)."""
    cfg, dev = controller.cfg, controller.device
    P, n = cfg["data"]["context_prefix"], EVAL["streams"]
    streams = D.Streams(episodes, n, P, seed=EVAL["seed"], targets_offsets=D.frame_offsets(episodes))
    carry, cache = model.belief.initial(n, dev), torch.zeros(n, P + 1, cfg["belief"]["width"], device=dev)
    record = initial(model, n, P, dev)
    mixture = controller.mixture.clone()
    controller.mixture.fill_(0.)                                         # uniform acquisition: common histories
    gains, rare, games = [], [], []
    try:
        for c in range(EVAL["chunks"]):
            chunk = streams.next(EVAL["steps"])
            sites = PE.select_sites(chunk, model, P, EVAL["sites"], np.random.default_rng([EVAL["seed"], c]))
            credit = Credit(chunk, sites, EVAL["seed"] * 1_000_003 + 17 * c, dev, alternatives=len(C.CENTRES))
            prior = chunk["fixation"][:, P:]
            ix = (prior[..., 0] - 1) * 7 + (prior[..., 1] - 1)
            data = {k: torch.as_tensor(chunk[k], device=dev) for k in ("frames", "prev_action", "first", "valid",
                                                                        "reward", "terminated", "action")}
            u = (torch.as_tensor(ix, device=dev, dtype=torch.float64) + .5) / len(C.CENTRES)
            choice, _ = controller.rollout(data, P, carry, cache, record, u, cfg["edm"]["shortcut"]["context_signal"],
                                           EVAL["seed"] + 7 * c, credit)
            assert np.array_equal(choice.cpu().numpy(), ix), "the evaluation's looks left the uniform tape"
            for rows in np.array_split(np.arange(n), cfg["data"]["accumulate_at_64"]):   # the trainer's microbatches
                out = p1_losses(model, D.select(chunk, rows), M.carry_rows(carry, rows), cache[rows], None, cfg,
                                np.zeros(len(rows), bool), 10 ** 9, None, {k: v[rows] for k, v in record.items()},
                                gaze_credit=lambda x0, pa, mem, fix, run, rows=rows: credit.stage(rows, x0, pa, mem, fix, run),
                                caer=False)
                M.carry_put(carry, rows, out[1])
                cache[rows] = out[2]
                for name, value in out[3].items():
                    record[name][rows] = value
                del out
            labelled = credit.score(model, cfg)
            if labelled is None:
                continue
            q, y = (z.to(dev).float() for z in labelled)                # [s, 49, F], [s, 49, 2] (reward, visual)
            p = GR.probabilities(controller.candidate, q, controller.mean, controller.std, controller.temp,
                                 torch.ones((), device=dev))
            gains.append((((p - 1 / p.shape[1])[..., None]) * y).sum(1).cpu())
            order = sorted(range(len(sites)), key=lambda i: (sites[i, 1], sites[i, 0]))   # Credit.score's site order
            s_ = sites[order]
            r = torch.as_tensor(chunk["reward"][s_[:, 0], s_[:, 1] + 1], device=model.outcome.bin_value.device)
            rare.append((model.outcome.bin_of(r) != model.outcome.bin_of(torch.zeros_like(r))).cpu())
            games.append(torch.as_tensor(chunk["episode"][s_[:, 0], s_[:, 1]]))
    finally:
        controller.mixture.copy_(mixture)
    g, rare, games = torch.cat(gains).numpy(), torch.cat(rare).numpy(), torch.cat(games).numpy()
    rng = np.random.default_rng(EVAL["seed"])
    ids = np.unique(games)
    draws = [np.concatenate([np.flatnonzero(games == i) for i in rng.choice(ids, len(ids))]) for _ in range(2000)]
    low = lambda x, mask: float(np.quantile([x[d][mask[d]].mean() for d in draws if mask[d].any()], .025))
    out = {"version": controller.version, "rung": controller.rung, "sites": len(g), "rare_sites": int(rare.sum()),
           "games": len(ids), "visual_gain": float(g[:, 1].mean()), "rare_reward_gain": float(g[rare, 0].mean()),
           "reward_gain": float(g[:, 0].mean()), "visual_lower": low(g[:, 1], np.ones(len(g), bool)),
           "rare_reward_lower": low(g[:, 0], rare)}
    with (controller.trace.parent / "eye_evaluations.jsonl").open("a") as f:
        f.write(json.dumps(out) + "\n")
    print("eye evaluation", json.dumps(out), flush=True)
    return {"visual_lower": out["visual_lower"], "rare_reward_lower": out["rare_reward_lower"]}


def initial(model, streams, prefix, device):
    return CR.initial(model, streams, prefix, device)


def install(sources, cap):
    """This arm's functions in place of saccade's for the run; `sources` (this arm's files and v4's record law) join the
    run's identity. The monitor is v4's (the capped record's law)."""
    M.shortcut_loss, TR.p1_losses, TR.initial_record, TR._monitor = shortcut_loss, p1_losses, initial, CR.monitor
    GR.Rollout.__call__, GR.Rollout.cap = rollout_call, cap
    init = PE.Controller.__init__

    def remember(self, *args, **kwargs):                                 # the learning-rate gate reads its state
        init(self, *args, **kwargs)
        EYE["controller"] = self
    PE.Controller.__init__ = remember

    def provenance(cfg):
        out = ORIGINAL["run_provenance"](cfg)
        out["source_sha256"].update({p: TR.file_sha256(TR.ROOT / p) for p in sources})
        return out

    TR.run_provenance = provenance
