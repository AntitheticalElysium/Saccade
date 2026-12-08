"""AP1-P4's record law (PLAN.md 1), installed over saccade/ for this arm. The denoiser reads its own spatial record,
written with every frame at noise amplitude c (record.denoiser_noise, 1/16): x + c (eps - x).
- Training: eps is the student's own draw for that frame (Codex's bounded write, 20261206_steering_decision: the
  capped residual of the shared diffusion draw; every signal level is <= 7/8, so the cap always binds).
- Dreams: eps is the committed context draw's (Dreamer 4's past corruption at tau_ctx), so the record reads
  x + c / (1 - s_ctx) (drawn - x).
- Mamba keeps the clean record. v2's shortcut loss is otherwise unchanged: its levels and noise are drawn here in its
  own order and passed in, so c = 0 is v2 exactly."""
import numpy as np
import torch

from saccade import data as D, model as M, train as TR

ORIGINAL = {"p1_losses": TR.p1_losses, "shortcut_loss": M.shortcut_loss, "initial_record": TR.initial_record,
            "run_provenance": TR.run_provenance, "monitor": TR._monitor}
CHUNK = {}                                                               # the microbatch p1_losses is computing


def capped(x, eps, c):
    """The record's periphery and glimpse inputs at noise amplitude c."""
    return tuple(a + c * (n - a) for a, n in zip(x[:2], eps[:2]))


def initial(model, streams, prefix, device):
    """The carried state at a stream's start: the clean record (Mamba) and the capped one (the denoiser)."""
    return {"raw": model.record.zero(streams, device), "capped": model.record.zero(streams, device)}


def shortcut_loss(den, x0, prev_action, memory, fix, episode, valid, sc, bootstrap, start, levels=None, noise=None,
                  place=None):
    """In p1_losses: the student's levels and noise drawn as M.shortcut_loss draws them, the capped record scanned over
    this chunk with that noise from the carried state (its state before the next chunk's prefix kept), and the loss
    with the denoiser reading it. Elsewhere (the monitor, evaluators): M.shortcut_loss as called."""
    if not CHUNK:
        return ORIGINAL["shortcut_loss"](den, x0, prev_action, memory, fix, episode, valid, sc, bootstrap, start, levels,
                                         noise, place)
    assert levels is None and noise is None and place is None, "p1_losses draws through here; no place memory"
    k, (B, L) = sc["k_max"], x0[0].shape[:2]
    levels = [M.shortcut_levels((B, L), k, bootstrap, x0[0].device) for _ in range(2)]
    noise = tuple(torch.randn_like(t) for t in x0)
    with torch.no_grad():                                                # the record has no parameters
        reads, after = CHUNK["model"].record.scan(CHUNK["model"].record.input(*capped(x0, noise, CHUNK["cap"]), fix),
                                                  CHUNK["first"], CHUNK["carried"])
    CHUNK["next"] = after[:, L - CHUNK["prefix"] - 1]
    return ORIGINAL["shortcut_loss"](den, x0, prev_action, (memory[0], reads), fix, episode, valid, sc, bootstrap,
                                     start, levels, noise)


def p1_losses(model, chunk, carry, cache, targets, cfg, bootstrap=None, update=None, forecast_windows=None, record=None,
              gaze=None, place=None, gaze_credit=None):
    """saccade's p1_losses on the clean record (Mamba), its G1 through shortcut_loss above; the carried dict back."""
    assert gaze is None and place is None and gaze_credit is None, "uniform looks, no place memory (as v2)"
    CHUNK.update(model=model, carried=record["capped"], prefix=cfg["data"]["context_prefix"],
                 cap=cfg["record"]["denoiser_noise"], first=torch.as_tensor(chunk["first"], device=record["raw"].device))
    try:
        out = ORIGINAL["p1_losses"](model, chunk, carry, cache, targets, cfg, bootstrap, update, forecast_windows,
                                    record["raw"])
        return (*out[:3], {"raw": out[3], "capped": CHUNK["next"]})
    finally:
        CHUNK.clear()


def install(sources):
    """This arm's functions in place of saccade's for the run; `sources` (this arm's files) join the run's identity."""
    M.shortcut_loss, TR.p1_losses, TR.initial_record, TR._monitor = shortcut_loss, p1_losses, initial, monitor

    def provenance(cfg):
        out = ORIGINAL["run_provenance"](cfg)
        out["source_sha256"].update({p: TR.file_sha256(TR.ROOT / p) for p in sources})
        return out

    TR.run_provenance = provenance


@torch.no_grad()
def monitor(model, cfg, episodes, n_windows=None):
    """TR._monitor (the fixed held-out G1 flow term: same windows, fixations, levels and noise) with the denoiser reading
    the capped record: each episode's frames written at amplitude c with one fixed draw per episode (its own seed,
    independent of the windows' draws, so c = 0 is TR._monitor exactly). Mamba reads the clean record. No place memory."""
    m, e = cfg["p1"]["monitor"], cfg["edm"]
    assert model.denoiser.place is None and model.record is not None
    c_rec = cfg["record"]["denoiser_noise"]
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
        parts, pes = [], []
        for a in range(0, ep.T + 1, 512):
            g = D.gather(episodes, [recs[0][a:a + 512]])
            with TR.autocast(dev, cfg):
                pes.append(model.perception(torch.as_tensor(g.pop("frames")).to(dev), torch.as_tensor(g["fixation"], device=dev)).parts())
            parts.append(g)
        c = TR.tensors({k_: np.concatenate([g[k_] for g in parts], 1) for k_ in parts[0]}, dev)
        with TR.autocast(dev, cfg):
            Pe = M.Percept(*(torch.cat(z_, 1) for z_ in zip(*pes)), c["fixation"])
            toks.append(Pe.p[0, ::8].reshape(-1, Pe.p.shape[-1]).float())
            gen = torch.Generator(device=dev).manual_seed(m["fixed_noise_seed"] * 1_000_003 + int(i) * 4_099 + 4_097)
            eps = tuple(torch.randn(z.shape, device=dev, generator=gen).to(z.dtype) for z in Pe.parts()[:2])
            start = torch.zeros(Pe.p.shape[:2], dtype=torch.bool, device=dev)
            start[:, 0] = True
            xr, xc = model.record.input(Pe.p, Pe.g, Pe.fix), model.record.input(*capped(Pe.parts(), eps, c_rec), Pe.fix)
            raw, cap, embs, rin = model.record.zero(1, dev), model.record.zero(1, dev), [], {}
            need = {u for t in (picks[ep_of == i] - off[i] + 1).tolist() for u in range(max(0, t - P), t + 1)}
            for a in range(0, ep.T + 1, 256):
                _, rs = model.record.scan(xr[:, a:a + 256], start[:, a:a + 256], raw)
                ri, cs = model.record.scan(xc[:, a:a + 256], start[:, a:a + 256], cap)
                embs.append(model.belief.percept_embed(M.Percept(*(z[:, a:a + 256] for z in Pe.parts()), Pe.fix[:, a:a + 256]), rs))
                ri = ri.cpu()
                rin.update({u: ri[:, u - a].clone() for u in need if a <= u < a + 256})
                raw, cap = rs[:, -1], cs[:, -1]
            x = model.belief.tokens(torch.cat(embs, 1), c["reward"], c["terminated"], c["action"])
            y, _ = model.belief(x, model.belief.initial(1, dev))
            b_pred = torch.cat([torch.zeros_like(y[:, :1]), y[:, 1::2][:, :-1]], 1)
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
                rw = torch.stack([rin[u] for u in range(sl.start, sl.stop)], 1).to(dev).expand(len(levels), -1, -1, -1)
                l = ORIGINAL["shortcut_loss"](model.denoiser, x0, rep(c["prev_action"]), (model.belief.memory(rep(b_pred)), rw),
                                              rep(c["fixation"]), rep(c["episode"]), rep(c["valid"]), e["shortcut"],
                                              torch.zeros(len(levels), dtype=torch.bool, device=dev), False, lv, noise)
                losses.append(l[:, -1].float().cpu())
    L = torch.stack(losses)                                              # [windows, levels]
    tok = torch.cat(toks)
    ev = torch.linalg.eigvalsh(torch.cov(tok.T)).clamp(min=0)
    return {"g1": float(L.mean()), "g1_by_level": L.mean(0).tolist(),
            "levels": (levels.float() / k).tolist(),
            "periphery_effective_rank": float(ev.sum() ** 2 / (ev ** 2).sum()), "windows": len(L)}
