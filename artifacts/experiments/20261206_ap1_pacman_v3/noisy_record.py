"""AP1-P v3's history contract (PLAN.md section 1), installed over saccade/ for this arm: the denoiser's spatial record
reads the same noisy history frames its temporal attention reads (Diffusion Forcing, 2407.01392 section 3, Alg. 1);
Mamba keeps the raw record. One student pass; the bootstrap teachers read its temporal keys / values as their history
(Dreamer 4 Eq. 7 per frame), and a chunk's prefix frames keep exactly the noisy inputs and levels drawn for them in
the previous chunk."""
import numpy as np
import torch
from torch.utils.checkpoint import checkpoint

from saccade import data as D, model as M, train as TR

PARTS = ("periphery", "glimpse", "lighting")
LEVELS = ("signal_physical", "step_physical", "signal_glimpse", "step_glimpse")
ORIGINAL = {"p1_losses": TR.p1_losses, "shortcut_loss": M.shortcut_loss, "load_split": D.load_split,
            "initial_record": TR.initial_record, "run_provenance": TR.run_provenance, "monitor": TR._monitor}
CHUNK = {}                                                               # the microbatch p1_losses is computing


def initial(model, streams, prefix, device):
    """The carried state at a stream's start: the raw record (Mamba), the noisy record (the denoiser), the last
    `prefix` frames' noisy inputs and level codes (the padding before a stream's first frame: never valid)."""
    out = {"raw": model.record.zero(streams, device), "noisy": model.record.zero(streams, device)}
    for name, shape, proj in zip(PARTS, ((M.N,), (M.G,), ()), model.denoiser.inp):
        out[name] = torch.zeros(streams, prefix, *shape, proj.in_features, device=device)
    out.update({name: torch.zeros(streams, prefix, dtype=torch.long, device=device) for name in LEVELS})
    return out


def draw(x0, carried, prefix, k, bootstrap):
    """This chunk's shortcut levels ((signal, step) per group) and noisy inputs per part: fresh draws for its new frames
    (as M.shortcut_loss draws them), the carried ones for its prefix frames."""
    B, L = x0[0].shape[:2]
    fresh = [M.shortcut_levels((B, L), k, bootstrap, x0[0].device) for _ in range(2)]
    levels = [tuple(torch.cat([carried[name], f[:, prefix:]], 1) for name, f in zip(names, group))
              for group, names in zip(fresh, (LEVELS[:2], LEVELS[2:]))]
    tau = [s.float() / k for s in M._parts(tuple(l[0] for l in levels))]
    zt = tuple(torch.cat([carried[name].float(), ((1 - M._bcast(t, x)) * torch.randn_like(x) + M._bcast(t, x) * x)[:, prefix:].float()], 1)
               for name, x, t in zip(PARTS, x0, tau))
    return levels, zt


def forward(den, x, code, prev_action, memory, fix, episode, valid, bank):
    """M.Denoiser.forward, also keeping each temporal layer's keys / values (detached) in `bank`."""
    tok, ang = den.embed(x, memory, fix)
    c = den.conds(code, prev_action)
    win, ang_t = den._window(tok.shape[1], episode, valid, tok.device)
    for blk in den.blocks:
        a = (ang_t.expand(tok.shape[0], -1, -1), win, None, den.phys) if blk.temporal else (ang, None, None, den.phys)
        if den.checkpoint and den.training:
            tok, kv = checkpoint(lambda z, b=blk, a=a: b(z, c, *a), tok, use_reentrant=False)
        else:
            tok, kv = blk(tok, c, *a)
        if blk.temporal:
            bank.append(tuple(t.detach() for t in kv))
    return den.head(tok, c)


def query(den, x, code, prev_action, memory, fix, episode, valid, bank):
    """Every frame denoised at its own input and code, its temporal window reading `bank` for the earlier frames and
    its own keys / values for itself (the block's ctx route, as Denoiser.estimate)."""
    tok, ang = den.embed(x, memory, fix)
    c = den.conds(code, prev_action)
    win, ang_t = den._window(tok.shape[1], episode, valid, tok.device)
    history = iter(bank)
    for blk in den.blocks:
        a = (ang_t.expand(tok.shape[0], -1, -1), win, None, den.phys) if blk.temporal else (ang, None, None, den.phys)
        tok = blk(tok, c, *a, ctx=next(history) if blk.temporal else None)[0]
    return den.head(tok, c)


def one_pass_loss(den, x0, prev_action, memory, fix, episode, valid, sc, bootstrap, start, levels, zt):
    """M.shortcut_loss on given levels and noisy inputs, with one student pass whose temporal keys / values the two
    teacher passes read as the fixed history (only the distilled frame moves). Everything else as M.shortcut_loss."""
    k = sc["k_max"]
    tau = [s.float() / k for s in M._parts(tuple(l[0] for l in levels))]
    code = lambda s_, e_: tuple(M.shortcut_code(a, b, k) for a, b in zip(s_, e_))
    w = [sc["ramp"][0] * t + sc["ramp"][1] for t in tau]
    bank = []
    out = forward(den, zt, code(*zip(*levels)), prev_action, memory, fix, episode, valid, bank)
    per_frame = lambda terms: sum(e.flatten(2).sum(-1) for e in terms) / sum(t[0, 0].numel() for t in x0)
    flow = per_frame([M._bcast(wt, x) * (o.float() - x) ** 2 for o, x, wt in zip(out, x0, w)])
    loss = torch.where(bootstrap[:, None], torch.zeros_like(flow), flow)
    if start and bootstrap.any():
        r = bootstrap
        sub = lambda a: a[r]
        zr, tr, wr = tuple(sub(z).float() for z in zt), [sub(t) for t in tau], [sub(t) for t in w]
        e_max = k.bit_length() - 1                                       # a carried prefix frame may sit on the finest
        fine = [sub(l[1]) == e_max for l in levels]                      # step (its row was a flow row before): no
        half = [(sub(l[0]), torch.where(f, sub(l[1]), sub(l[1]) + 1)) for l, f in zip(levels, fine)]   # teacher step
        plus = [(torch.where(f, s_, s_ + k // 2 ** e_), e_) for (s_, e_), f in zip(half, fine)]          # (masked)
        mem = tuple(sub(m).detach() for m in memory)
        args = (sub(prev_action), mem, sub(fix), sub(episode), sub(valid), [tuple(sub(t) for t in kv) for kv in bank])
        with torch.no_grad():
            h1 = query(den, tuple(z.to(t.dtype) for z, t in zip(zr, zt)), code(*zip(*half)), *args)
            b1 = tuple((h.float() - z) / M._bcast(1 - t, z) for h, z, t in zip(h1, zr, tr))
            dh = M._parts(tuple(torch.where(f, 0., 2.0 ** -(l[1].float())) for l, f in zip(half, fine)))   # d / 2 per part
            z1 = tuple(z + b * M._bcast(d, z) for z, b, d in zip(zr, b1, dh))
            h2 = query(den, tuple(z.to(t.dtype) for z, t in zip(z1, zt)), code(*zip(*plus)), *args)
            b2 = tuple((h.float() - z) / M._bcast(1 - t - d, z) for h, z, t, d in zip(h2, z1, tr, dh))
            target = tuple((a + b) / 2 for a, b in zip(b1, b2))
        vhat = tuple((sub(o).float() - z) / M._bcast(1 - t, z) for o, z, t in zip(out, zr, tr))
        boot = per_frame([M._bcast(wt * (1 - t) ** 2, z) * (v - g) ** 2 for v, g, z, t, wt in zip(vhat, target, zr, tr, wr)])
        loss = loss.index_put((r.nonzero()[:, 0],), boot)
    return loss


def shortcut_loss(den, x0, prev_action, memory, fix, episode, valid, sc, bootstrap, start, levels=None, noise=None,
                  place=None):
    """In p1_losses: this chunk's noisy inputs (the carried prefix), the noisy record scanned over them for the denoiser
    (memory's raw record read replaced; Mamba has already read the raw one), the carry for the next chunk."""
    assert place is None and levels is None and noise is None, "v3 has no place memory; p1_losses draws its own levels"
    model, carried, prefix, first = CHUNK["model"], CHUNK["carried"], CHUNK["prefix"], CHUNK["first"]
    levels, zt = draw(x0, carried, prefix, sc["k_max"], bootstrap)
    with torch.no_grad():                                                 # the record has no parameters; its read is
        reads, after = model.record.scan(model.record.input(zt[0], zt[1], fix), first, carried["noisy"])   # the denoiser's
    L = first.shape[1]
    CHUNK["next"] = {"noisy": after[:, L - prefix - 1], **{n: z[:, L - prefix:] for n, z in zip(PARTS, zt)},
                     **{n: v[:, L - prefix:] for n, v in zip(LEVELS, (*levels[0], *levels[1]))}}
    return one_pass_loss(den, x0, prev_action, (memory[0], reads), fix, episode, valid, sc, bootstrap, start, levels, zt)


def p1_losses(model, chunk, carry, cache, targets, cfg, bootstrap=None, update=None, forecast_windows=None, record=None,
              gaze=None, place=None, gaze_credit=None):
    """saccade's p1_losses over the raw record (Mamba), its G1 through shortcut_loss above; the carried dict back."""
    assert gaze is None and place is None and gaze_credit is None
    CHUNK.clear()
    CHUNK.update(model=model, carried=record, prefix=cfg["data"]["context_prefix"],
                 first=torch.as_tensor(chunk["first"], device=record["raw"].device))
    out = ORIGINAL["p1_losses"](model, chunk, carry, cache, targets, cfg, bootstrap, update, forecast_windows, record["raw"])
    return (*out[:3], {"raw": out[3], **CHUNK.pop("next")})


def load_split(cfg):
    """saccade's split with data.branches' store appended to TRAIN: the native list repeated `repeat_native` times and
    the branch list `repeat_branches` times (Codex's mix, 20261205_pacman_v3_data/HANDOFF.md; PLAN.md 2). The monitor,
    DEV and FINAL stay native."""
    split = ORIGINAL["load_split"](cfg)
    b = cfg["data"].get("branches")
    if not b:
        return split
    extra = ORIGINAL["load_split"]({"data": {"corpus": b["corpus"], "monitor_fraction": 0}})
    assert extra["train"] and not extra["dev"] and not extra["final"] and not extra["monitor"], "TRAIN roots only"
    split["train"] = split["train"] * b["repeat_native"] + extra["train"] * b["repeat_branches"]
    return split


def shares(cfg):
    """The branch episodes' share of processed observations, and of those after their factual prefix."""
    native, b = ORIGINAL["load_split"](cfg)["train"], cfg["data"]["branches"]
    extra = ORIGINAL["load_split"]({"data": {"corpus": b["corpus"], "monitor_fraction": 0}})["train"]
    n, e = b["repeat_native"] * sum(x.T + 1 for x in native), b["repeat_branches"] * sum(x.T + 1 for x in extra)
    suffix = b["repeat_branches"] * sum(x.T + 1 - b["prefix"] for x in extra)
    return {"branch_observations": e / (n + e), "branch_suffix_observations": suffix / (n + e)}


def install(sources):
    """This arm's functions in place of saccade's for the run; `sources` (this arm's files) join the run's identity."""
    M.shortcut_loss, TR.p1_losses, D.load_split, TR._monitor = shortcut_loss, p1_losses, load_split, monitor
    TR.initial_record = initial

    def provenance(cfg):
        out = ORIGINAL["run_provenance"](cfg)
        out["source_sha256"].update({p: TR.file_sha256(TR.ROOT / p) for p in sources})
        if cfg["data"].get("branches"):
            out["branches_manifest_sha256"] = TR.file_sha256(TR.ROOT / cfg["data"]["branches"]["corpus"] / "manifest.json")
        return out

    TR.run_provenance = provenance


@torch.no_grad()
def monitor(model, cfg, episodes, n_windows=None):
    """TR._monitor (the fixed held-out G1 flow term; same windows, fixations, levels and target noise) under v3's
    contract: every frame of an episode drawn once at the context signal level with fixed noise, as a dream commits it;
    the denoiser's record scans those draws and each window's history frames are the same draws; Mamba reads the raw
    record. v3 has no place memory."""
    m, e = cfg["p1"]["monitor"], cfg["edm"]
    assert model.denoiser.place is None and model.record is not None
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
            drawn = M.context_noise(Pe.parts(), e["shortcut"]["context_signal"] / k, gen)
            start = torch.zeros(Pe.p.shape[:2], dtype=torch.bool, device=dev)
            start[:, 0] = True
            xr, xn = model.record.input(Pe.p, Pe.g, Pe.fix), model.record.input(drawn[0], drawn[1], Pe.fix)
            raw, noisy, embs, rin = model.record.zero(1, dev), model.record.zero(1, dev), [], {}
            need = {u for t in (picks[ep_of == i] - off[i] + 1).tolist() for u in range(max(0, t - P), t + 1)}
            for a in range(0, ep.T + 1, 256):
                _, rs = model.record.scan(xr[:, a:a + 256], start[:, a:a + 256], raw)
                ri, ns = model.record.scan(xn[:, a:a + 256], start[:, a:a + 256], noisy)
                embs.append(model.belief.percept_embed(M.Percept(*(z[:, a:a + 256] for z in Pe.parts()), Pe.fix[:, a:a + 256]), rs))
                ri = ri.cpu()
                rin.update({u: ri[:, u - a].clone() for u in need if a <= u < a + 256})
                raw, noisy = rs[:, -1], ns[:, -1]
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
                zt = tuple(torch.cat([rep(h)[:, :-1].float(), ((1 - M._bcast(sg.float() / k, x)) * z + M._bcast(sg.float() / k, x) * x)[:, -1:].float()], 1)
                           for h, x, z in zip(drawn, x0, noise))
                rw = torch.stack([rin[u] for u in range(sl.start, sl.stop)], 1).to(dev).expand(len(levels), -1, -1, -1)
                l = one_pass_loss(model.denoiser, x0, rep(c["prev_action"]), (model.belief.memory(rep(b_pred)), rw),
                                  rep(c["fixation"]), rep(c["episode"]), rep(c["valid"]), e["shortcut"],
                                  torch.zeros(len(levels), dtype=torch.bool, device=dev), False, lv, zt)
                losses.append(l[:, -1].float().cpu())
    L = torch.stack(losses)                                              # [windows, levels]
    tok = torch.cat(toks)
    ev = torch.linalg.eigvalsh(torch.cov(tok.T)).clamp(min=0)
    return {"g1": float(L.mean()), "g1_by_level": L.mean(0).tolist(),
            "levels": (levels.float() / k).tolist(),
            "periphery_effective_rank": float(ev.sum() ** 2 / (ev ** 2).sum()), "windows": len(L)}
