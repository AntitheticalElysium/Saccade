"""The motion model's Classic parity check (PLAN, "Amended 11-25 (later)"). The general model (learned prototypes,
location.Motion) against the tested categorical head (Codex, `20261125_dream_motion`, retrained here by Codex's own
recipe as the reference) and the 11-24 mixture, on real inputs and in the matched dream replay on the frozen stage B
checkpoint. The reference head, the measures and the replay protocol are Codex's (probes.tar.gz), adapted to four arms.

    MAMBA_DETERMINISTIC=1 LOC_DEVICE=cuda JAX_PLATFORMS=cpu PYTHONPATH=$PWD .venv/bin/python -m \
        artifacts.experiments.20261124_learned_location.motion_parity [real|dream|summary|all]
"""
from collections import defaultdict
from contextlib import contextmanager
import dataclasses, importlib, json, sys

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

W = importlib.import_module("artifacts.experiments.20261124_learned_location.world")
L, DEV, HERE, RUN = W.LOC, W.DEV, W.HERE, W.LOC.RUN
OUT = HERE / "motion_parity.json"
ARMS = ("mdn", "categorical", "prototypes", "oracle")
H, DRAWS, EPISODES = 16, 4, 24


class SupportedMotion(nn.Module):
    """Codex's reference: a categorical over the exact displacements seen per command (Classic-only by construction)."""

    def __init__(self, atoms, allowed):
        super().__init__()
        self.register_buffer("atoms", atoms)
        self.register_buffer("allowed", allowed)
        self.net = nn.Sequential(nn.Linear(L.NCELL * 16 + 8 + 17, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(),
                                 nn.Linear(256, len(atoms)))

    def forward(self, p, v, a):
        return self.net(torch.cat((p.flatten(1).float(), v.float(), F.one_hot(a, 17).float()), -1)).masked_fill(~self.allowed[a], -torch.inf)

    def target(self, d):
        m = (d[:, None] == self.atoms).all(-1)
        return m.long().argmax(-1), m.any(-1)


def batches(rows):
    return tuple(torch.cat(xs).to(DEV) for xs in zip(*[(e["p"][:-1], e["v"][:-1], e["prev_action"][1:].long(), L.sensed(e)[1:]) for e in rows]))


def train_reference(data):
    """Codex's recipe, unchanged: seed 918, 8 epochs, the epoch with the lowest validation loss on commands with more
    than one observed outcome."""
    torch.manual_seed(918)
    fit, val = batches(data[:170]), batches(data[170:200])
    atoms = torch.unique(fit[3], dim=0)
    allowed = torch.stack([((fit[2][:, None] == a) & (fit[3][:, None] == atoms).all(-1)).any(0) for a in range(17)])
    model = SupportedMotion(atoms, allowed).to(DEV)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    best, state = float("inf"), None
    for epoch in range(8):
        for ix in torch.randperm(len(fit[0]), device=DEV).split(512):
            p, v, a, d = (x[ix] for x in fit)
            loss = F.cross_entropy(model(p, v, a), model.target(d)[0])
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.); opt.step()
        with torch.no_grad():
            p, v, a, d = val
            var = allowed[a].sum(-1) > 1
            nll = F.cross_entropy(model(p[var], v[var], a[var]), model.target(d[var])[0]).item()
        if nll < best:
            best, state = nll, {k: x.clone() for k, x in model.state_dict().items()}
    model.load_state_dict(state)
    return model.eval().requires_grad_(False)


def categorical(p, u):
    return (u[..., None] > p.cumsum(-1)).sum(-1).clamp_max(p.shape[-1] - 1)


def mix_draw(out, u, z):
    lp, mu, ls = out
    ix = categorical(lp.exp(), u)
    row = torch.arange(len(ix), device=DEV)
    return mu[row, ix] + ls[row, ix].exp() * z


def models():
    parts = L.load()                                                     # the recalibrated ninth stage A (11-24 mixture)
    data = L.train_data()
    if (RUN / "motion_v10.pt").exists():
        st = torch.load(RUN / "motion_v10.pt", map_location=DEV, weights_only=False)
        proto = L.motion_of(st["motion"]); proto.load_state_dict(st["motion"]); proto.eval().requires_grad_(False)
        stats = st["stats"]
    else:
        proto, stats = L.motion_restarts(data[:170], data[170:200])
        torch.save({"motion": proto.state_dict(), "stats": stats}, RUN / "motion_v10.pt")
    if (RUN / "motion_categorical_ref.pt").exists():
        st = torch.load(RUN / "motion_categorical_ref.pt", map_location=DEV, weights_only=False)
        ref = SupportedMotion(st["atoms"], st["allowed"]).to(DEV); ref.load_state_dict(st); ref.eval().requires_grad_(False)
    else:
        ref = train_reference(data)
        torch.save(ref.state_dict(), RUN / "motion_categorical_ref.pt")
    return parts, proto, stats, ref


def real(parts, proto, stats, ref):
    """Codex's real-input measures on the 120 DEV panel episodes: one-step right (movement commands, blocked ones) and
    the position within tolerance after 16 steps (overlapping windows), sampled and most likely."""
    panel = torch.load(L.LM.DATA / "tokens_panel.pt", map_location="cpu", weights_only=False)
    gen = torch.Generator(device=DEV).manual_seed(1332)
    acc = defaultdict(list)
    inp = []
    for e in panel:
        p, v, a, d = batches([e])
        with torch.no_grad():
            lg = ref(p, v, a)
            draws = {"mdn_sample": parts["motion"].sample(p, v, a, gen), "mdn_mode": parts["motion"].mode(p, v, a)[0],
                     "categorical_sample": ref.atoms[torch.multinomial(lg.softmax(-1), 1, generator=gen)[:, 0]],
                     "categorical_mode": ref.atoms[lg.argmax(-1)],
                     "prototypes_sample": proto.sample(p, v, a, gen), "prototypes_mode": proto.mode(p, v, a)[0]}
        mov = ref.allowed[a].sum(-1) > 1
        inp.append(torch.stack([mov.float(), (d.abs().sum(-1) > 0).float()], -1).cpu())
        for k, x in draws.items():
            dif = x - d
            w = torch.cat((torch.zeros_like(dif[:1]), dif.cumsum(0)), 0)
            acc[k].append(((dif.abs().amax(-1)).cpu(), ((w[16:] - w[:-16]).abs().amax(-1)).cpu()))
    I = torch.cat(inp)
    mov, moved = I[:, 0].bool(), I[:, 1].bool()
    out = {"transitions": len(I), "movement": int(mov.sum()), "blocked": int((mov & ~moved).sum()), "arms": {}}
    for k, xs in acc.items():
        er, vr = torch.cat([x[0] for x in xs]), torch.cat([x[1] for x in xs])
        out["arms"][k] = {"one_step_move": float((er[mov] < L.WIDTH).float().mean()), "one_step_blocked": float((er[mov & ~moved] < L.WIDTH).float().mean()),
                          "one_step_moved": float((er[mov & moved] < L.WIDTH).float().mean()), "pose16": float((vr < L.WIDTH).float().mean()),
                          "median16": float(vr.median())}
    out["prototypes"] = proto.protos.cpu().tolist()
    with torch.no_grad():
        p, v, a, d = batches(panel[:20])
        lp, mu, ls = proto(p, v, a)
    out["prototypes_offset_max"] = float((mu - proto.protos).abs().max())
    out["prototypes_spread_median"] = float(ls.exp().median())
    out["motion_stage_a"] = stats
    return out


@contextmanager
def shared_noise(gen, B):
    """The same rendering noise for draw k in every arm (Codex)."""
    randn = torch.randn

    def paired(shape, *a, **k):
        if k.get("generator") is gen and shape[0] == B:
            z = randn((DRAWS, *shape[1:]), *a, **k)
            return z.repeat((len(ARMS),) + (1,) * (z.ndim - 1))
        return randn(shape, *a, **k)
    torch.randn = paired
    try:
        yield
    finally:
        torch.randn = randn


@torch.no_grad()
def roll(model, cfg, parts, proto, ref, labels, readers, pin, tokens, pos, source, lane, t, snapshot, features, e, hook=None):
    """One start, every arm, Codex's replay (`saccade_dream_probe.roll`), four arms. hook(...) sees each step's views
    before the move (the blocked-move diagnosis)."""
    m, s, den = W.M, W.S, model.denoiser
    B, P = len(ARMS) * DRAWS, cfg["data"]["context_prefix"]
    expand = lambda x: x.expand(B, *x.shape[1:]).clone()
    dims = [tuple(tokens[k].shape[1:]) for k in ("p", "g", "v")]
    perp = m.Percept(*(tokens[k][:t + 1].to(DEV).float()[None] for k in ("p", "g", "v")), tokens["fix"][:t + 1].to(DEV)[None])
    with W.TR.autocast(DEV, cfg):
        reads, _, last = s.history(model, perp.p)
        y, c = model.belief(model.belief.tokens(s.embed(model, perp, reads), tokens["reward"][:t + 1].to(DEV)[None],
                            tokens["terminated"][:t + 1].to(DEV)[None], tokens["action"][:t + 1].to(DEV)[None]), model.belief.initial(1, DEV))
    carry = tuple(type(z)(*(expand(getattr(z, f.name)) for f in dataclasses.fields(z))) for z in c)
    bp, rs, rm = expand(y[:, -1].float()), expand(last), expand(last)
    rin = s.window(model, pin, [(lane, t)], P - 1)
    img = torch.Generator(device=DEV).manual_seed(20261125 + 7919 * int(e) + t)
    mot = torch.Generator(device=DEV).manual_seed(20261128 + 7919 * int(e) + t)
    rew = torch.Generator(device=DEV).manual_seed(20261130 + 7919 * int(e) + t)
    cache = den.new_cache()
    at = lambda key, dt: tokens[key][t + dt][None].to(DEV)
    with shared_noise(img, B), W.TR.autocast(DEV, cfg):
        for dt in range(1 - P, 1):
            den.place_input = expand(features[t + dt][None].to(DEV).float())[:, None]
            if hasattr(den, "mem_motion"):                               # the real prefix: its sensed motion
                den.motion_input = expand(torch.as_tensor(pos[t + dt] - pos[t + dt - 1], dtype=torch.float32, device=DEV)[None])[:, None]
            cache = m.context_pass(den, tuple(expand(at(k, dt)).float()[:, None] for k in ("p", "g", "v")), expand(at("prev_action", dt))[:, None],
                                   s.cond(model.belief.memory(expand(at("bp", dt)).float())[:, None], expand(rin[:, P - 1 + dt])[:, None]),
                                   expand(at("fix", dt))[:, None], cache, cfg, img)
    mem = W.DreamMemory(parts, source, lane, snapshot, t, H, B, True)
    pose = expand(snapshot["TH"][t][None]); pose0 = pose.clone()
    last_p, last_v = expand(at("p", 0)).float(), expand(at("v", 0)).float()
    offsets = np.stack((W.LM.KR.numpy(), W.LM.KC.numpy()), -1)
    seen = {}
    for k in range(t + 1):
        for cell, off in enumerate(offsets):
            cl = labels[k][cell // 9, cell % 9]
            if cl >= 0:
                seen[tuple(pos[k] + off)] = (k, cl)
    rec, sl = [], {a: slice(i * DRAWS, (i + 1) * DRAWS) for i, a in enumerate(ARMS)}
    f_last, b_last = None, None                                          # the previous step's read and belief (diagnosis)
    for j in range(1, H + 1):
        cmd = int(tokens["action"][t + j - 1])
        a = torch.full((B,), cmd, device=DEV, dtype=torch.long)
        u = torch.rand(DRAWS, device=DEV, generator=mot)
        z = torch.randn((DRAWS, 2), device=DEV, generator=mot)
        target = torch.as_tensor(pos[t + j] - pos[t + j - 1], dtype=torch.float32, device=DEV)
        step = torch.zeros(B, 2, device=DEV)
        q = sl["mdn"]; step[q] = mix_draw(parts["motion"](last_p[q], last_v[q], a[q]), u, z)
        q = sl["categorical"]; step[q] = ref.atoms[categorical(ref(last_p[q], last_v[q], a[q]).softmax(-1), u)]
        q = sl["prototypes"]; step[q] = mix_draw(proto(last_p[q], last_v[q], a[q]), u, z)
        step[sl["oracle"]] = target
        if hook is not None:
            hook(e=int(e), t=t, j=j, cmd=cmd, target=target, last_p=last_p, last_v=last_v, real_p=at("p", j - 1).float(),
                 real_v=at("v", j - 1).float(), sl=sl, bp=b_last, f_prev=f_last)
        pose += parts["code"].step(step)
        f, _ = mem.read(mem.n.clone(), pose)
        f_last = f
        fix = expand(at("fix", j))
        with shared_noise(img, B), W.TR.autocast(DEV, cfg):
            memc = s.cond(model.belief.memory(bp)[:, None], rs[:, None])
            den.place_input = f[:, None]
            if hasattr(den, "mem_motion"):                               # the dream: the committed (sampled) motion
                den.motion_input = step[:, None]
            out = tuple(x[:, 0].float() for x in m.sample(den, dims, a[:, None], memc, fix[:, None], cache, cfg, img))
            reads0, _, _ = s.history(model, out[0], state=rm)
            feat = model.outcome.features(bp, s.embed(model, m.Percept(*out, fix), reads0)).float()
            ur = torch.rand(DRAWS, device=DEV, generator=rew).repeat(len(ARMS)); ud = torch.rand(DRAWS, device=DEV, generator=rew).repeat(len(ARMS))
            reward = model.outcome.bin_value[categorical(model.outcome.bin_logp(feat).exp(), ur)]
            done = ud > torch.sigmoid(model.outcome.cont_logit(feat, reward).float())
            reads1, _, nrm = s.history(model, out[0], state=rm)
            emb = s.embed(model, m.Percept(*out, fix), reads1)
            nxt = torch.full((B,), int(tokens["action"][t + j]) if j < H else 0, device=DEV, dtype=torch.long)
            yy, carry = model.belief(model.belief.tokens(emb[:, None], reward[:, None], done[:, None], nxt[:, None]), carry)
            cache = m.context_pass(den, tuple(x[:, None] for x in out), a[:, None], memc, fix[:, None], cache, cfg, img)
        bp, rs, rm = yy[:, 1].float(), nrm, nrm
        b_last = yy[:, 0].float()                                        # the belief after the dreamed frame (S2's reader's input)
        mem.write_dream(pose, out[0], out[2], out[1], fix)
        last_p, last_v = out[0], out[2]
        render = W.B_.terrain(readers, out[0][:, None], out[2][:, None])[:, 0].reshape(B, -1)
        es = (step - target).abs().amax(-1)
        ep = (parts["code"].dec(pose - pose0) - torch.as_tensor(pos[t + j] - pos[t], device=DEV)).abs().amax(-1)
        prev = {tuple(pos[t + j - 1] + x) for x in offsets}
        stable = labels[t + j].reshape(-1)
        gt = [seen.get(tuple(pos[t + j] + x)) for x in offsets]
        keep = np.array([i for i, g in enumerate(gt) if g is not None and tuple(pos[t + j] + offsets[i]) not in prev
                         and g[1] == stable[i] and t + j - g[0] <= 16], dtype=int)
        for name in ARMS:
            q = sl[name]
            rec.append(dict(e=int(e), t=t, h=j, a=cmd, moved=bool(target.abs().sum()), arm=name, short_cells=int(len(keep) * DRAWS),
                            short_correct=int((render[q][:, keep] == stable[keep]).sum()) if len(keep) else 0,
                            exact_steps=int((es[q] < L.WIDTH).sum()), exact_poses=int((ep[q] < L.WIDTH).sum())))
    return rec


def dream(parts, proto, ref, hook=None, rows_out="motion_parity_dream_rows.json"):
    model, cfg, parts_w = W.load_world(2000)
    readers = W.S2.load_readers(model, cfg)
    labels = dict(np.load(W.S.LABELS / "s0_dev_labels.npz"))
    so = np.r_[0, np.cumsum(labels["ep_T"] + 1)]
    full = np.flatnonzero(labels["ep_eps"] < 0.99)[:120]
    ids = full[np.linspace(0, len(full) - 1, EPISODES, dtype=int)]
    tokens = W.S.encode(model, W.S2.sublabels(labels, ids), cfg)
    P = cfg["data"]["context_prefix"]
    rng = np.random.default_rng(20261125)
    cases = {}
    for ep in ids:                                                       # Codex's starts, drawn in the same order
        possible = np.arange(P + 8, int(labels["ep_T"][ep]) - H)
        cases[int(ep)] = sorted(rng.choice(possible, min(2, len(possible)), replace=False).tolist())
    rows = []
    for i in range(0, len(ids), 8):
        grp, ens = ids[i:i + 8], tokens[i:i + 8]
        ed = [W.episode_dict(labels, so, e, en) for e, en in zip(grp, ens)]
        snap = [set(cases[int(e)]) for e in grp]
        want = [{t + dt for t in ss for dt in range(1 - P, 1)} for ss in snap]
        mem, cap = W.capture(parts_w, ed, "full", None, want=want, snap=snap)
        for b, (e, en) in enumerate(zip(grp, ens)):
            terr = W.PM.real_terrain(readers, en)
            for t in cases[int(e)]:
                rows += roll(model, cfg, parts_w, proto, ref, terr, readers, ens, en, ed[b]["pos"], mem, b, t, cap[b]["snap"][t], cap[b]["feat"], e,
                             hook=hook(readers) if hook is not None else None)
        print("episodes", min(i + 8, len(ids)), flush=True)
    (HERE / rows_out).write_text(json.dumps(rows) + "\n")
    return rows


def summary(rows):
    """Codex's summary: per arm, and paired episode-bootstrap intervals of each arm against the categorical reference."""
    by = defaultdict(list)
    for r in rows:
        by[r["arm"]].append(r)
    ratio = lambda xs, k: sum(r[k] for r in xs) / max(len(xs) * DRAWS, 1)
    tab = {}
    for arm, rr in by.items():
        move = [r for r in rr if 1 <= r["a"] <= 4]
        n = sum(r["short_cells"] for r in rr)
        tab[arm] = {"move_step": ratio(move, "exact_steps"), "blocked_step": ratio([r for r in move if not r["moved"]], "exact_steps"),
                    "pose16": ratio([r for r in rr if r["h"] == 16], "exact_poses"), "short_agree": sum(r["short_correct"] for r in rr) / n, "short_cells": n}
    eps = sorted({r["e"] for r in rows})
    picks = np.random.default_rng(420).integers(len(eps), size=(3000, len(eps)))
    w = {}
    for arm, rr in by.items():
        be = defaultdict(list)
        for r in rr:
            be[r["e"]].append(r)
        w[arm] = np.array([[sum(x["exact_poses"] for x in be[e] if x["h"] == 16), sum(1 for x in be[e] if x["h"] == 16) * DRAWS,
                            sum(x["short_correct"] for x in be[e]), sum(x["short_cells"] for x in be[e])] for e in eps])
    deltas = {}
    for arm in w:
        if arm == "categorical":
            continue
        a, b = w[arm][picks].sum(1), w["categorical"][picks].sum(1)
        v = a[:, ::2] / a[:, 1::2] - b[:, ::2] / b[:, 1::2]
        deltas[arm] = {"pose16_ci": np.quantile(v[:, 0], [.025, .975]).tolist(), "short_ci": np.quantile(v[:, 1], [.025, .975]).tolist()}
    return {"arms": tab, "minus_categorical": deltas}


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    res = json.loads(OUT.read_text()) if OUT.exists() else {}
    parts, proto, stats, ref = models()
    if what in ("real", "all"):
        res["real"] = real(parts, proto, stats, ref)
        print(json.dumps(res["real"], default=float), flush=True)
    if what in ("dream", "all"):
        res["dream"] = summary(dream(parts, proto, ref))
        print(json.dumps(res["dream"], default=float), flush=True)
    if what == "summary":
        res["dream"] = summary(json.loads((HERE / "motion_parity_dream_rows.json").read_text()))
    OUT.write_text(json.dumps(res, indent=1, default=float) + "\n")
