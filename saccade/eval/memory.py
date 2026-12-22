"""What the experience store gives in worlds of several lives, and the movement head (design/TEST_SPEC.md, S1: the memory).

DEV worlds of the persistent corpus, uniform looks, real history from each world's start.
1. Mamba's read (`belief`): the forecasts of reward (1 and 2-8 frames ahead) and continuation with the read intact, cut to the
   present life, with another world's earlier lives in their place, and removed. By life, on changed rewards, and in worlds
   where each law is changed or standard. Only the read differs: the addresses and values come before it.
2. The denoiser's read (`world`): one-step error of each world cell's coarse token (mean over the finest grid's signal levels,
   the same noise in every arm) with the store intact, cut to the present life, and empty. By what memory could know: a place
   never seen, seen in this life or only in an earlier one, unchanged or changed since; and on frames of a sleep onset.
3. The movement head (`movement`), on the context pass's tokens as in life: how surely it tells a step that works from one that
   doesn't, beside each command's own frequency.
Intervals: whole worlds resampled (gates.estimate). Labels only sort the frames.
Usage (project venv, GPU): python -m saccade.eval.memory CHECKPOINT OUT_JSON [WORLDS]
"""
import json, sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from saccade import data as D, model as M, train as TR
from saccade.eval import gates as G

DEV = torch.device("cuda")
STORE = "artifacts/craftax_persistent_v1"
ARMS = ("intact", "life", "other", "none")
KINDS = ("never seen", "this life, unchanged", "this life, changed", "earlier life, unchanged", "earlier life, changed")
TARGETS = 24                                                             # denoised frames per world, beside its sleep onsets


def labels(eps):
    """One world's evaluation labels, its lives in order (one shard holds the whole world)."""
    with np.load(TR.ROOT / STORE / f"labels/batch-{eps[0].shard:06d}.npz") as z:
        first = np.r_[0, np.cumsum(z["ep_T"] + 1)]
        rows = np.concatenate([np.arange(first[e.slot], first[e.slot + 1]) for e in eps])
        laws = dict(zip(z["laws"].tolist(), z["ep_laws"][eps[0].slot].tolist()))
        return {k: z[f"s_{k}"][rows] for k in ("view", "pos", "sleep")}, laws


def known(view, pos, life, lag=8):
    """Per frame and view cell: KINDS' index, from the last sighting at least `lag` frames back (the denoiser's window and the
    prefix before it apart)."""
    off = np.stack(np.divmod(np.arange(63), 9), 1) - (3, 4)
    seen, block, out = np.full((80, 80), -1), np.zeros((80, 80), int), np.zeros((len(pos), 63), int)
    for t in range(len(pos)):
        if t >= lag:
            r, c = (pos[t - lag] + off + 8).T
            seen[r, c], block[r, c] = t - lag, view[t - lag].ravel()
        r, c = (pos[t] + off + 8).T
        u = seen[r, c]
        changed = block[r, c] != view[t].ravel()
        out[t] = np.where(u < 0, 0, 1 + changed + 2 * (life[np.maximum(u, 0)] != life[t]))
    return out


def tables(model, w):
    """The association's table per frame from everything readable, and from the present life alone."""
    a, keep = model.belief.association, {}
    scan = a.scan

    def both(c, k, v, first, fresh):
        keep["all"], keep["life"] = scan(c, k, v, first, fresh)[0], scan(c, k, v, first, first)[0]
        return keep["all"], scan(c, k, v, first, fresh)[1]
    a.scan = both
    try:
        believe(model, w)
    finally:
        a.scan = scan
    return keep["all"].cpu(), keep["life"].cpu()


def believe(model, w, table=None):
    a = model.belief.association
    scan = a.scan
    if table is not None:
        a.scan = lambda c, k, v, first, fresh: (table.to(DEV), scan(c, k, v, first, fresh)[1])
    try:
        y, _ = model.belief(w["x"], model.belief.initial(1, DEV), w["seq"], fresh=w["fresh"])
    finally:
        a.scan = scan
    return torch.cat([torch.zeros_like(y[:, :1]), y[:, 1::2][:, :-1]], 1) * (~w["c"]["first"])[..., None]


def encode(model, cfg, episodes):
    rng = np.random.default_rng([cfg["p1"]["monitor"]["fixed_fixation_seed"], episodes[0].shard, episodes[0].slot])
    recs = [(i, 1, t, *D.fixation_prior(rng, ())) for i, e in enumerate(episodes) for t in range(e.T + 1)]
    c = TR.tensors(D.gather(episodes, [recs], cfg["memory"]["sensor"]), DEV)
    parts, embs, reads, state = [], [], [], model.record.zero(1, DEV)
    for a in range(0, len(recs), 256):
        s = slice(a, a + 256)
        P = model.perception(c["frames"][:, s], c["fixation"][:, s])
        before, after = model.record.scan(P.p, c["first"][:, s], state)
        state = after[:, -1].clone()
        parts.append(P.parts()), embs.append(model.belief.percept_embed(P, after)), reads.append(before.bfloat16().cpu())
    x = model.belief.tokens(torch.cat(embs, 1), c["reward"], c["terminated"], c["action"])
    return dict(c=c, P=M.Percept(*(torch.cat(z, 1) for z in zip(*parts)), c["fixation"]), record=torch.cat(reads, 1), x=x,
                seq=c["first"].long().cumsum(1).repeat_interleave(2, 1), fresh=torch.arange(len(recs), device=DEV)[None] == 0)


def forecast(model, bp, c):
    """-log P per frame: reward 1 ahead, mean of 2-8 ahead (NaN where a life starts in between), continuation 1 ahead."""
    o, r = model.outcome, c["reward"]
    h = o.features(bp, None)
    life = c["episode"][0]
    ahead = []
    for d in range(2, len(o.ahead) + 2):
        lp = torch.full_like(r[0], float("nan"))
        ok = life[d - 1:] == life[:-(d - 1)]
        lp[d - 1:] = torch.where(ok, -o.ahead_logp(h[:, :-(d - 1)], r[:, d - 1:], d)[0].float(), float("nan"))
        ahead.append(lp)
    cont = o.cont_logit(h, r).float()
    return {"reward": -o.reward_logp(h, r)[0].float().cpu(), "reward 2-8 ahead": torch.stack(ahead).mean(0).cpu(),
            "continuation": -F.logsigmoid(torch.where(c["terminated"], -cont, cont))[0].cpu()}


def world_reads(model, cfg, w, bp, targets):
    """The store written over the world in its context role; the movement head on those tokens; then each target frame denoised
    in every arm. Returns the coarse error [targets, arms, 63] and log P(moved) per frame."""
    P, sc, den, c, Pe = cfg["data"]["context_prefix"], cfg["shortcut"], model.denoiser, w["c"], w["P"]
    place, L, k = den.place, c["first"].shape[1], den.k_max
    st, gen, moves = place.store(1, P + L, DEV, blank=P), torch.Generator(DEV).manual_seed(1), []
    tc, e = sc["context_signal"], k.bit_length() - 1
    for a in range(0, L, 64):
        j = torch.arange(a - P, min(a + 64, L), device=DEV)
        ok, j = j[None] >= 0, j.clamp(min=0)
        cc = {**{n: c[n][:, j] for n in ("position", "episode", "world", "first", "prev_action", "fixation")}, "valid": ok}
        run, hid = place.run(st, M.Percept(*(z[:, j[P:]] for z in (*Pe.parts(), Pe.fix))), cc, P), []
        z = tuple(q[:, j] for q in Pe.parts())
        z = tuple(q.to(o.dtype) for q, o in zip(M.context_noise(tuple(q.float() for q in z), tc / k, gen), z))
        code = torch.full(ok.shape, M.shortcut_code(tc, e, k), device=DEV)
        den(z, code, cc["prev_action"], (model.belief.memory(bp[:, j]), w["record"][:, j.cpu()].to(DEV)), cc["fixation"], cc["episode"], ok,
            cc["position"], run, hid)
        logp = model.movement(hid[0][:, P:], c["action"][:, j[P:]]).float().log_softmax(-1)
        still = (model.movement.codes == 0).all(-1)
        moves.append(logp[0][:, ~still].logsumexp(-1).cpu())
        st.t += len(j) - P
    levels = torch.arange(k, device=DEV)
    error = []
    for t in targets:
        sl = slice(t - P, t + 1)
        rep = lambda q: q[:, sl].expand(k, *q[:, sl].shape[1:])
        g = torch.Generator(DEV).manual_seed(int(t))
        x0 = tuple(rep(q).float() for q in Pe.parts())
        noise = tuple(torch.randn(q.shape, device=DEV, generator=g) for q in x0)
        sg = torch.full((k, P + 1), tc, device=DEV)
        sg[:, -1] = levels
        tau = (sg.float() / k)
        z = tuple((1 - M._bcast(tau, q)) * n + M._bcast(tau, q) * q for q, n in zip(x0, noise))
        row = torch.arange(t - P, t + 1, device=DEV).expand(k, -1) + P
        own, none = rep(c["episode"]), torch.full((k, P + 1), -1, device=DEV)
        memory, out = (model.belief.memory(rep(bp)), w["record"][:, sl].to(DEV).expand(k, -1, -1, -1)), []
        for world, facts in ((rep(c["world"]), st), (own, life_store(st)), (none, st)):
            run = M.PlaceRun(place, facts, torch.zeros_like(row), row, rep(c["position"]), world, own, st.t)
            o = den(tuple(q.to(p.dtype) for q, p in zip(z, Pe.parts())), M.shortcut_code(sg, e, k), rep(c["prev_action"]), memory, rep(c["fixation"]), own,
                    rep(c["valid"]), rep(c["position"]), run)[0]
            out.append((o[:, -1, :63].float() - x0[0][:, -1, :63]).square().mean((0, 2)).cpu())
        error.append(torch.stack(out))
    return torch.stack(error), torch.cat(moves)


def life_store(st):
    """The same store, each life its own world."""
    import copy
    z = copy.copy(st)
    z.world = torch.where(st.world >= 0, st.life, -1)
    return z


@torch.no_grad()
def evaluate(model, cfg, worlds):
    rows, cells, steps = [], [], []
    enc = [None] * len(worlds)
    with TR.autocast(DEV, cfg):
        for n, eps in enumerate(worlds):
            w = enc[n] or encode(model, cfg, eps)
            w["tables"] = w.get("tables") or tables(model, w)
            m = (n + 1) % len(worlds)                                    # the world whose earlier lives stand in for its own
            if m > n:
                enc[m] = encode(model, cfg, worlds[m])
                enc[m]["tables"] = tables(model, enc[m])
                donor = enc[m]["tables"]
                if n == 0:
                    opening = w["tables"]
            else:
                donor = opening
            enc[n] = None
            every, life = w["tables"]
            at = torch.arange(every.shape[1]).clamp(max=donor[0].shape[1] - 1)
            arm = {"intact": None, "life": life, "other": life + (donor[0] - donor[1])[:, at], "none": torch.zeros_like(life)}
            c, (L, laws) = w["c"], labels(eps)
            first, number = c["first"][0].cpu().numpy(), c["episode"][0].cpu().numpy()
            bp = {k: believe(model, w, t) for k, t in arm.items()}
            f = {k: forecast(model, b, c) for k, b in bp.items()}
            rows.append({"world": np.full(len(first), n), "first": first, "life": number - number[0], "reward": c["reward"][0].cpu().numpy(), "laws": laws,
                         **{(k, q): v.numpy() for k, z in f.items() for q, v in z.items()}})
            rng = np.random.default_rng([7, n])
            t = np.arange(len(first))
            inside = (t >= 8) & ~first & (t - np.maximum.accumulate(np.where(first, t, 0)) >= 8)
            onset = np.nonzero(inside & L["sleep"] & ~np.r_[False, L["sleep"][:-1]])[0][:6]
            pick = np.sort(rng.choice(np.nonzero(inside)[0], TARGETS, replace=False))
            err, moved = world_reads(model, cfg, w, bp["intact"], [*pick, *onset])
            kind = known(L["view"], L["pos"], number)[[*pick, *onset]]
            cells.append((np.full(len(err), n), np.r_[np.zeros(len(pick), bool), np.ones(len(onset), bool)], kind, err.numpy()))
            a, went = c["action"][0, :-1].cpu().numpy(), (np.diff(L["pos"], axis=0) != 0).any(1)
            ok = ~first[1:] & np.isin(a, (1, 2, 3, 4)) & ~L["sleep"][:-1]
            steps.append((np.full(ok.sum(), n), a[ok], went[ok], moved.numpy()[:-1][ok]))
            print(f"world {n + 1}/{len(worlds)}", flush=True)
    return rows, cells, steps


def report(rows, cells, steps):
    cat = lambda k: np.concatenate([r[k] for r in rows])
    world, first, life, reward = (cat(k) for k in ("world", "first", "life", "reward"))
    out = {"belief": {}, "world": {}, "movement": {}}
    law = {k: np.concatenate([np.full(len(r["first"]), r["laws"][k] != STANDARD[k]) for r in rows]) for k in STANDARD}
    masks = {"first life": life == 0, "later lives": life > 0, "later lives, changed reward": (life > 0) & (reward != 0),
             **{f"later lives, {k} {s}": (life > 0) & (m if s == "changed" else ~m) for k, m in law.items() for s in ("changed", "standard")}}
    for q in ("reward", "reward 2-8 ahead", "continuation"):
        x = {a: cat((a, q)) for a in ARMS}
        for name, mask in masks.items():
            keep = mask & ~first & np.isfinite(x["intact"])
            z = {a: np.where(keep, x[a], 0) for a in ARMS}
            out["belief"][f"{q} | {name}"] = {"intact": G.estimate(z["intact"], keep, world),
                                              **{f"{a} minus intact": G.estimate(z[a] - z["intact"], keep, world) for a in ARMS[1:]}}
    ids, onset, kind, err = (np.concatenate(z) for z in zip(*cells))
    shown = np.arange(63) != 31                                          # not the player's own cell
    each = np.repeat(ids, 63)
    for name, mask in [*((k, (kind == i) & ~onset[:, None]) for i, k in enumerate(KINDS)), ("sleep onset", np.repeat(onset[:, None], 63, 1))]:
        mask = (mask & shown).ravel()
        e = {a: err[:, i].ravel() for i, a in enumerate(("intact", "life", "empty"))}
        out["world"][name] = {"intact": G.estimate(e["intact"], mask, each), **{f"{a} minus intact": G.estimate(e[a] - e["intact"], mask, each) for a in ("life", "empty")}}
    ids, a, went, logp = (np.concatenate(z) for z in zip(*steps))
    nll = -np.where(went, logp, np.log(-np.expm1(np.minimum(logp, -1e-7))))
    rate = np.array([went[a == k].mean() if (a == k).any() else 0.5 for k in range(5)]).clip(1e-4, 1 - 1e-4)[a]
    every = np.ones(len(ids), bool)
    out["movement"] = {"moves that worked": G.estimate(went, every, ids), "nll": G.estimate(nll, every, ids),
                       "nll of the command's frequency": G.estimate(-np.where(went, np.log(rate), np.log1p(-rate)), every, ids),
                       "right": G.estimate((logp > np.log(0.5)) == went, every, ids),
                       "right on blocked moves": G.estimate(logp <= np.log(0.5), ~went, ids),
                       "average precision for blocked": G.average_precision(~went, -logp)}
    return out


STANDARD = {"water_drink": 1, "cow_food": 6, "plant_food": 4, "hunger_period": 25, "thirst_period": 20, "fatigue_period": 30, "recover_period": 25,
            "zombie_damage": 2}


def main():
    path, out = Path(sys.argv[1]), Path(sys.argv[2])
    if out.exists():
        raise FileExistsError("Preserve the existing evaluation. Use a fresh output path.")
    ck = torch.load(path, weights_only=False, map_location="cpu", mmap=True)
    cfg = ck["cfg"]
    model = M.M0(cfg).to(DEV)
    model.load_state_dict(ck["model"])
    model.eval()
    dev = [e for e in D.load_split(cfg)["dev"] if e.store == STORE]
    worlds = [[dev[i] for i in w] for w in D.worlds(dev)]
    if len(sys.argv) > 3:                                                # smoke tests: evenly over the players
        worlds = [worlds[i] for i in np.linspace(0, len(worlds) - 1, int(sys.argv[3])).astype(int)]
    if len(worlds) < 2:
        raise ValueError("The other-world arm needs two worlds")
    res = {"checkpoint_sha256": TR.file_sha256(path), "worlds": len(worlds), **report(*evaluate(model, cfg, worlds))}
    out.write_text(json.dumps(res, indent=1) + "\n")
    print("saved", out)


if __name__ == "__main__":
    main()
