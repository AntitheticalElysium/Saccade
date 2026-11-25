"""Does the read's null slot make the number of memories read dynamic? (11-26, the user asked "can we test this?";
diagnosis, no training.) On this stage B's denoiser and memory, reading 1's panel, draws and seeds:

Claim: the attention's null weight marks what is worth reading. Dropping, in each head, the candidates weighted below
that head's null loses nothing, and how many survive tracks need (more on surprising revisits than on first
sightings or predictable cells).
Competing explanation: the null is a constant sink and the read is robust to losing any candidates, so dropping some
costs nothing whichever are dropped, and the surviving count says nothing about need.
Separating control: drop the same number of candidates per head and cell at random.

Arms (the drawn frame and its context frames alike; every read call decides from its own attention, an oracle of
what a retriever would have to predict): full (reproduces reading 1's "correct"), null (keep a candidate only where
it outweighs the null), random (the null arm's count per head and cell, chosen at random among present candidates).
Readings: agreement per cell group with paired episode-bootstrap differences against full; for the null arm, the
candidates kept (mean over heads and sampling steps of the drawn frame) and the null's share of attention, per
cell group.
    MAMBA_DETERMINISTIC=1 LOC_DEVICE=cuda JAX_PLATFORMS=cpu PYTHONPATH=$PWD .venv/bin/python \
        artifacts/experiments/20261125_place_memory/null_check.py [smoke]
"""
import importlib, json, sys, time

import numpy as np
import torch

W = importlib.import_module("artifacts.experiments.20261125_place_memory.world")
PL, LM, PR, S2, PM, M, TR, S, B_ = W.PL, W.LM, W.PR, W.S2, W.PM, W.M, W.TR, W.S, W.B_
DEV, MAP, LANES, HERE, REL, TILE, CFG = W.DEV, W.MAP, W.LANES, W.HERE, W.REL, W.TILE, W.CFG
ARMS = ("full", "null", "random")
STATE = {"arm": "full", "rec": None, "gen": None, "checked": False}


def prune_install(den):
    """den.embed with the read computed here: the installed read's math, then in the null and random arms a second
    softmax over the kept candidates (and the null)."""
    nh, hd = CFG["read"]["heads"], CFG["read"]["head_dim"]
    orig = type(den).embed.__get__(den)

    def read(cell, pin):
        pres = pin[..., 0:1] > 0
        with torch.autocast(device_type=pin.device.type, enabled=False):
            ph = den.mem_rel(pin[..., REL].float())
        z = torch.cat([pin[..., :REL.start], torch.cat([ph.cos(), ph.sin()], -1).to(pin.dtype) * pres, pin[..., REL.stop:]], -1)
        q = den.mem_q(cell).unflatten(-1, (nh, hd))
        kv = den.mem_kv(z.to(cell.dtype))
        kv = torch.cat([kv, den.mem_null.to(kv.dtype).expand(*kv.shape[:-2], 1, 2 * nh * hd)], -2)
        k, v = kv.unflatten(-1, (2, nh, hd)).unbind(-3)
        mask = torch.cat([pres[..., 0], torch.ones_like(pres[..., :1, 0])], -1)          # [b, t, c, n + 1]
        logit = (torch.einsum("btchd,btcnhd->btchn", q, k) / hd ** 0.5).masked_fill(~mask[..., None, :], -1e4)
        w = logit.softmax(-1)                                                              # [b, t, c, h, n + 1]
        present = pres[..., 0][..., None, :].expand(*w.shape[:-1], w.shape[-1] - 1)
        keep = (w[..., :-1] > w[..., -1:]) & present
        if STATE["rec"] is not None:
            STATE["rec"].append((keep.float().sum(-1).mean(-1).float(), w[..., -1].mean(-1).float(), present[..., 0, :].float().sum(-1)))
        arm = STATE["arm"]
        if arm != "full":
            if arm == "random":
                r = torch.rand(present.shape, device=w.device, generator=STATE["gen"]).masked_fill(~present, -1.0)
                rank = r.argsort(-1, descending=True).argsort(-1)
                keep = (rank < keep.sum(-1, keepdim=True)) & present
            drop = torch.cat([~keep, torch.zeros_like(keep[..., :1])], -1)
            w = logit.masked_fill(drop, -1e4).softmax(-1)
        o = torch.einsum("btchn,btcnhd->btchd", w, v).flatten(-2)
        return den.mem_out(o).to(cell.dtype)

    def with_memory(x, memory, fix):
        tok, ang = orig(x, memory, fix)
        pin = den.place_input if den.place_input.shape[0] == tok.shape[0] else den.place_sub
        cell = tok[..., :MAP, :]
        outs = []
        for a in range(0, cell.shape[1], TILE):
            c_, p_ = cell[:, a:a + TILE], pin[:, a:a + TILE].to(cell.device, non_blocking=True)
            o = read(c_, p_)
            if not STATE["checked"] and STATE["arm"] == "full":                         # the same math as installed
                ref = den.read_out(c_, p_)
                assert (o.float() - ref.float()).abs().max() <= 1e-2 * (ref.float().abs().max() + 1e-6), "read mismatch"
                STATE["checked"] = True
            outs.append(o)
        return torch.cat([cell + torch.cat(outs, 1), tok[..., MAP:, :]], -2), ang
    den.embed = with_memory


def one_step(model, cfg, R, enc, sub, rows, feat_of, motion_of, seed):
    """world.one_step for the "correct" features, recording the null arm's kept counts on the drawn frame's sampling
    steps."""
    den = model.denoiser
    P = cfg["data"]["context_prefix"]
    dims = [tuple(enc[0][k].shape[1:]) for k in ("p", "g", "v")]
    MF, NB = 4, 16
    drawn, kept = {}, {}
    for bi in range(0, len(rows), NB):
        batch = rows[bi:bi + NB]
        rr = [(sub[e], t) for e, t in batch]
        at = lambda key, dt: torch.stack([enc[i][key][t + dt] for i, t in rr]).to(DEV)
        rep = lambda x: x.repeat_interleave(MF, 0)
        mot = lambda dt: rep(torch.stack([torch.as_tensor(motion_of(e, t + dt), dtype=torch.float32) for e, t in batch]).to(DEV))[:, None]
        rin = S.window(model, enc, rr, P - 1)
        rs = []
        for i, t in rr:
            with TR.autocast(DEV, cfg):
                rs.append(S.history(model, enc[i]["p"][:t + 1].to(DEV).float()[None])[2])
        rs = torch.cat(rs)
        g = torch.Generator(device=DEV).manual_seed(seed + bi)
        STATE["gen"] = torch.Generator(device=DEV).manual_seed(seed + bi + 7)
        cache = den.new_cache()
        with TR.autocast(DEV, cfg):
            for dt in range(1 - P, 1):
                den.place_input = rep(torch.stack([feat_of(e, t + dt) for e, t in batch]))[:, None]
                den.motion_input = mot(dt)
                cache = M.context_pass(den, tuple(rep(at(k, dt)).float()[:, None] for k in ("p", "g", "v")),
                                       rep(at("prev_action", dt))[:, None],
                                       S.cond(model.belief.memory(rep(at("bp", dt)).float())[:, None], rep(rin[:, P - 1 + dt])[:, None]),
                                       rep(at("fix", dt))[:, None], cache, cfg, g)
            den.place_input = rep(torch.stack([feat_of(e, t + 1) for e, t in batch]))[:, None]
            den.motion_input = mot(1)
            STATE["rec"] = [] if STATE["arm"] == "null" else None
            parts = M.sample(den, dims, rep(at("action", 0))[:, None],
                             S.cond(model.belief.memory(rep(at("bp", 1)).float())[:, None], rep(rs)[:, None]),
                             rep(at("fix", 1))[:, None], cache, cfg, g)
        te = B_.terrain(R, parts[0].float(), parts[2].float())[:, 0]
        if STATE["rec"]:
            kc = torch.stack([r[0][:, 0] for r in STATE["rec"]]).mean(0).view(len(batch), MF, MAP).mean(1).cpu().numpy()
            nm = torch.stack([r[1][:, 0] for r in STATE["rec"]]).mean(0).view(len(batch), MF, MAP).mean(1).cpu().numpy()
            pr = STATE["rec"][0][2][:, 0].view(len(batch), MF, MAP)[:, 0].cpu().numpy()
            for b, (e, t) in enumerate(batch):
                kept[(e, t)] = (kc[b], nm[b], pr[b])
        STATE["rec"] = None
        for b, (e, t) in enumerate(batch):
            drawn[(e, t)] = te[MF * b:MF * (b + 1)]
    return drawn, kept


def main(smoke):
    t0 = time.time()
    model, cfg, parts = W.load_world(2000)
    den = model.denoiser
    prune_install(den)
    R = S2.load_readers(model, cfg)
    L, so, eps, rows, sub, enc = LM.panel(model, cfg, smoke)
    P = cfg["data"]["context_prefix"]
    rterr = {e: PM.real_terrain(R, enc[sub[e]]) for e in eps}
    motion_of = lambda e, t: (L["s_pos"][so[e] + t] - L["s_pos"][so[e] + t - 1]) if t > 0 else np.zeros(2)
    cur = {}
    feat_of = lambda e, t: cur[e]["feat"][t].to(DEV).float()
    drawn = {a: {} for a in ARMS}
    kept = {}
    eps_r = [e for e in eps if any(r[0] == e for r in rows)]
    for k0 in range(0, len(eps_r), LANES):
        grp = eps_r[k0:k0 + LANES]
        ed = [W.episode_dict(L, so, e, enc[sub[e]]) for e in grp]
        want = []
        for e in grp:
            T = int(L["ep_T"][e]); ts_ = [t for ee, t in rows if ee == e]
            want.append({t + dt for t in ts_ for dt in range(-P, 2) if 0 <= t + dt <= T})
        _, caps = W.capture(parts, ed, want=want)
        cur.clear(); cur.update(dict(zip(grp, caps)))
        rows_g = [r for r in rows if r[0] in set(grp)]
        for a in ARMS:
            STATE["arm"] = a
            dr, kp = one_step(model, cfg, R, enc, sub, rows_g, feat_of, motion_of, seed=20261123 + 1009 * k0)
            drawn[a].update(dr)
            kept.update(kp)
        print("episodes", k0 + len(grp), "of", len(eps_r), round(time.time() - t0), flush=True)

    keys = W.cell_keys(L, so, rows, rterr)
    zs = {a: PR.cells(L, so, rows, drawn[a], rterr) for a in ARMS}
    c = zs["full"]
    assert len(keys) == len(c["agree"])
    res = {"arms": {a: PM.summarise(zs[a], np.random.default_rng(0), reps=300 if smoke else 1000) for a in ARMS}}
    ep = np.array([k[0] for k in keys])
    kc = np.array([kept[(e, t - 1)][0][kk] for e, t, kk in keys])
    nm = np.array([kept[(e, t - 1)][1][kk] for e, t, kk in keys])
    pr = np.array([kept[(e, t - 1)][2][kk] for e, t, kk in keys])
    groups = {"surprising/first": (c["context"] == "surprising") & (c["group"] == "first"),
              "surprising/revisit": (c["context"] == "surprising") & (c["group"] != "first"),
              "predictable/first": (c["context"] == "predictable") & (c["group"] == "first"),
              "predictable/revisit": (c["context"] == "predictable") & (c["group"] != "first")}
    rng = np.random.default_rng(1)
    ue = np.unique(ep)
    res["paired_minus_full"], res["kept_in_null_arm"] = {}, {}
    for gname, m in groups.items():
        for a in ("null", "random"):
            d = zs[a]["agree"][m] - c["agree"][m]
            em = ep[m]
            per = {e: (d[em == e].sum(), (em == e).sum()) for e in np.unique(em)}
            boots = []
            for _ in range(1000):
                s = rng.choice(list(per), len(per))
                boots.append(sum(per[x][0] for x in s) / max(sum(per[x][1] for x in s), 1))
            res["paired_minus_full"][f"{a}/{gname}"] = {"mean": float(d.mean()), "ci95": [float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))], "cells": int(m.sum())}
        res["kept_in_null_arm"][gname] = {"kept_mean": float(kc[m].mean()), "kept_quantiles": {q: float(np.quantile(kc[m], q)) for q in (0.1, 0.5, 0.9)},
                                          "present_mean": float(pr[m].mean()), "null_share_mean": float(nm[m].mean())}
    res["seconds"] = time.time() - t0
    print(json.dumps({k: res[k] for k in ("paired_minus_full", "kept_in_null_arm")}, indent=1), flush=True)
    (HERE / f"null_check{'_smoke' if smoke else ''}.json").write_text(json.dumps(res, indent=1, default=float) + "\n")


if __name__ == "__main__":
    main(len(sys.argv) > 1 and sys.argv[1] == "smoke")
