"""Does the 3D memory help when a place comes back into view? (DESIGN: saccade/design/EMBODIED.md, How the maze run is judged.)

DEV mazes, uniform looks, real history from the start. Each target frame is denoised with the store intact, empty, and holding
another maze of the same size: same body path, same noise, same record and belief. If the store only told the denoiser where it stands or what
mazes look like, another maze's would do as well. One-step error of each cell's coarse token, mean over the finest grid's levels,
by when the cell's surface was last seen: a stored point in the same cell within 15% of its true distance (labels sort the
cells, nothing else). Also the movement head and the distance readout on held-out mazes, beside constant predictions.

    PYTHONPATH=<this folder> python -P recall.py CHECKPOINT OUT_JSON [MAZES]
"""
import json, sys
from pathlib import Path

import numpy as np
import torch

from saccade import data as D, model as M, space as SP, train as TR

DEV, TARGETS, P = torch.device("cuda"), 24, 8
AGES = {"never seen": (0, 0), "9-64 steps ago": (9, 64), "65-256 steps ago": (65, 256), "over 256 steps ago": (257, 10 ** 6)}


def last_seen(geometry, t, lag=9):
    """Steps since each cell's own surface was last stored, 0 if never; -1 where the cell shows no surface (sky)."""
    x = SP.point(geometry[:max(t - lag + 1, 0)])
    uv, w = SP.project(SP.view(geometry[t]), x[..., :3])
    c, true = uv.floor(), SP.point(geometry[t])[:, 3]
    ok = (w > SP.NEAR) & ((c >= 0) & (c < SP.GRID)).all(-1)
    cell = (c[..., 1] * SP.GRID + c[..., 0]).long().clamp(0, SP.N - 1)
    ok &= (w / true[cell]).log().abs() < 0.15
    out = torch.zeros(SP.N, dtype=torch.long, device=true.device)
    row = torch.arange(len(x), device=true.device)[:, None].expand_as(w)
    out.scatter_reduce_(0, cell[ok], row[ok] + 1, "amax")
    return torch.where(true > 99, -1, torch.where(out > 0, t - out + 1, 0))


def encode(model, cfg, pair):
    recs = []
    for i, e in enumerate(pair):
        rng = np.random.default_rng([0, e.shard, e.slot])
        recs.append([(i, i + 1, t, *D.fixation_prior(rng, ())) for t in range(e.T + 1)])
    c = TR.tensors(D.gather(pair, recs, None), DEV)
    parts, embs, reads, state = [], [], [], model.record.zero(2, DEV)
    for a in range(0, c["first"].shape[1], 128):
        s = slice(a, a + 128)
        q = model.perception(c["frames"][:, s], c["fixation"][:, s])
        before, after = model.record.scan(q.p, c["first"][:, s], state)
        state = after[:, -1].clone()
        parts.append(q.parts()), embs.append(model.belief.percept_embed(q, after)), reads.append(before.bfloat16().cpu())
    y, _ = model.belief(model.belief.tokens(torch.cat(embs, 1), c["reward"], c["terminated"], c["action"]), model.belief.initial(2, DEV))
    bp = torch.cat([torch.zeros_like(y[:, :1]), y[:, 1::2][:, :-1]], 1)
    return c, M.Percept(*(torch.cat(z, 1) for z in zip(*parts)), c["fixation"]), torch.cat(reads, 1), bp


@torch.no_grad()
def evaluate(model, cfg, mazes):
    den, sc = model.denoiser, cfg["shortcut"]
    k, tc = den.k_max, sc["context_signal"]
    e, levels, rows, moves, dist = k.bit_length() - 1, torch.arange(k, device=DEV), [], [], []
    for n in range(0, len(mazes) - 1, 2):
        with TR.autocast(DEV, cfg):
            c, Pe, record, bp = encode(model, cfg, mazes[n:n + 2])
            L, st, gen = c["first"].shape[1], den.place.store(2, P + c["first"].shape[1], DEV, blank=P), torch.Generator(DEV).manual_seed(n)
            one = {**c, "world": torch.ones_like(c["world"]), "episode": torch.ones_like(c["episode"])}   # both lanes one world: a frame
            for a in range(0, L, 64):                                                                    # may be pointed at either store
                j = torch.arange(a - P, min(a + 64, L), device=DEV)
                ok, j = (j[None] >= 0).expand(2, -1), j.clamp(min=0)
                cc = {**{q: one[q][:, j] for q in ("position", "episode", "world", "first", "prev_action", "fixation")}, "valid": ok}
                run, hid = den.place.run(st, M.Percept(*(z[:, j[P:]] for z in (*Pe.parts(), Pe.fix))), cc, P), []
                z = tuple(q[:, j] for q in Pe.parts())
                z = tuple(q.to(o.dtype) for q, o in zip(M.context_noise(tuple(q.float() for q in z), tc / k, gen), z))
                code = torch.full(ok.shape, M.shortcut_code(tc, e, k), device=DEV)
                den(z, code, cc["prev_action"], (model.belief.memory(bp[:, j]), record[:, j.cpu()].to(DEV)), cc["fixation"], cc["episode"], ok, cc["position"], run, hid)
                now = j[P:][j[P:] < L - 1]
                tok, real = hid[0][:, P:P + len(now)].flatten(0, 1), SP.motion(c["position"])[:, now + 1].flatten(0, 1)
                moves.append(torch.cat([c["action"][:, now].flatten()[:, None], real, model.movement.sample(tok, c["action"][:, now].flatten(), gen)], 1).float().cpu())
                st.t += len(j) - P
            true = SP.point(c["position"])[..., 3]
            near = true < 99
            dist.append(((model.distance(Pe.p).float() - true.log()).abs()[near]).cpu())
            for lane in range(2):
                rng = np.random.default_rng([n, lane])
                for t in np.sort(rng.choice(np.arange(64, L), TARGETS, replace=False)):
                    sl, seen = slice(t - P, t + 1), last_seen(c["position"][lane], int(t))
                    rep = lambda q: q[lane:lane + 1, sl].expand(k, *q[:, sl].shape[1:])
                    g = torch.Generator(DEV).manual_seed(int(t))
                    x0 = tuple(rep(q).float() for q in Pe.parts())
                    noise = tuple(torch.randn(q[:1].shape, device=DEV, generator=g).expand_as(q) for q in x0)
                    sg = torch.full((k, P + 1), tc, device=DEV)
                    sg[:, -1] = levels
                    z = tuple((1 - M._bcast(sg / k, q)) * m + M._bcast(sg / k, q) * q for q, m in zip(x0, noise))
                    row, memory = torch.arange(t - P, t + 1, device=DEV).expand(k, -1) + P, (model.belief.memory(rep(bp)), record[lane:lane + 1, sl].to(DEV).expand(k, -1, -1, -1))
                    err = []
                    for which, world in ((lane, 1), (lane, -1), (1 - lane, 1)):
                        run = M.PlaceRun(den.place, st, torch.full_like(row, which), row, rep(c["position"]), torch.full_like(row, world), torch.ones_like(row), st.t)
                        o = den(tuple(q.to(p.dtype) for q, p in zip(z, Pe.parts())), M.shortcut_code(sg, e, k), rep(c["prev_action"]), memory, rep(c["fixation"]),
                                rep(one["episode"]), rep(c["valid"]), rep(c["position"]), run)[0]
                        err.append((o[:, -1].float() - x0[0][:, -1]).square().mean((0, 2)))
                    rows.append(np.concatenate([np.full((81, 1), n + lane), seen.cpu().numpy()[:, None], torch.stack(err, 1).cpu().numpy()], 1))
        print(f"mazes {n + 2}/{len(mazes)}", flush=True)
    return np.concatenate(rows), torch.cat(moves).numpy(), torch.cat(dist).numpy()


def interval(v, maze, draws=2000):
    ids, inv = np.unique(maze, return_inverse=True)
    s, c = np.bincount(inv, v), np.bincount(inv)
    pick = np.random.default_rng(0).integers(len(ids), size=(draws, len(ids)))
    lo, hi = np.percentile(s[pick].sum(1) / c[pick].sum(1), [2.5, 97.5])
    return [round(float(v.mean()), 5), round(float(lo), 5), round(float(hi), 5)]


def main():
    ck = torch.load(sys.argv[1], weights_only=False, map_location="cpu", mmap=True)
    cfg = ck["cfg"]
    model = M.M0(cfg).to(DEV)
    model.load_state_dict(ck["model"])
    dev = D.load_split(cfg)["dev"]
    size = [D.episode_fields(e)["size"] for e in dev]
    mazes = [e for s in (9, 15) for e in [e for e, q in zip(dev, size) if q == s][:int(sys.argv[3]) // 2 if len(sys.argv) > 3 else None]]
    rows, moves, dist = evaluate(model.eval(), cfg, mazes)                # pairs of equal size
    out, (maze, seen, full, empty, other) = {"mazes": len(mazes), "recall": {}}, rows.T
    for s, on in (("9x9", maze < len(mazes) // 2), ("15x15", maze >= len(mazes) // 2)):
        for name, (lo, hi) in AGES.items():
            m = on & (seen >= lo) & (seen <= hi)
            if m.any():
                out["recall"][f"{s}, {name}"] = {"cells": int(m.sum()), "error": interval(full[m], maze[m]), "saved against empty": interval((empty - full)[m], maze[m]),
                                                 "saved against another maze": interval((other - full)[m], maze[m])}
    act, real, drawn = moves[:, 0].astype(int), moves[:, 1:4], moves[:, 4:]
    mean = np.stack([real[act == a].mean(0) if (act == a).any() else real.mean(0) for a in range(6)])[act]
    out["movement"] = {q: {"one draw's error": round(float(np.abs(drawn - real)[:, i].mean()), 4), "the command's mean": round(float(np.abs(mean - real)[:, i].mean()), 4)}
                       for i, q in enumerate(("forward (m)", "left (m)", "turn (rad)"))}
    out["distance"] = {"median error of log distance": round(float(np.median(dist)), 4)}
    Path(sys.argv[2]).write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
