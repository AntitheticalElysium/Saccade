"""Does the 3D memory help when a place comes back into view? (saccade/design/EMBODIED.md, How the maze run is judged.)

96 DEV mazes, uniform looks, real history from the start, 24 target frames each. A target is denoised in four arms, with the
same path, noise, record and belief; the reads of the window's nine frames change together:
  own        its own memory;
  empty      none;
  other      another maze's of the same size: other places, other contents;
  contents   its own places, ages and keys, holding what the other maze showed at the same moment in the same screen cells.
One-step error of each cell's coarse token, at every finest-grid signal level. Cells are grouped by when their own surface was LAST
seen, over every earlier frame (Codex, 20261222_launch_review: the first version skipped the last eight frames instead of counting
them, so 71% of its long returns had just been seen). A sighting = a stored point in the cell within 15% of its true distance.
Labels sort the cells, nothing else. Intervals resample the pairs of mazes that lend each other their memory.

Decision (`verdict`, fixed before any training): cells last seen 65 or more steps ago, both sizes pooled, mean over signal levels.
  gain     own beats empty AND contents: both 95% intervals above zero, and both sizes on the same side;
  harm     own loses to either, its interval below zero;
  unclear  anything else.
Also, never part of the decision: the movement head against each command's own distribution (fitted on TRAIN), and distance read from
real and from drawn tokens.

    PYTHONPATH=<this folder> python -P recall.py CHECKPOINT OUT_JSON [MAZES]      # raw rows beside it: OUT_JSON's name + .npz
    PYTHONPATH=<this folder> python -P recall.py --rehearse      # four mazes, an untrained model: only that it runs, before a launch
"""
import copy, json, sys, tempfile
from pathlib import Path

import numpy as np
import torch

from saccade import data as D, model as M, space as SP, train as TR

DEV, TARGETS, P = torch.device("cuda" if torch.cuda.is_available() else "cpu"), 24, 8
ARMS = ("own", "empty", "other", "contents")
AGES = {"never seen": (0, 0), "1-8 steps ago": (1, 8), "9-64 steps ago": (9, 64), "65-256 steps ago": (65, 256),
        "over 256 steps ago": (257, 10 ** 6), "65 or more steps ago": (65, 10 ** 6)}


def sightings(geometry, t, window):
    """Per cell of frame t: steps since its own surface was last seen in ANY earlier frame (0: never; -1: it shows no surface, the
    sky); and how many stored points of `geometry` the reader may take there (older than the denoiser's window)."""
    x = SP.point(geometry[:t])
    uv, w = SP.project(SP.view(geometry[t]), x[..., :3])
    c, true = uv.floor(), SP.point(geometry[t])[:, 3]
    inside = (w > SP.NEAR) & ((c >= 0) & (c < SP.GRID)).all(-1)
    cell = (c[..., 1] * SP.GRID + c[..., 0]).long().clamp(0, SP.N - 1)
    row = torch.arange(t, device=true.device)[:, None].expand_as(w)
    ok, last = inside & ((w / true[cell]).log().abs() < 0.15), torch.zeros(SP.N, dtype=torch.long, device=true.device)
    last.scatter_reduce_(0, cell[ok], row[ok] + 1, "amax")
    return torch.where(true > 99, -1, torch.where(last > 0, t - last + 1, 0)), torch.bincount(cell[inside & (row < t - window)], minlength=SP.N)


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


def write(model, cfg, c, Pe, record, bp, gen):
    """Both mazes' stores over their whole length, in the context role, and the last-block tokens the movement head reads."""
    den, k, tc = model.denoiser, model.denoiser.k_max, cfg["shortcut"]["context_signal"]
    L, st, tokens = c["first"].shape[1], den.place.store(2, P + c["first"].shape[1], DEV, blank=P), []
    for a in range(0, L, 64):
        j = torch.arange(a - P, min(a + 64, L), device=DEV)
        ok, j = (j[None] >= 0).expand(2, -1), j.clamp(min=0)
        cc = {**{q: c[q][:, j] for q in ("position", "episode", "world", "first", "prev_action", "fixation")}, "valid": ok}
        run, hid = den.place.run(st, M.Percept(*(z[:, j[P:]] for z in (*Pe.parts(), Pe.fix))), cc, P), []
        z = tuple(q[:, j] for q in Pe.parts())
        z = tuple(q.to(o.dtype) for q, o in zip(M.context_noise(tuple(q.float() for q in z), tc / k, gen), z))
        code = torch.full(ok.shape, M.shortcut_code(tc, k.bit_length() - 1, k), device=DEV)
        den(z, code, cc["prev_action"], (model.belief.memory(bp[:, j]), record[:, j.cpu()].to(DEV)), cc["fixation"], cc["episode"], ok, cc["position"], run, hid)
        tokens.append((j[P:], hid[0][:, P:]))
        st.t += len(j) - P
    return st, tokens


def commands(cfg, episodes):
    """Each command's displacements on TRAIN mazes: smoothed bin probabilities per coordinate, and medians."""
    h = cfg["heads"]["movement"]
    lo, hi = np.array(h["support"]).T
    act = np.concatenate([D.episode_fields(e)["actions_taken"].numpy() for e in episodes])
    real = np.concatenate([D.episode_fields(e)["geometry"].numpy()[1:, -SP.MOTION:] for e in episodes])
    at = np.floor((real - lo) / (hi - lo) * h["bins"]).astype(int).clip(0, h["bins"] - 1)
    count = np.full((cfg["data"]["actions"], SP.MOTION, h["bins"]), 0.5)
    for i in range(SP.MOTION):
        np.add.at(count, (act, i, at[:, i]), 1)
    return count / count.sum(-1, keepdims=True), np.stack([np.median(real[act == a], 0) for a in range(cfg["data"]["actions"])])


def movement(model, tok, act, real, prob, median):
    """Per step and coordinate: -log P of the head and of the command's distribution, and both medians' absolute error (the
    coordinates before it given as they happened)."""
    m, out = model.movement, []
    h, at = m.features(tok, act), ((real - m.lo) / m.width).floor().long().clamp(0, m.bins - 1)
    for i in range(SP.MOTION):
        lp = m.logits(h, i, real[:, :i]).log_softmax(-1)
        mid = m.lo[i] + m.width[i] * ((lp.exp().cumsum(-1) < 0.5).sum(-1) + 0.5)
        out.append(torch.stack([-lp.gather(-1, at[:, i:i + 1])[:, 0], -prob[act, i, at[:, i]].log(), (mid - real[:, i]).abs(), (median[act, i] - real[:, i]).abs()], -1))
    return torch.stack(out, 1).float().cpu()


@torch.no_grad()
def evaluate(model, cfg, mazes, table):
    den, sc = model.denoiser, cfg["shortcut"]
    k, tc = den.k_max, sc["context_signal"]
    e, levels, rows, moves, dist = k.bit_length() - 1, torch.arange(k, device=DEV), [], [], []
    ladder, coarse, d = M.shortcut_ladder(cfg)
    prob, median = (torch.as_tensor(q, device=DEV, dtype=torch.float32) for q in table)
    for n in range(0, len(mazes) - 1, 2):
        with TR.autocast(DEV, cfg):
            c, Pe, record, bp = encode(model, cfg, mazes[n:n + 2])
            c = {**c, "world": torch.ones_like(c["world"]), "episode": torch.ones_like(c["episode"])}   # one world, so that a frame may be
            L = c["first"].shape[1]                                                                     # pointed at either maze's store
            st, tokens = write(model, cfg, c, Pe, record, bp, torch.Generator(DEV).manual_seed(n))
            swapped = copy.copy(st)
            swapped.value = st.value.flip(1)                             # the other lane's contents, at the same rows and cells
            for j, tok in tokens:
                keep = j < L - 1
                real = SP.motion(c["position"])[:, j[keep] + 1]
                moves.append(torch.cat([torch.full((2 * int(keep.sum()), 3, 1), float(n)),
                                        movement(model, tok[:, keep].flatten(0, 1), c["action"][:, j[keep]].flatten(), real.flatten(0, 1), prob, median)], -1))
            for lane in range(2):
                rng = np.random.default_rng([n, lane])
                for t in np.sort(rng.choice(np.arange(64, L), TARGETS, replace=False)):
                    t = int(t)
                    sl, geometry = slice(t - P, t + 1), c["position"][lane]
                    seen, mine = sightings(geometry, t, den.window)
                    theirs = sightings(torch.cat([c["position"][1 - lane][:t], geometry[t:t + 1]]), t, den.window)[1]
                    rep = lambda q, b=k: q[lane:lane + 1, sl].expand(b, *q[:, sl].shape[1:])
                    g = torch.Generator(DEV).manual_seed(t)
                    x0 = tuple(rep(q).float() for q in Pe.parts())
                    noise = tuple(torch.randn(q[:1].shape, device=DEV, generator=g).expand_as(q) for q in x0)
                    row = torch.arange(t - P, t + 1, device=DEV)[None] + P

                    def step(z, code, b, store, which, world):
                        r = row.expand(b, -1)
                        run = M.PlaceRun(den.place, store, torch.full_like(r, which), r, rep(c["position"], b), torch.full_like(r, world), torch.ones_like(r), st.t)
                        memory = model.belief.memory(rep(bp, b)), record[lane:lane + 1, sl].to(DEV).expand(b, -1, -1, -1)
                        return den(tuple(q.to(p.dtype) for q, p in zip(z, Pe.parts())), code, rep(c["prev_action"], b), memory, rep(c["fixation"], b), rep(c["episode"], b),
                                   rep(c["valid"], b), rep(c["position"], b), run)[0][:, -1].float()
                    sg = torch.full((k, P + 1), tc, device=DEV)
                    sg[:, -1] = levels
                    z = tuple((1 - M._bcast(sg / k, q)) * m + M._bcast(sg / k, q) * q for q, m in zip(x0, noise))
                    err = [(step(z, M.shortcut_code(sg, e, k), k, *arm) - x0[0][:, -1]).square().mean(-1)
                           for arm in ((st, lane, 1), (st, lane, -1), (st, 1 - lane, 1), (swapped, lane, 1))]
                    drawn = [q[:1].clone() for q in z]                   # from the first level, pure noise: the frame drawn as in a dream
                    for s_, tau in ladder:                               # its coarse tokens never read its glimpse
                        code = torch.full((1, P + 1), M.shortcut_code(tc, e, k), device=DEV)
                        code[:, -1] = M.shortcut_code(s_, coarse, k)
                        p = step(drawn, code, 1, st, lane, 1).clamp(-3, 3)
                        drawn[0][:, -1] += (p - drawn[0][:, -1]) / (1 - tau) * d   # (the sampler's ladder), own memory
                    true = SP.point(geometry[t])
                    read = [(model.distance(q).float()[0] - true[:, 3].log()) for q in (x0[0][:1, -1], drawn[0][:, -1])]
                    i = torch.arange(81, device=DEV)
                    ring = (i // 9 == 0) | (i // 9 == 8) | (i % 9 == 0) | (i % 9 == 8)
                    facts = torch.stack([torch.full((81,), n + lane, device=DEV), torch.full((81,), t, device=DEV), i, seen, mine, theirs, ring, true[:, 2], *read], -1)
                    rows.append((facts.float().cpu().numpy(), torch.stack(err, 1).permute(2, 1, 0).cpu().numpy()))   # [81, facts], [81, arms, levels]
        print(f"mazes {n + 2}/{len(mazes)}", flush=True)
    return np.concatenate([r[0] for r in rows]), np.concatenate([r[1] for r in rows]), torch.cat(moves).numpy()


FACTS = ("maze", "time", "cell", "last_seen", "own_candidates", "other_candidates", "border", "height", "distance_real", "distance_drawn")


def interval(v, maze, large, draws=4000):
    """Mean and 95% interval, resampling pairs of mazes within each size."""
    pair, boot, total = (maze // 2).astype(int), np.random.default_rng(0), []
    ids, inv = np.unique(pair, return_inverse=True)
    s, c, big = np.bincount(inv, v), np.bincount(inv), np.array([large[pair == i][0] for i in ids])
    num, den = 0, 0
    for q in np.unique(big):
        i = np.flatnonzero(big == q)[boot.integers((big == q).sum(), size=(draws, (big == q).sum()))]
        num, den = num + s[i].sum(1), den + c[i].sum(1)
    return [float(v.mean()), *np.percentile(num / den, [2.5, 97.5]).tolist()]


def report(facts, err, moves, n):
    f = dict(zip(FACTS, facts.T))
    large, mean = f["maze"] >= n // 2, err.mean(-1)
    out = {"mazes": n, "recall": {}}

    def add(name, m, e=mean):
        if len(np.unique(f["maze"][m] // 2)) > 1:
            out["recall"][name] = {"cells": int(m.sum()), "error": interval(e[m, 0], f["maze"][m], large[m]),
                                   **{f"saved against {a}": interval(e[m, i] - e[m, 0], f["maze"][m], large[m]) for i, a in enumerate(ARMS) if i}}
    for name, (lo, hi) in AGES.items():
        m = (f["last_seen"] >= lo) & (f["last_seen"] <= hi)
        for s, on in (("", np.ones_like(m)), (", 9x9", ~large), (", 15x15", large)):
            add(name + s, m & on)
    long = f["last_seen"] >= 65
    add("65 or more, from pure noise", long, err[..., 0])
    add("65 or more, both memories have candidates", long & (f["other_candidates"] > 0) & (f["own_candidates"] > 0))
    add("65 or more, inside the prompt's border", long & (f["border"] == 0))
    add("65 or more, inside the border and above the floor", long & (f["border"] == 0) & (f["height"] > 0.05))
    main = out["recall"].get("65 or more steps ago")
    if main:
        both = [main[f"saved against {a}"] for a in ("empty", "contents")]
        sizes = [out["recall"].get(f"65 or more steps ago, {s}") for s in ("9x9", "15x15")]
        same = all(q and q[f"saved against {a}"][0] > 0 for q in sizes for a in ("empty", "contents"))
        out["verdict"] = "harm" if any(b[2] < 0 for b in both) else "gain" if same and all(b[1] > 0 for b in both) else "unclear"
    out["movement"] = {}
    for i, q in enumerate(("forward (m)", "left (m)", "turn (rad)")):
        x = moves[:, i, 1:]
        out["movement"][q] = {"-log P, head": float(x[:, 0].mean()), "-log P, the command's distribution": float(x[:, 1].mean()),
                              "median's error, head": float(x[:, 2].mean()), "median's error, the command's": float(x[:, 3].mean())}
    solid = f["last_seen"] >= 0
    out["distance"] = {f"{k} tokens": {"median |log error|": float(np.median(np.abs(f[q][solid]))), "within 15%": float((np.abs(f[q][solid]) < 0.15).mean()),
                                       "over 3 times too far": float((f[q][solid] > np.log(3)).mean())} for k, q in (("real", "distance_real"), ("drawn", "distance_drawn"))}
    return out


def rehearse():
    with tempfile.TemporaryDirectory() as d:
        torch.manual_seed(0)
        cfg = TR.load_cfg()
        torch.save({"cfg": cfg, "model": M.M0(cfg).state_dict()}, Path(d) / "untrained.pt")
        sys.argv[1:] = [f"{d}/untrained.pt", f"{d}/rehearsal.json", "4"]
        main()
        assert json.loads(Path(sys.argv[2]).read_text())["verdict"] == "unclear", "an untrained model's memory gates are closed: nothing to gain"


def main():
    ck = torch.load(sys.argv[1], weights_only=False, map_location="cpu", mmap=True)
    cfg = ck["cfg"]
    model = M.M0(cfg).to(DEV)
    model.load_state_dict(ck["model"])
    split = D.load_split(cfg)
    dev = split["dev"]
    size = [D.episode_fields(e)["size"] for e in dev]
    mazes = [e for s in (9, 15) for e in [e for e, q in zip(dev, size) if q == s][:int(sys.argv[3]) // 2 if len(sys.argv) > 3 else None]]
    fit = split["train"] or [e for e in dev if e not in mazes]             # (no training batch yet: smoke tests)
    facts, err, moves = evaluate(model.eval(), cfg, mazes, commands(cfg, fit[::max(1, len(fit) // 480)]))
    path = Path(sys.argv[2])
    np.savez_compressed(path.with_suffix(".npz"), facts=facts, fields=np.array(FACTS), error=err.astype(np.float32), arms=np.array(ARMS), movement=moves,
                        codex_rows=np.column_stack([facts[:, 0], facts[:, 3], err[:, :3].mean(-1)]))   # 20261222_launch_review/paired_grade.py reads these
    out = {"checkpoint_sha256": TR.file_sha256(sys.argv[1]), **report(facts, err, moves, len(mazes))}
    path.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    rehearse() if sys.argv[1] == "--rehearse" else main()
