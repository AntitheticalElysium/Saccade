"""Why are the same changed event's gradients nearly orthogonal, does that hold for another event, and does P1.5 already
contain a direction that would carry the change? (the user, 11-26: run what you need, before committing to
meta-training).

P1.5 checkpoint 10, no update between events. Two changed events, each a rule change the world has never seen:
- **drink, rule B:** water gives +2 instead of +1 (the panel's, 20 episodes);
- **food, rule B:** eating gives one more than the game's +6 (cow) or +4 (plant), on uncapped rises (20 episodes).

At every event, the error gradient of the event's HUD cell (4 noise draws, as in gradient_alignment.py) is stored,
unit-normalised in bf16 (raw fp16 underflows at these magnitudes).

1. **Stiffness** (Fort et al. 2019: the cosine between examples' gradients), by pair type:
   - same event, consecutive / same episode / different episodes;
   - drink against food;
   - each against a random map cell's gradient on the same frame;
   - random cells against each other.
   If same-event pairs aren't more aligned than random pairs, the world has no shared structure for the event.
2. **A shared subspace.** For each held-out episode, the other episodes' gradients of the same event give the mean
   direction and the top-k principal subspace, all from the Gram matrix:
   - the transfer between the held-out episode's consecutive events inside that subspace;
   - the share of each gradient's norm that lies in it.
3. **The oracle step** in that subspace: the held-out episode's previous-event gradient projected onto the other
   episodes' top-8 subspace, and the other episodes' mean direction, against the raw gradient.
   - Each is one step from P1.5, sized per parameter group as a share of that group's weight norm, as in
     gradient_alignment.py (a single global size of 1e-3 wrecked the world in the smoke run).
   - Each is read at the next event: the event cell's loss, the other cells of its frame and block, and the share of
     8 draws giving the true (rule-B) increment.
   - The mean direction and the subspace are oracles for plasticity within P1.5's own weights: what a learned modulator
     choosing among those weights' directions could at best find. A new plastic layer adds weights of its own and is
     not bounded by this. It still reads P1.5's features.

    MAMBA_DETERMINISTIC=1 JAX_PLATFORMS=cpu PYTHONPATH=$PWD .venv/bin/python -m \
        artifacts.experiments.20261126_surprise_evidence.event_gradients
"""
import os
os.environ.setdefault("JAX_PLATFORMS", "cpu")
import importlib, json, sys, time

import jax.numpy as jnp
import numpy as np
import torch

GA = importlib.import_module("artifacts.experiments.20261126_surprise_evidence.gradient_alignment")
EV, FC, AI, C4, C5, S2, S = GA.EV, GA.FC, GA.AI, GA.C4, GA.C5, GA.S2, GA.S
HERE, DEV, P = GA.HERE, GA.DEV, GA.P
RP = FC.RP
DRINK, FOOD = FC.DRINK, 1                                               # s_body's indices (health, food, drink, energy)
DRINK_CELL = GA.DRINK_CELL
N_EPS, K_SUB, SIZES, NMAX = int(os.environ.get("EG_EPS", 20)), 8, (1e-4, 3e-4, 1e-3), 420
OUT = HERE / "event_gradients"
_REPLAY, BUF = {}, {}


def replayed(kind, ep):
    """The episode under the kind's rule B, cached (every phase replays the same episodes)."""
    key = (kind, ep.shard, ep.slot)
    if key not in _REPLAY:
        _REPLAY[key] = replay(ep.shard, ep.slot, *((1, 0) if kind == "drink" else (0, 1)))
    return _REPLAY[key]


def replay(shard, slot, extra_drink=0, extra_food=0):
    """FC.replay with the food counter too; extra_food adds to every rise of food, after the game's own step."""
    _, _, reset, step, frame = RP.env_and_render()
    reset_key, env_keys = RP._slot_keys(shard, slot)
    acts = RP.episode_fields(shard, slot)["actions_taken"].numpy()
    _, s = reset(reset_key)
    frames, drink, food, rew, term = [np.asarray(frame(s))], [int(s.player_drink)], [int(s.player_food)], [], []
    for t, a in enumerate(acts):
        _, ns, r, d, _ = step(env_keys[t], s, jnp.int32(a))
        if extra_drink and int(ns.player_drink) > int(s.player_drink):
            ns = ns.replace(player_drink=jnp.minimum(9, s.player_drink + 1 + extra_drink).astype(s.player_drink.dtype))
        if extra_food and int(ns.player_food) > int(s.player_food):
            ns = ns.replace(player_food=jnp.minimum(9, ns.player_food + extra_food).astype(s.player_food.dtype))
        s = ns
        frames.append(np.asarray(frame(s))); drink.append(int(s.player_drink)); food.append(int(s.player_food))
        rew.append(float(r)); term.append(bool(d))
        if bool(d):
            break
    return np.stack(frames), np.array(drink), np.array(food), np.array(rew, np.float32), np.array(term), acts[:len(rew)]


def digit(R, p, v, idx):
    return R["hud"](S2.hud_x(p.float(), v.float()).half())["hud"].reshape(len(p), 16, 10).argmax(-1)[:, idx].cpu().numpy()


def changed_cell(frames, t):
    """The HUD cell (63-80) whose pixels change most from frame t-1 to t."""
    d = np.abs(frames[t].astype(int) - frames[t - 1].astype(int)).reshape(9, 7, 9, 7, 3).mean((1, 3, 4)).reshape(81)
    return 63 + int(np.argmax(d[63:]))


def flat_grad(den, loss, retain=False):
    gs = torch.autograd.grad(loss, list(den.parameters()), retain_graph=retain, allow_unused=True)
    return torch.cat([(g if g is not None else torch.zeros_like(q)).reshape(-1).float() for g, q in zip(gs, den.parameters())])


def episodes_for(kind, L, dl, so):
    idx = DRINK if kind == "drink" else FOOD
    rises = [int((np.diff(L["s_body"][so[e]:so[e + 1], idx].astype(int)) > 0).sum()) for e in range(len(dl))]
    return [e for e in range(len(dl)) if rises[e] >= 3]


def events_of(kind, drink, food):
    if kind == "drink":
        return EV.drink_events(drink, "B")[0]
    return [t for t in range(P, len(food)) if food[t] - food[t - 1] >= 2 and food[t] <= 8]


def collect(model, cfg, R, kind, eps, dl, meta):
    """Phase 1: the events' gradients (unit, bf16, into the preallocated CPU buffer BUF["X"]) and their metadata."""
    den = model.denoiser
    X, cell, n_ep, first = BUF["X"], None, 0, True
    for e in eps:
        if n_ep >= N_EPS or len(meta) >= NMAX:
            break
        ep = dl[e]
        frames, drink, food, rew, term, acts = replayed(kind, ep)
        ts = events_of(kind, drink, food)
        if len(ts) < 2:
            continue
        if kind == "food" and cell is None:                              # the food digit's cell, from the pixels
            cs = [changed_cell(frames, t) for t in ts]
            cell = max(set(cs), key=cs.count)
            print("food cell", cell, "agreement", cs.count(cell) / len(cs), flush=True)
        c_ = DRINK_CELL if kind == "drink" else cell
        st = FC.episode_state(model, cfg, frames, rew, term, acts, e)
        cnt = drink if kind == "drink" else food
        if first:                                                        # the reader's slot for this counter, on real tokens
            Pe = st[1]
            rd = digit(R, Pe.p[0, ts], Pe.v[0, ts], DRINK if kind == "drink" else FOOD)
            print(kind, "reader agrees with the true counter on", float(np.mean(rd == cnt[ts])), flush=True)
            first = False
        for t in ts:
            if len(meta) >= NMAX:
                break
            seed = 1_000_003 * (e + 1) + 7919 * t
            lev = EV.frame_losses(den, cfg, st, e, [t], seed, NOISE=4)
            g = flat_grad(den, lev[0, c_])
            n = float(g.norm())
            X[len(meta)] = (g / (n + 1e-30)).to(torch.bfloat16).cpu()
            meta.append({"kind": kind, "e": e, "t": int(t), "inc": int(cnt[t] - cnt[t - 1]), "prev": int(cnt[t - 1]),
                         "loss": float(lev[0, c_].detach()), "norm": n, "cell": int(c_)})
        del st
        torch.cuda.empty_cache()
        n_ep += 1
        print(kind, e, len(meta), flush=True)
    return cell


def random_grads(model, cfg, meta, dl, X):
    """Phase 2: a random map cell's gradient on each event frame (same noise draws), dotted with every stored event
    gradient in batches; consecutive random cells against each other."""
    den = model.denoiser
    Xs = X                                                               # [N, D] bf16 (a view of the buffer)
    dots, rr, prev, buf, rows = np.zeros((len(meta), len(meta)), np.float32), [], None, [], []
    by_ep = {}
    for i, m in enumerate(meta):
        by_ep.setdefault((m["kind"], m["e"]), []).append(i)

    def flush():
        if not buf:
            return
        B_ = torch.stack(buf).float()                                    # [b, D]
        acc = torch.zeros(len(buf), Xs.shape[0])
        for a in range(0, Xs.shape[1], 1 << 20):
            acc += B_[:, a:a + (1 << 20)] @ Xs[:, a:a + (1 << 20)].float().T
        for r, i in enumerate(rows):
            dots[i] = acc[r].numpy()
        buf.clear(); rows.clear()

    for (kind, e), idxs in by_ep.items():
        ep = dl[e]
        frames, drink, food, rew, term, acts = replayed(kind, ep)
        st = FC.episode_state(model, cfg, frames, rew, term, acts, e)
        prev = None
        for i in idxs:
            m = meta[i]
            seed = 1_000_003 * (e + 1) + 7919 * m["t"]
            rc = int(np.random.default_rng([e, m["t"], 17]).integers(0, 63))
            lev = EV.frame_losses(den, cfg, st, e, [m["t"]], seed, NOISE=4)
            g = flat_grad(den, lev[0, rc])
            g = (g / (g.norm() + 1e-30)).to(torch.bfloat16).cpu()
            if prev is not None:
                rr.append(float((g.float() @ prev.float())))
            prev = g
            buf.append(g); rows.append(i)
            if len(buf) == 16:
                flush()
        del st
        torch.cuda.empty_cache()
    flush()
    return dots, rr                                                      # dots[i, j] = cos(random cell at event i, event j)


def gram(X, den):
    """Phase 3: the events' Gram matrix (cosines, the vectors are unit), whole and per parameter group."""
    Xs = X
    G = GA.groups(den)
    names = [n for n, _ in den.named_parameters()]
    sizes = [q.numel() for _, q in den.named_parameters()]
    offs = np.r_[0, np.cumsum(sizes)]
    key = {n: k for k, items in G.items() for n, _ in items}
    per = {k: torch.zeros(len(X), len(X)) for k in G}
    for n, a, b in zip(names, offs[:-1], offs[1:]):
        for c in range(a, b, 1 << 20):
            xc = Xs[:, c:min(b, c + (1 << 20))].float()
            per[key[n]] += xc @ xc.T
    whole = sum(per.values())
    return whole.numpy(), {k: v.numpy() for k, v in per.items()}


def cosmat(Gm):
    d = np.sqrt(np.clip(np.diag(Gm), 1e-30, None))
    return Gm / d[:, None] / d[None]


def subspace(Gw, meta, kind):
    """Phase 4: per held-out episode, the other episodes' mean direction and top-k subspace for this event, read on the
    held-out episode's consecutive pairs (all from the Gram matrix)."""
    I = [i for i, m in enumerate(meta) if m["kind"] == kind]
    eps = sorted({meta[i]["e"] for i in I})
    out = {k: {"transfer": [], "share": []} for k in (1, 2, 4, 8, 16, 32)}
    mean_cos, raw = [], []
    for e in eps:
        H = [i for i in I if meta[i]["e"] == e]
        O = [i for i in I if meta[i]["e"] != e]
        Goo = Gw[np.ix_(O, O)]
        lam, V = np.linalg.eigh(Goo)
        lam, V = lam[::-1], V[:, ::-1]
        mu = Goo.mean()
        for i in H:
            mean_cos.append(float(Gw[O, i].mean() / np.sqrt(max(mu, 1e-30))))
        for a, b in zip(H[:-1], H[1:]):
            raw.append(float(Gw[a, b]))
            for k in out:
                Vk, lk = V[:, :k], np.clip(lam[:k], 1e-12, None)
                ca = (Vk.T @ Gw[O, a]) / np.sqrt(lk)
                cb = (Vk.T @ Gw[O, b]) / np.sqrt(lk)
                out[k]["transfer"].append(float(ca @ cb / (np.linalg.norm(ca) * np.linalg.norm(cb) + 1e-30)))
                out[k]["share"].append(float(np.linalg.norm(ca)))           # the unit vector's norm inside the subspace
    res = {"pairs": len(raw), "raw_transfer_median": float(np.median(raw)),
           "cos_to_other_episodes_mean_direction_median": float(np.median(mean_cos)),
           "subspace": {str(k): {"transfer_median": float(np.median(v["transfer"])), "transfer_positive_share": float(np.mean(np.array(v["transfer"]) > 0)),
                                 "norm_share_median": float(np.median(v["share"]))} for k, v in out.items()}}
    return res


def step_vectors(X, Gw, meta, kind, a, e):
    """The oracle directions for held-out pair (a, next): the raw gradient, the other episodes' mean, and the
    projection on their top-K_SUB subspace (a combination of their stored gradients)."""
    O = [i for i, m in enumerate(meta) if m["kind"] == kind and m["e"] != e]
    Goo = Gw[np.ix_(O, O)]
    lam, V = np.linalg.eigh(Goo)
    lam, V = lam[::-1][:K_SUB], V[:, ::-1][:, :K_SUB]
    coef = {"mean": np.full(len(O), 1.0 / len(O)), "subspace": V @ ((V.T @ Gw[O, a]) / np.clip(lam, 1e-12, None))}
    Ot = torch.as_tensor(O)
    out = {"raw": X[a].float()}
    for k, c in coef.items():
        v = torch.zeros(X.shape[1])
        ct = torch.as_tensor(c, dtype=torch.float32)
        for s in range(0, X.shape[1], 1 << 21):
            v[s:s + (1 << 21)] = ct @ X[Ot, s:s + (1 << 21)].float()
        out[k] = v / (v.norm() + 1e-30)
    return out


def oracle(model, cfg, R, X, Gw, meta, dl, kind):
    """Phase 5: one step from P1.5 along each direction, read at the held-out episode's next event."""
    den = model.denoiser
    params = list(den.parameters())
    start = [q.detach().clone() for q in params]
    sizes = [q.numel() for q in params]
    gkey = {n: k for k, items in GA.groups(den).items() for n, _ in items}
    gof = [gkey[n] for n, _ in den.named_parameters()]                  # each parameter's group
    offs = np.r_[0, np.cumsum(sizes)]
    wn = {}
    for q, g in zip(start, gof):
        wn[g] = wn.get(g, 0.0) + float((q.float() ** 2).sum())
    wn = {g: v ** 0.5 for g, v in wn.items()}

    def per_group(v):
        """v rescaled so each group's part has that group's weight norm (times the step size later)."""
        vn = {}
        for g, a, b in zip(gof, offs[:-1], offs[1:]):
            vn[g] = vn.get(g, 0.0) + float((v[a:b] ** 2).sum())
        out = v.clone()
        for g, a, b in zip(gof, offs[:-1], offs[1:]):
            out[a:b] *= wn[g] / (vn[g] ** 0.5 + 1e-30)
        return out
    idx = DRINK if kind == "drink" else FOOD
    rec = []
    I = [i for i, m in enumerate(meta) if m["kind"] == kind]
    for e in sorted({meta[i]["e"] for i in I}):
        H = [i for i in I if meta[i]["e"] == e]
        ep = dl[e]
        frames, drink, food, rew, term, acts = replayed(kind, ep)
        st = FC.episode_state(model, cfg, frames, rew, term, acts, e)
        T = len(frames) - 1
        for a, b in zip(H[:-1], H[1:]):
            mb = meta[b]
            t = mb["t"]
            c_ = mb["cell"]
            vecs = {k: per_group(v) for k, v in step_vectors(X, Gw, meta, kind, a, e).items()}
            blk0 = P + ((t - P) // EV.BLOCK) * EV.BLOCK
            tsn = [x for x in range(blk0, min(blk0 + EV.BLOCK, T + 1)) if x != t]
            sn, sb_ = 1_000_003 * (e + 1) + 7919 * t + 5, 1_000_003 * (e + 1) + 7919 * t + 6
            row = {"e": e, "t": meta[a]["t"], "t_next": t, "inc_next": mb["inc"], "prev_next": mb["prev"]}

            def read():
                with torch.no_grad():
                    nxt = EV.frame_losses(den, cfg, st, e, [t], sn, NOISE=4)[0]
                    blk = EV.frame_losses(den, cfg, st, e, tsn, sb_, NOISE=4) if tsn else None
                    dr = np.stack([digit(R, *C4.samples(model, cfg, st, e, [t], k), idx) for k in range(FC.DRAWS)], 1)[0]
                return nxt, blk, [int(x) - mb["prev"] for x in dr]
            nxt0, blk0_, inc0 = read()
            row["none"] = {"event_loss": float(nxt0[c_]), "increments_drawn": inc0}
            for name, v in vecs.items():
                for sz in SIZES:
                    with torch.no_grad():
                        off = 0
                        for q, s0, n in zip(params, start, sizes):
                            q.copy_(s0 - sz * v[off:off + n].view_as(q).to(q.device, q.dtype)); off += n
                    nxt, blk, inc = read()
                    other = [x for x in range(81) if x != c_]
                    row[f"{name}_{sz}"] = {"event_loss_change": float(nxt[c_] - nxt0[c_]),
                                           "other_cells_change": float((nxt[other] - nxt0[other]).mean()),
                                           "block_cells_change": float((blk[:, :81] - blk0_[:, :81]).mean()) if blk is not None else None,
                                           "increments_drawn": inc}
            with torch.no_grad():
                for q, s0 in zip(params, start):
                    q.copy_(s0)
            rec.append(row)
        del st
        torch.cuda.empty_cache()
        print("oracle", kind, e, len(rec), flush=True)
    return rec


def summarise_oracle(rec):
    out = {}
    for key in [k for k in rec[0] if k not in ("e", "t", "t_next", "inc_next", "prev_next")]:
        true = [np.mean(np.array(r[key]["increments_drawn"]) == r["inc_next"]) for r in rec]
        o = {"true_increment_drawn_share": float(np.mean(true))}
        if key != "none":
            o.update({"event_loss_change_median": float(np.median([r[key]["event_loss_change"] for r in rec])),
                      "event_loss_falls_share": float(np.mean([r[key]["event_loss_change"] < 0 for r in rec])),
                      "other_cells_change_median": float(np.median([r[key]["other_cells_change"] for r in rec])),
                      "block_cells_change_median": float(np.median([r[key]["block_cells_change"] for r in rec if r[key]["block_cells_change"] is not None]))})
        out[key] = o
    return out


def main():
    model, cfg = AI.load(C5.CK); model.requires_grad_(False).eval()
    EV._MEM["model"] = model
    R = S2.load_readers(model, cfg)
    den = model.denoiser
    for q in den.parameters():
        q.requires_grad_(True)
    OUT.mkdir(exist_ok=True)
    L = dict(np.load(S.LABELS / "s0_dev_labels.npz"))
    so = np.r_[0, np.cumsum(L["ep_T"] + 1)]
    dl = S.episodes(L)
    t0 = time.time()
    BUF["X"] = torch.empty((NMAX, sum(q.numel() for q in den.parameters())), dtype=torch.bfloat16)
    meta = []
    food_cell = None
    for kind in ("drink", "food"):
        c = collect(model, cfg, R, kind, episodes_for(kind, L, dl, so), dl, meta)
        food_cell = c if kind == "food" else food_cell
    X = BUF["X"][:len(meta)]
    print("phase 1", len(meta), f"{time.time() - t0:.0f} s", flush=True)
    rand_dots, rr = random_grads(model, cfg, meta, dl, X)
    print("phase 2", f"{time.time() - t0:.0f} s", flush=True)
    Gw, Gg = gram(X, den)
    np.savez(OUT / "gram.npz", whole=Gw, rand_dots=rand_dots, rr=np.array(rr), **{f"group_{k}": v for k, v in Gg.items()})
    (OUT / "meta.json").write_text(json.dumps(meta) + "\n")
    print("phase 3", f"{time.time() - t0:.0f} s", flush=True)
    C = cosmat(Gw)
    kinds = np.array([m["kind"] for m in meta]); epi = np.array([m["e"] for m in meta])
    res = {"events": {k: int((kinds == k).sum()) for k in ("drink", "food")}, "food_cell": food_cell, "stiffness": {}, "subspace": {}}
    for k in ("drink", "food"):
        I = np.where(kinds == k)[0]
        cons = [C[a, b] for a, b in zip(I[:-1], I[1:]) if epi[a] == epi[b]]
        same = [C[a, b] for a in I for b in I if a < b and epi[a] == epi[b]]
        diff = [C[a, b] for a in I for b in I if a < b and epi[a] != epi[b]]
        rnd_same = [rand_dots[a, b] for a in I for b in I if a != b and epi[a] == epi[b]]
        rnd_own = [rand_dots[a, a] for a in I]
        rnd_next = [rand_dots[a, b] for a, b in zip(I[:-1], I[1:]) if epi[a] == epi[b]]
        st_ = {"consecutive": float(np.median(cons)), "same_episode": float(np.median(same)), "different_episodes": float(np.median(diff)),
               "random_cell_vs_event_same_episode": float(np.median(rnd_same)), "random_cell_vs_its_own_frames_event": float(np.median(rnd_own)),
               "random_cell_vs_next_event": float(np.median(rnd_next))}
        for gk, Gm in Gg.items():
            Cg = cosmat(Gm)
            st_.setdefault("consecutive_by_group", {})[gk] = float(np.median([Cg[a, b] for a, b in zip(I[:-1], I[1:]) if epi[a] == epi[b]]))
            st_.setdefault("different_episodes_by_group", {})[gk] = float(np.median([Cg[a, b] for a in I for b in I if a < b and epi[a] != epi[b]]))
        res["stiffness"][k] = st_
        res["subspace"][k] = subspace(Gw, meta, k)
    Id, If = np.where(kinds == "drink")[0], np.where(kinds == "food")[0]
    res["stiffness"]["drink_vs_food"] = float(np.median(C[np.ix_(Id, If)]))
    res["stiffness"]["random_vs_random_consecutive"] = float(np.median(rr)) if rr else None
    (HERE / "event_gradients.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1), flush=True)
    for kind in ("drink", "food"):
        rec = oracle(model, cfg, R, X, Gw, meta, dl, kind)
        (OUT / f"oracle_{kind}.json").write_text(json.dumps(rec) + "\n")
        res["oracle_" + kind] = summarise_oracle(rec)
        (HERE / "event_gradients.json").write_text(json.dumps(res, indent=1) + "\n")
        print(json.dumps(res["oracle_" + kind], indent=1), flush=True)
    print("done", f"{time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
