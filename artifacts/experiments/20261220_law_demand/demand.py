"""Stage A (PLAN.md): how much each Classic law demands memory, model-free.

Persistent worlds (corrected respawn, 20261217_memory_design_review) played by the corpus's players (Phase 2 collect.py's
scan). Per step and per varied law k, the counterfactual next state with only law k standard (same state, action and
key; day length: the current phase advanced at the standard rate). Pairs whose symbolic observations differ are
rendered and encoded by AP1's frozen periphery / lighting encoders; the stake is the per-element mean squared token
difference. Usage:

    PYTHONPATH=. JAX_PLATFORMS=cpu python demand.py run all21|yields [--smoke]
    python demand.py summary
"""

import json
import sys
import time
from importlib import import_module
from pathlib import Path
import numpy as np
import jax
import jax.numpy as jnp

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUT = HERE / "run"
S = import_module("artifacts.experiments.20261217_revision_design.replay")
from craftax.craftax_classic.renderer import make_craftax_pixel_renderer  # noqa: E402

P, L, old, env = S.P, S.L, S.old, S.env
GRID = old.R.GRID
NAMES = list(L.LAWS)                                                     # the 21 laws, laws.py order
DAY = NAMES.index("day_length")
CF = [k for k in NAMES if k != "day_length"]                             # counterfactual through env.step
SPAWN = [k for k in NAMES if k.startswith("spawn")]
VARIED = {"all21": NAMES, "yields": ["water_drink", "cow_food", "plant_food"]}
N, T, B = 24, 5000, 40
WINDOW = 4                                                               # AP1 denoiser temporal_window
image = make_craftax_pixel_renderer(7)


def observe(s):                                                          # Phase 2 collect.py's frame
    return jnp.clip(jnp.round(image(s)), 0, 255).astype(jnp.uint8)


def draws(cond, batch):
    gen = np.random.default_rng([20261220, list(VARIED).index(cond), batch])
    return [{k: GRID[k][gen.integers(len(GRID[k]))] for k in VARIED[cond]} for _ in range(N)]


def encoder():
    import torch
    from saccade import model as M
    ck = torch.load(ROOT / "artifacts/saccade_ap1/p1_world1/ckpt_10.pt", map_location="cpu", weights_only=False, mmap=True)
    m = M.M0(ck["cfg"]).eval()
    m.load_state_dict(ck["model"])
    per = m.perception.to("cuda").requires_grad_(False)

    def enc(frames):                                                     # uint8 [n, 63, 63, 3] -> p [n, 81, 16], v [n, 8]
        out_p, out_v = [], []
        with torch.no_grad():
            for a in range(0, len(frames), 512):
                p, v = per.periphery(torch.as_tensor(frames[a:a + 512], device="cuda")[None])
                out_p.append(p[0].float().cpu().numpy())
                out_v.append(v[0].float().cpu().numpy())
        return np.concatenate(out_p), np.concatenate(out_v)
    return enc


def main(cond, batch, smoke):
    net, w, _ = P.load_expert(P.PARAMS, obs_dim=int(env.observation_space(L.standard()).shape[0]), action_dim=17,
                              layer_size=P.LAYER)
    rules = draws(cond, batch)
    params = L.stack(rules)
    std = L.standard()
    cf = [k for k in CF if k in VARIED[cond]]
    cparams = jax.tree.map(lambda *xs: jnp.stack(xs), *[params.replace(**{k: jnp.broadcast_to(getattr(std, k), (N,))})
                                                         for k in cf])
    eps = jnp.asarray(np.repeat([0.1, 0.25, 0.5, 1.0], [13, 5, 3, 3]).astype("f"))
    key = jax.random.PRNGKey(20261220 + 1000 * list(VARIED).index(cond) + batch)
    _, orig = jax.vmap(env.reset)(jax.random.split(jax.random.fold_in(key, 0), N), params)

    @jax.jit
    def run(start, keys):
        def step(c, x):
            h, s, o, first = c
            ka, kn, ku, sk = jax.random.split(x, 4)
            h, policy, _ = net.apply(w, h, (o[None], first[None]))
            a = jnp.where(jax.random.uniform(ku, (N,)) < eps, jax.random.randint(kn, (N,), 0, 17),
                          jax.random.categorical(ka, policy[0]))
            sks = jax.random.split(sk, N)
            obs, z, _, _, _ = jax.vmap(env.step)(sks, s, a, params)
            alt = jax.vmap(lambda p: jax.vmap(env.step)(sks, s, a, p)[0])(cparams)        # [K, N, obs]
            flags = (jnp.abs(alt - obs[None]) > 1e-6).any(-1)
            dead = jax.vmap(L.dead)(z)
            nxt = old.choose(dead, jax.vmap(old.restart)(z, orig, orig.player_position), z)
            newobs = jnp.where(dead[:, None], jax.vmap(env.get_obs)(nxt), obs)
            return (h, nxt, newobs, dead), (s, z, a, sks, dead, flags)
        return jax.lax.scan(step, start, keys)

    @jax.jit
    def again(s, a, k, p):                                               # one counterfactual step per pair
        return jax.vmap(env.step)(k, s, a, p)[1]

    frames = jax.jit(jax.vmap(observe))
    enc = encoder()
    L_true = np.array([r.get("day_length", 300) for r in rules], dtype=np.float64)
    h = P.ScannedRNN.initialize_carry(N, P.LAYER)
    state = (h, orig, jax.vmap(env.get_obs)(orig), jnp.zeros(N, bool))
    steps = 400 if smoke else T
    keys = jax.random.split(jax.random.fold_in(key, 1), steps)
    life = np.zeros(N, int)
    ev = {k: [] for k in ("lane", "t", "law", "stake_p", "stake_v", "cells", "life")}
    lives = np.zeros((N, steps), np.int32)
    tic = time.monotonic()
    for lo in range(0, steps, B):
        state, (ss, zz, aa, kk, dd, ff) = run(state, keys[lo:lo + B])
        dd, ff = np.asarray(dd), np.asarray(ff)                          # [B, N], [B, K, N]
        lives[:, lo:lo + B] = (life[:, None] + np.vstack([np.zeros((1, N), int), dd.cumsum(0)[:-1]]).T)
        flat = lambda q: q.reshape(B * N, *q.shape[2:])
        zf = jax.tree.map(flat, zz)
        truth = np.asarray(frames(zf))                                   # next frame of every (t, n), t-major
        tp, tv = enc(truth)
        # counterfactual pairs: law-k steps, then day length (light only)
        tb, kb, nb = np.nonzero(ff)
        pairs = []
        if len(tb):
            pad = (len(tb) + 127) // 128 * 128
            ix = np.resize(np.arange(len(tb)), pad)
            sel = lambda q: q[tb[ix], nb[ix]]
            pp = jax.tree.map(lambda q: q[kb[ix], nb[ix]], cparams)
            alt = again(jax.tree.map(sel, ss), aa[tb[ix], nb[ix]], kk[tb[ix], nb[ix]], pp)
            af = np.asarray(frames(alt))[:len(tb)]
            pairs.append((tb * N + nb, np.array([NAMES.index(cf[k]) for k in kb]), af))
        tt, nn = np.nonzero(np.broadcast_to(L_true[None] != 300, (B, N)))
        if len(tt):
            ts = np.asarray(ss.timestep)[tt, nn].astype(np.float64)
            light = 1 - np.abs(np.cos(np.pi * ((ts / L_true[nn]) % 1 + 1 / 300 + 0.3))) ** 3
            z2 = jax.tree.map(lambda q: q[tt, nn], zz)
            z2 = z2.replace(light_level=jnp.asarray(light, jnp.float32))
            pairs.append((tt * N + nn, np.full(len(tt), DAY), np.asarray(frames(z2))))
        for row, law, af in pairs:
            ap, av = enc(af)
            sp = ((ap - tp[row]) ** 2).mean((1, 2))
            sv = ((av - tv[row]) ** 2).mean(1)
            cells = (((ap - tp[row]) ** 2).mean(2) > 1e-4).sum(1)
            t_loc, lane = np.divmod(row, N)
            for k, v in zip(("lane", "t", "law", "stake_p", "stake_v", "cells", "life"),
                            (lane, lo + t_loc, law, sp, sv, cells, lives[lane, lo + t_loc])):
                ev[k].append(np.asarray(v))
        life += dd.sum(0)
        if lo == 0 or (lo + B) % 1000 == 0:
            print(cond, batch, lo + B, int(life.sum()), sum(len(x) for x in ev["t"]), round(time.monotonic() - tic, 1),
                  flush=True)
    out = {k: np.concatenate(v) if v else np.zeros(0) for k, v in ev.items()}
    np.savez_compressed(OUT / f"{'smoke_' if smoke else ''}{cond}{batch}.npz", lives=lives, steps=steps,
                        rules=json.dumps([{k: float(v) for k, v in r.items()} for r in rules]), **out)




def label(g):
    """Replay corpus batch g (corpus.py) with its keys and recorded actions, checking every position against the archive;
    per step and selected law, the counterfactual stake per cell, keyed by the corpus frame it targets."""
    CO = import_module("artifacts.experiments.20261220_law_demand.corpus")
    meta = dict(np.load(CO.DATA / f"meta{g}.npz"))
    rules = json.loads((CO.DATA / f"batch{g}.json").read_text())["rules"]
    params = L.stack(rules)
    std = L.standard()
    cf = list(CO.LAWSET)
    cparams = jax.tree.map(lambda *xs: jnp.stack(xs), *[params.replace(**{k: jnp.broadcast_to(getattr(std, k), (N,))})
                                                         for k in cf])
    key = jax.random.PRNGKey(21826010 + g)                               # collect.py's scheme
    _, orig = jax.vmap(env.reset)(jax.random.split(jax.random.fold_in(key, 0), N), params)
    keys = jax.random.split(jax.random.fold_in(key, 1), T)
    dense = meta["valid"] & ~meta["done"] & ~meta["final"]
    pos = [np.flatnonzero(dense[j]) for j in range(N)]
    assert all(len(q) == T for q in pos)
    act = np.stack([meta["act"][j, pos[j]] for j in range(N)], 1)        # [T, N]

    @jax.jit
    def run(s, ks, aa):
        def step(s, x):
            k, a = x
            sks = jax.random.split(jax.random.split(k, 4)[3], N)
            obs, z, _, _, _ = jax.vmap(env.step)(sks, s, a, params)
            alt = jax.vmap(lambda p: jax.vmap(env.step)(sks, s, a, p)[0])(cparams)
            flags = (jnp.abs(alt - obs[None]) > 1e-6).any(-1)
            dead = jax.vmap(L.dead)(z)
            nxt = old.choose(dead, jax.vmap(old.restart)(z, orig, orig.player_position), z)
            return nxt, (s, z, sks, dead, flags)
        return jax.lax.scan(step, s, (ks, aa))

    @jax.jit
    def again(s, a, k, p):
        return jax.vmap(env.step)(k, s, a, p)[1]

    frames = jax.jit(jax.vmap(observe))
    enc = encoder()
    ev = {k: [] for k in ("lane", "t", "law", "stake_p", "stake_v", "cells", "life", "frame")}
    s, life = orig, np.zeros(N, int)
    lives = np.zeros((N, T), np.int32)
    for lo in range(0, T, B):
        s, (ss, zz, kk, dd, ff) = run(s, keys[lo:lo + B], jnp.asarray(act[lo:lo + B]))
        dd, ff = np.asarray(dd), np.asarray(ff)
        p0 = np.asarray(ss.player_position)
        for j in range(N):
            assert np.array_equal(p0[:, j], meta["pos"][j, pos[j][lo:lo + B]]), (g, j, lo)
        lives[:, lo:lo + B] = (life[:, None] + np.vstack([np.zeros((1, N), int), dd.cumsum(0)[:-1]]).T)
        tb, kb, nb = np.nonzero(ff)
        if len(tb):
            pad = (len(tb) + 127) // 128 * 128
            ix = np.resize(np.arange(len(tb)), pad)
            sel = lambda q: q[tb[ix], nb[ix]]
            alt = again(jax.tree.map(sel, ss), jnp.asarray(act[lo:lo + B])[tb[ix], nb[ix]], kk[tb[ix], nb[ix]],
                        jax.tree.map(lambda q: q[kb[ix], nb[ix]], cparams))
            af = np.asarray(frames(alt))[:len(tb)]
            tf = np.asarray(frames(jax.tree.map(sel, zz)))[:len(tb)]
            ap, av = enc(af)
            tp, tv = enc(tf)
            d = (ap - tp) ** 2
            for k_, v in zip(ev, (nb, lo + tb, np.array([NAMES.index(cf[k]) for k in kb]), d.mean((1, 2)),
                                  ((av - tv) ** 2).mean(1), d.mean(2).astype(np.float16), lives[nb, lo + tb],
                                  np.array([pos[n][lo + t] + 1 for t, n in zip(tb, nb)]))):
                ev[k_].append(np.asarray(v))
        life += dd.sum(0)
        if lo == 0 or (lo + B) % 1000 == 0:
            print("label", g, lo + B, int(life.sum()), sum(len(x) for x in ev["t"]), flush=True)
    out = {k: np.concatenate(v) for k, v in ev.items()}
    np.savez_compressed(OUT / f"label{g}.npz", lives=lives, steps=T, rules=json.dumps(rules),
                        varied=np.array([bool(r) for r in rules]), **out)


def classify(lane, t, law, life):
    """Evidence class per event: the latest earlier visible event of the same law in that world (window <= 4 steps,
    same life, earlier life only, none)."""
    cls = np.full(len(t), 3)                                             # 0 window, 1 life, 2 earlier life, 3 none
    order = np.lexsort((t, law, lane))
    prev = {}
    for i in order:
        key = (lane[i], law[i])
        if key in prev:
            pt, pl = prev[key]
            cls[i] = 0 if t[i] - pt <= WINDOW else 1 if life[i] == pl else 2
        if not (key in prev and prev[key][0] == t[i]):
            prev[key] = (t[i], life[i])
    return cls


def tally(cond):
    rows = []
    for f in sorted(OUT.glob(f"{cond}[0-9].npz")):
        z = np.load(f)
        rules = json.loads(str(z["rules"]))
        law, lane = z["law"].astype(int), z["lane"].astype(int)
        stake = z["stake_p"] + z["stake_v"]
        scale = np.ones(len(law))
        for k in SPAWN:                                                  # expected-prediction stake of a chance law
            i = NAMES.index(k)
            dp = np.array([abs(r.get(k, L.LAWS[k][0]) - L.LAWS[k][0]) for r in rules])
            scale[law == i] = dp[lane[law == i]]
        vis = stake > 0
        cls = classify(lane[vis], z["t"][vis].astype(int), law[vis], z["life"][vis].astype(int))
        later = [(n, l) for n in range(N) for l in range(1, int(z["lives"][n].max()) + 1)]
        rows.append(dict(law=law[vis], cls=cls, stake=(stake * scale)[vis], lane=lane[vis] + 100 * len(rows),
                         life=z["life"][vis].astype(int), positions=N * int(z["steps"]), later=len(later)))
    cat = {k: np.concatenate([r[k] for r in rows]) for k in ("law", "cls", "stake", "lane", "life")}
    return cat, sum(r["positions"] for r in rows), sum(r["later"] for r in rows)


def summary():
    ref = 0.00677                                                        # pilot's held-out periphery flow error (Codex)
    res = {}
    for cond in VARIED:
        cat, pos, later = tally(cond)
        if not pos:
            continue
        per = {}
        for i, name in enumerate(NAMES):
            m = cat["law"] == i
            if not m.any():
                continue
            per[name] = {c: {"events_per_1k": float(1000 * (m & (cat["cls"] == j)).sum() / pos),
                             "stake_per_position": float(cat["stake"][m & (cat["cls"] == j)].sum() / pos)}
                         for j, c in enumerate(("window", "life", "earlier_life", "none"))}
            per[name]["memory_stake"] = per[name]["life"]["stake_per_position"] + per[name]["earlier_life"]["stake_per_position"]
        early = cat["cls"] == 2
        lives_hit = len({(a, b) for a, b in zip(cat["lane"][early], cat["life"][early])})
        res[cond] = {"positions": pos, "laws": per, "later_lives": later, "later_lives_with_earlier_life_event": lives_hit,
                     "memory_stake": sum(v["memory_stake"] for v in per.values()),
                     "earlier_life_stake": sum(v["earlier_life"]["stake_per_position"] for v in per.values())}
        res[cond]["memory_share_of_reference"] = res[cond]["memory_stake"] / ref
    if "all21" in res:
        ranked = sorted(res["all21"]["laws"].items(), key=lambda kv: -kv[1]["memory_stake"])
        total, run_, chosen = res["all21"]["memory_stake"], 0.0, []
        for name, v in ranked:
            if run_ >= 0.9 * total:
                break
            chosen.append(name)
            run_ += v["memory_stake"]
        res["selection"] = {"laws": chosen, "covered": run_ / total,
                            "ranked": [(n, v["memory_stake"]) for n, v in ranked]}
    (HERE / "demand.json").write_text(json.dumps(res, indent=1) + "\n")
    return res


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    if sys.argv[1] == "run":
        for b in ([0] if "--smoke" in sys.argv else [0, 1]):
            main(sys.argv[2], b, "--smoke" in sys.argv)
    elif sys.argv[1] == "label":
        for g in map(int, sys.argv[2:]):
            label(g)
    else:
        print(json.dumps(summary(), indent=1))
