"""A: support-v2's players in worlds that outlive a life (PLAN.md). Usage: python persistent.py -> run/persistent.json"""
import json
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import laws as Lw                                                       # noqa: E402  (also puts d4_mamba_jepa on the path)
from craftax.craftax_classic.constants import BlockType                 # noqa: E402
from expert.ppo_expert import ScannedRNN, load_expert                    # noqa: E402

PARAMS = str(Lw.ROOT / "d4_mamba_jepa/artifacts/expert/ppo_expert_v2.msgpack")
LAYER, BUDGET, WORLDS, SEED, K = 512, 5000, 128, 20261217, 64
EPS = (0.1, 0.25, 0.5, 1.0)
BINS = jnp.array([8, 64, 256])                                          # gaps 1-8, 9-64, 65-256, 257+
RR, CC = jnp.arange(64)[:, None], jnp.arange(64)[None, :]


def view(p):
    return (jnp.abs(RR - p[0]) <= 3) & (jnp.abs(CC - p[1]) <= 4)


def cause(s):
    p = s.player_position
    near = lambda m: ((jnp.abs(m.position - p).sum(-1) <= 1) & m.mask).any()
    seen = lambda m: ((jnp.abs(m.position[:, 0] - p[0]) <= 3) & (jnp.abs(m.position[:, 1] - p[1]) <= 4) & m.mask).any()
    lava = s.map[p[0], p[1]] == BlockType.LAVA.value
    needs = (s.player_food <= 0) | (s.player_drink <= 0) | (s.player_energy <= 0)
    return jnp.select([lava, near(s.zombies), seen(s.skeletons) | seen(s.arrows), needs], [1, 2, 3, 4], 5)


def run(eps, key):
    env, params = Lw.LawEnv(), Lw.standard()
    network, net_params, _ = load_expert(PARAMS, obs_dim=int(env.observation_space(params).shape[0]),
                                         action_dim=17, layer_size=LAYER)
    n = WORLDS
    reset_keys = jax.random.split(jax.random.fold_in(key, 0), n)
    obs, s0 = jax.vmap(env.reset, in_axes=(0, None))(reset_keys, params)
    spawn, init_map = s0.player_position, s0.map

    def per_env(s, s_prev_map, c, died, t):
        """Bookkeeping for one world after its step (and respawn). c: carried per-world arrays."""
        life = c["life"] + died
        pos = s.player_position
        v = view(pos)
        enter = v & (~view(c["prev_pos"]) | died | (t == 0))
        gap = t - c["seen_t"]
        never = c["seen_t"] < 0
        this = (c["seen_life"] == life) & ~never
        earlier = (c["seen_life"] < life) & ~never
        b = jnp.digitize(gap, BINS, right=True)                           # 0..3
        counts = jnp.concatenate([(enter & never).sum()[None],
                                  jnp.stack([(enter & this & (b == i)).sum() for i in range(4)]),
                                  jnp.stack([(enter & earlier & (b == i)).sum() for i in range(4)])])
        chg_life = jnp.where(s.map != s_prev_map, c["life"], c["chg_life"])
        differs = s.map != c["init_map"]
        ch_earlier = (v & differs & (chg_life >= 0) & (chg_life < life)).sum()
        ch_this = (v & differs & (chg_life == life)).sum()
        dpos, dn = c["deaths"], c["n_deaths"]
        valid = jnp.arange(K) < dn
        cheb = jnp.maximum(jnp.abs(dpos[:, 0] - pos[0]), jnp.abs(dpos[:, 1] - pos[1]))
        ddist = jnp.where(valid, cheb, 999).min()
        dview = (valid & (jnp.abs(dpos[:, 0] - pos[0]) <= 3) & (jnp.abs(dpos[:, 1] - pos[1]) <= 4)).any()
        c2 = dict(c, life=life, prev_pos=pos, chg_life=chg_life,
                  seen_t=jnp.where(v, t, c["seen_t"]), seen_life=jnp.where(v, life, c["seen_life"]).astype(jnp.int16))
        out = dict(life=life.astype(jnp.int16), enter=counts.astype(jnp.int16), ch_earlier=ch_earlier.astype(jnp.int16),
                   ch_this=ch_this.astype(jnp.int16), ddist=ddist.astype(jnp.int16), dview=dview)
        return c2, out

    carry0 = dict(life=jnp.zeros(n, jnp.int32), prev_pos=spawn, seen_t=jnp.full((n, 64, 64), -1, jnp.int32),
                  seen_life=jnp.full((n, 64, 64), -1, jnp.int16), chg_life=jnp.full((n, 64, 64), -1, jnp.int32),
                  init_map=init_map, deaths=jnp.zeros((n, K, 2), jnp.int32), n_deaths=jnp.zeros(n, jnp.int32))

    @jax.jit
    def scan(obs, s, carry, key):
        hidden = ScannedRNN.initialize_carry(n, LAYER)

        def body(c, xs):
            hidden, s, obs, done_prev, carry = c
            k, t = xs
            ka, kn, ku, sk = jax.random.split(k, 4)
            hidden, logits, _ = network.apply(net_params, hidden, (obs[None], done_prev[None]))
            act = jnp.where(jax.random.uniform(ku, (n,)) < eps, jax.random.randint(kn, (n,), 0, 17),
                            jax.random.categorical(ka, logits[0]))
            obs1, s1, _, _, _ = jax.vmap(env.step, in_axes=(0, 0, 0, None))(jax.random.split(sk, n), s, act, params)
            died = jax.vmap(Lw.dead)(s1)
            why = jax.vmap(cause)(s1)
            ach = s1.achievements.sum(-1)
            lpos = s1.player_position
            # record the death, then respawn
            idx = jnp.minimum(carry["n_deaths"], K - 1)
            deaths = carry["deaths"].at[jnp.arange(n), idx].set(jnp.where(died[:, None], lpos, carry["deaths"][jnp.arange(n), idx]))
            carry = dict(carry, deaths=deaths, n_deaths=carry["n_deaths"] + died)
            sr = jax.vmap(Lw.respawn)(s1, s0, spawn)
            s2 = jax.tree.map(lambda a, b: jnp.where(died.reshape((-1,) + (1,) * (a.ndim - 1)), b, a), s1, sr)
            obs2 = jnp.where(died[:, None], jax.vmap(env.get_obs)(s2), obs1)
            carry, out = jax.vmap(per_env, in_axes=(0, 0, 0, 0, None))(s2, s.map, carry, died, t)
            out.update(died=died, why=jnp.where(died, why, 0).astype(jnp.int8), ach=jnp.where(died, ach, -1).astype(jnp.int8),
                       light=s2.light_level.astype(jnp.float16))
            return (hidden, s2, obs2, died, carry), out

        keys = jax.random.split(key, BUDGET)
        (_, s, _, _, carry), out = jax.lax.scan(body, (hidden, s, obs, jnp.zeros(n, bool), carry),
                                                (keys, jnp.arange(BUDGET)))
        return out, carry, s

    out, carry, s = scan(obs, s0, carry0, jax.random.fold_in(key, 1))
    death_from_spawn = np.abs(np.asarray(carry["deaths"]) - np.asarray(spawn)[:, None]).max(-1)
    return jax.tree.map(np.asarray, out), np.asarray(carry["n_deaths"]), death_from_spawn


def summarize(out, n_deaths, dfs):
    life, enter = out["life"].astype(int), out["enter"].astype(float)      # [T, N], [T, N, 9]
    later = life >= 1
    res = {"worlds": int(life.shape[1]), "lives_per_world": float((n_deaths + 1).mean()),
           "lives_per_world_quartiles": np.percentile(n_deaths + 1, [25, 50, 75]).tolist()}
    names = ["never", "this_1_8", "this_9_64", "this_65_256", "this_257+", "earlier_1_8", "earlier_9_64",
             "earlier_65_256", "earlier_257+"]
    for tag, sel in (("first_life", ~later), ("later_lives", later)):
        tot = enter[sel].sum(0)
        res[f"entering_{tag}"] = {k: float(v / tot.sum()) for k, v in zip(names, tot)}
        res[f"frames_{tag}"] = int(sel.sum())
    ce = out["ch_earlier"].astype(int)
    res["later_frames_with_earlier_change_in_view"] = float((ce[later] > 0).mean())
    res["later_mean_earlier_changes_in_view"] = float(ce[later].mean())
    res["first_life_frames_with_own_change_in_view"] = float((out["ch_this"][~later] > 0).mean())
    # lives: length, achievements at death, cause; death-site revisits in later lives
    lengths, ach, why, revisit, first_seen, min_dist, by_light = {}, [], [], [], [], [], {"day": [], "night": []}
    T, N = life.shape
    for w in range(N):
        L = life[:, w]
        for k in range(L.max() + 1):
            idx = np.flatnonzero(L == k)
            g = "1" if k == 0 else "2" if k == 1 else "3+"
            lengths.setdefault(g, []).append(len(idx))
            if k >= 1:
                by_light["day" if out["light"][idx[0], w] >= 0.5 else "night"].append(len(idx))
            if k >= 1:
                dv = out["dview"][idx, w]
                revisit.append(bool(dv.any()))
                if dv.any():
                    first_seen.append(int(np.argmax(dv)))
                min_dist.append(int(out["ddist"][idx, w].min()))
        d = np.flatnonzero(out["died"][:, w])
        ach += out["ach"][d, w].tolist(); why += out["why"][d, w].tolist()
    res["life_length_mean"] = {g: float(np.mean(v)) for g, v in lengths.items()}
    res["lives_counted"] = {g: len(v) for g, v in lengths.items()}
    res["later_life_length_by_start_light"] = {g: [float(np.mean(v)) if v else None, len(v)] for g, v in by_light.items()}
    res["achievements_at_death_mean"] = float(np.mean(ach)) if ach else None
    res["death_cause_share"] = {n: float(np.mean(np.asarray(why) == i)) for i, n in
                                enumerate(["", "lava", "zombie_adjacent", "skeleton_or_arrow", "needs_at_zero", "other"]) if i}
    res["later_lives_seeing_an_earlier_death_site"] = float(np.mean(revisit)) if revisit else None
    res["steps_to_first_sight_median"] = float(np.median(first_seen)) if first_seen else None
    res["later_lives_within_1_of_death_site"] = float(np.mean(np.asarray(min_dist) <= 1)) if min_dist else None
    valid = np.concatenate([dfs[w, :min(n_deaths[w], K)] for w in range(N)])
    res["death_site_distance_from_spawn_quartiles"] = np.percentile(valid, [25, 50, 75]).tolist() if len(valid) else None
    return res


def main():
    res = {}
    for i, eps in enumerate(EPS):
        t0 = time.time()
        out, nd, dfs = run(eps, jax.random.PRNGKey(SEED + i))
        res[f"eps_{eps}"] = summarize(out, nd, dfs)
        res[f"eps_{eps}"]["seconds"] = time.time() - t0
        print(f"eps {eps}: {json.dumps(res[f'eps_{eps}'])}", flush=True)
    (HERE / "run").mkdir(exist_ok=True)
    (HERE / "run/persistent.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
