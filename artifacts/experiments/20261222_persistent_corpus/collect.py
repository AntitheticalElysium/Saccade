"""The persistent Craftax corpus (PLAN.md): worlds that outlive the player, each with its own rules, in the loader's store
format (artifacts/craftax_support_v2's), one shard per batch of 24 worlds, one entry per life.

A world: terrain, plants, laws and time last; at a death the body restarts at home from the world's first body, creatures
cleared (20261217_memory_design_review base.restart). Nothing can be placed on the home cell (EYE_AND_MEMORY.md, Home
stays clear): the command is recorded and does nothing, as Classic's failed placements do; so every life starts at home, and
the sensed position (displacement since the world's first frame) is known without a simulator coordinate.
Laws: each of the eight in LAWS keeps its standard value in half the worlds, independently, else takes one of the other
values of its tested grid (20261217_persistent_world_laws/ranges.py), uniformly.

    PYTHONPATH=. JAX_PLATFORMS=cpu python artifacts/experiments/20261222_persistent_corpus/collect.py batch G [G ...]
    PYTHONPATH=. python artifacts/experiments/20261222_persistent_corpus/collect.py manifest
"""
import ctypes, gc, hashlib, json, os, resource, sys, time
from importlib import import_module
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
STORE = ROOT / "artifacts/craftax_persistent_v1"
N, T, B, SEED = 24, 2520, 40, 20261222                                   # worlds per batch, steps, block, base seed
EPS = np.repeat([0., 0.05, 0.1, 0.25], [6, 8, 6, 4]).astype(np.float32)   # the expert's random share, per world: careful
                                                                         # players, whose later lives still reach iron tools
                                                                         # and diamonds (players.txt); the clumsy and random
                                                                         # ones are the single-life corpus's
SPLITS = ["train"] * 86 + ["monitor"] * 3 + ["dev"] * 6 + ["final"] * 6     # per batch: whole worlds, equal player shares
LAWS = ("water_drink", "cow_food", "plant_food", "hunger_period", "thirst_period", "fatigue_period", "recover_period",
        "zombie_damage")


def collect(batches):
    import jax
    import jax.numpy as jnp
    import torch
    from craftax.craftax_classic.constants import Action, BlockType
    from craftax.craftax_classic.renderer import make_craftax_pixel_renderer

    sim = import_module("artifacts.experiments.20261217_memory_design_review.simulate")
    P, L, G, GRID = sim.P, sim.L, sim.G, sim.R.GRID
    env, image = L.LawEnv(), make_craftax_pixel_renderer(7)
    net, weights, _ = P.load_expert(P.PARAMS, obs_dim=int(env.observation_space(L.standard()).shape[0]), action_dim=17,
                                    layer_size=P.LAYER)
    place = jnp.array([a.value for a in (Action.PLACE_STONE, Action.PLACE_TABLE, Action.PLACE_FURNACE, Action.PLACE_PLANT)])
    kinds = ("zombies", "cows", "skeletons", "arrows")

    def labels(s):                                                       # saccade/eval/labels.py's, for evaluation only
        pad = jnp.pad(s.map, 4, constant_values=BlockType.OUT_OF_BOUNDS.value)
        return {"pos": s.player_position.astype(jnp.int32), "dir": s.player_direction, "light": s.light_level, "sleep": s.is_sleeping,
                "body": jnp.stack([s.player_health, s.player_food, s.player_drink, s.player_energy]),
                "inv": jnp.stack([getattr(s.inventory, f) for f in s.inventory.__dataclass_fields__]), "ach": s.achievements,
                "view": jax.lax.dynamic_slice(pad, (s.player_position[0] + 1, s.player_position[1]), (7, 9)).astype(jnp.int8),
                **{f"{m}_{k}": getattr(getattr(s, m), f) for m in kinds
                   for k, f in (("p", "position"), ("m", "mask"), ("cd", "attack_cooldown"), ("hp", "health"))}}

    @jax.jit
    def run(start, orig, params, keys):
        def step(c, x):
            h, s, o, first = c
            ka, kn, ku, sk = jax.random.split(x, 4)
            h, policy, _ = net.apply(weights, h, (o[None], first[None]))
            random = jax.random.uniform(ku, (N,)) < EPS
            a = jnp.where(random, jax.random.randint(kn, (N,), 0, 17), jax.random.categorical(ka, policy[0]))
            face = s.player_position + G.DIRECTIONS[s.player_direction]
            onto_home = (face == orig.player_position).all(-1) & (a[:, None] == place).any(-1)
            obs, z, r, _, _ = jax.vmap(env.step)(jax.random.split(sk, N), s, jnp.where(onto_home, 0, a), params)
            dead = jax.vmap(L.dead)(z)
            nxt = sim.choose(dead, jax.vmap(sim.restart)(z, orig, orig.player_position), z)
            obs = jnp.where(dead[:, None], jax.vmap(env.get_obs)(nxt), obs)
            kept = jnp.stack([(getattr(nxt, f) == getattr(z, f)).reshape(N, -1).all(1) for f in
                              ("map", "growing_plants_positions", "growing_plants_age", "growing_plants_mask", "timestep")]).all()
            return (h, nxt, obs, dead), (s, z, a, r, dead, random, policy[0], onto_home, kept)
        return jax.lax.scan(step, start, keys)

    frame = lambda s: jnp.clip(jnp.round(image(s)), 0, 255).astype(jnp.uint8)
    look = jax.jit(jax.vmap(lambda s: (frame(s), labels(s))))
    PACK = 192

    def observe(states):                                                 # states [K, ...] -> frames and labels, fixed shapes
        K, out = len(states.player_health), []
        for i in range(0, K, PACK):
            ix = np.minimum(np.arange(i, i + PACK), K - 1)
            out.append(jax.tree.map(lambda q: np.asarray(q)[:min(PACK, K - i)], look(jax.tree.map(lambda q: q[ix], states))))
        return jax.tree.map(lambda *q: np.concatenate(q), *out)

    def batch(g, path):
        tic = time.monotonic()
        gen, key = np.random.default_rng([SEED, g]), jax.random.PRNGKey(SEED + g)
        rules = [{k: L.LAWS[k][0] if gen.random() < 0.5 else gen.choice([v for v in GRID[k] if v != L.LAWS[k][0]]).item()
                  for k in LAWS} for _ in range(N)]
        params = L.stack(rules)
        obs, orig = jax.vmap(env.reset)(jax.random.split(jax.random.fold_in(key, 0), N), params)
        state = (P.ScannedRNN.initialize_carry(N, P.LAYER), orig, obs, jnp.zeros(N, bool))
        keys, tape, lab, ends = jax.random.split(jax.random.fold_in(key, 1), T), [], [], {}
        frames = [np.empty((T, 63, 63, 3), np.uint8) for _ in range(N)]  # one array per world, dropped once its lives are cut
        for lo in range(0, T, B):
            state, (s, z, *facts, kept) = run(state, orig, params, keys[lo:lo + B])
            assert bool(kept.all())
            tape.append([np.asarray(x) for x in facts])                  # a, r, dead, random, logits, onto_home [B, N, ...]
            seen, facts = observe(jax.tree.map(lambda q: q.reshape(B * N, *q.shape[2:]), s))
            for j in range(N):
                frames[j][lo:lo + B] = seen.reshape(B, N, 63, 63, 3)[:, j]
            lab.append(jax.tree.map(lambda q: q.reshape(B, N, *q.shape[1:]), facts))
            close = tape[-1][2].copy()
            close[-1] |= lo + B == T                                     # the frame a life ends on, before any restart
            t, lane = np.nonzero(close)
            if len(t):
                last = observe(jax.tree.map(lambda q: q[t, lane], z))
                ends.update({(int(j), lo + int(i)): jax.tree.map(lambda q, m=m: q[m], last) for m, (i, j) in enumerate(zip(t, lane))})
        a, r, dead, random, logits, onto_home = (np.concatenate(x) for x in zip(*tape))
        lab = jax.tree.map(lambda *q: np.concatenate(q), *lab)           # [T, N, ...]
        home, episodes, rows = np.asarray(orig.player_position), [], []
        for j in range(N):
            bounds = np.r_[0, np.nonzero(dead[:, j])[0] + 1, T]
            for life, (u, v) in enumerate(zip(bounds[:-1], bounds[1:])):
                if u == v:                                               # died on the last step: no life after it
                    continue
                f_end, l_end = ends[j, v - 1]
                full = jax.tree.map(lambda q, e: np.concatenate([q[u:v, j], e[None]]), lab, l_end)
                position = full["pos"] - home[j]
                assert (position[0] == 0).all() and (np.abs(np.diff(position, axis=0)).sum(1) <= 1).all()
                ten = lambda x, d=None: torch.from_numpy(np.ascontiguousarray(x if d is None else x.astype(d)))
                episodes.append(dict(
                    observations=ten(np.concatenate([frames[j][u:v], f_end[None]])), actions_taken=ten(a[u:v, j], np.int64),
                    rewards=ten(r[u:v, j], np.float32), terminated=ten(dead[u:v, j]), truncated=torch.zeros(v - u, dtype=torch.bool),
                    position=ten(position, np.int64), exogenous=ten(random[u:v, j]), expert_logits=ten(logits[u:v, j], np.float16),
                    laws=rules[j], epsilon=float(EPS[j]), split=SPLITS[g], world=g * N + j, life=life,
                    episode_id=f"persistent-v1:{SEED}:{g}:{j}:{life}"))
                rows.append((full, a[u:v, j], r[u:v, j], dead[u:v, j], random[u:v, j]))
            frames[j] = None
        part = STORE / f"shard-{g:06d}.partial"
        torch.save({"format": "d4mj_episode_store_v1", "episodes": episodes}, part)
        meta = dict(ep_shard=np.full(len(rows), g, np.int32), ep_slot=np.arange(len(rows), dtype=np.int32),
                    ep_eps=np.array([e["epsilon"] for e in episodes], np.float32), ep_T=np.array([len(x[1]) for x in rows], np.int32),
                    ep_world=np.array([e["world"] for e in episodes], np.int32), ep_life=np.array([e["life"] for e in episodes], np.int32),
                    ep_laws=np.array([[e["laws"][k] for k in LAWS] for e in episodes], np.float32), laws=np.array(LAWS))
        np.savez_compressed(STORE / f"labels/batch-{g:06d}.npz", **meta,
                            **{f"s_{k}": np.concatenate([x[0][k] for x in rows]) for k in rows[0][0]},
                            t_action=np.concatenate([x[1] for x in rows]).astype(np.int8), t_reward=np.concatenate([x[2] for x in rows]),
                            t_terminated=np.concatenate([x[3] for x in rows]), t_exogenous=np.concatenate([x[4] for x in rows]))
        os.replace(part, path)
        report = dict(file=path.name, split=SPLITS[g], episodes=len(episodes), worlds=N, transitions=int(T * N),
                      terminal_episodes=int(dead.sum()), placements_onto_home=int(onto_home.sum()),
                      rewards_below_support=int((r < -0.9).sum()), rewards_above_support=int((r > 1.1).sum()),
                      maps=[hashlib.sha256(m.tobytes()).hexdigest() for m in np.asarray(orig.map)], rules=rules,
                      seconds=round(time.monotonic() - tic, 1))
        path.with_suffix(".json").write_text(json.dumps(report) + "\n")
        print(g, SPLITS[g], {k: report[k] for k in ("episodes", "terminal_episodes", "placements_onto_home", "rewards_below_support", "seconds")},
              "peak GiB", round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20, 2), flush=True)

    (STORE / "labels").mkdir(parents=True, exist_ok=True)
    for g in batches:
        if not (STORE / f"shard-{g:06d}.json").exists():
            batch(g, STORE / f"shard-{g:06d}.pt")
            gc.collect(), ctypes.CDLL(None).malloc_trim(0)               # a batch's frames back to the system


def manifest():
    """The store's manifest once every batch exists: craftax_support_v2's fields where they apply."""
    parts = [json.loads((STORE / f"shard-{g:06d}.json").read_text()) for g in range(len(SPLITS))]
    maps = [m for p in parts for m in p["maps"]]
    assert len(set(maps)) == len(maps), "a repeated map"
    for p in parts:
        with open(STORE / p["file"], "rb") as f:
            p["sha256"] = hashlib.file_digest(f, "sha256").hexdigest()
    count = lambda k: {s: sum(p[k] for p in parts if p["split"] == s) for s in ("train", "monitor", "dev", "final")}
    out = dict(format="d4mj_episode_store_v1", kind="craftax_persistent_v1", complete=True, seed=SEED, steps_per_world=T,
               laws=list(LAWS), worlds=count("worlds"), episodes=count("episodes"), transitions=count("transitions"),
               terminal_episodes=count("terminal_episodes"), collector_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               shards=[{k: p[k] for k in ("file", "sha256", "split", "episodes", "transitions", "terminal_episodes", "rules")} for p in parts])
    (STORE / "manifest.json").write_text(json.dumps(out, indent=1) + "\n")
    print({k: out[k] for k in ("worlds", "episodes", "transitions", "terminal_episodes")})


if __name__ == "__main__":
    manifest() if sys.argv[1] == "manifest" else collect([int(g) for g in sys.argv[2:]])
