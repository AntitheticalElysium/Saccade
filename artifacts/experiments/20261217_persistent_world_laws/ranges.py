"""B: the expert's competence under each law's values, the retained ranges, and one joint draw (PLAN.md).
Usage: python ranges.py -> run/ranges.json"""
import json
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import laws as Lw                                                       # noqa: E402
from expert.ppo_expert import ScannedRNN, load_expert                    # noqa: E402

PARAMS = str(Lw.ROOT / "d4_mamba_jepa/artifacts/expert/ppo_expert_v2.msgpack")
LAYER, LIMIT, WORLDS, JOINT, SEED, BATCH = 512, 2500, 128, 256, 20261218, 1024
GRID = {
    "cow_food": [1, 2, 3, 4, 6, 8], "water_drink": [1, 2, 3, 4], "plant_food": [1, 2, 4, 6, 8],
    "hunger_period": [10, 15, 20, 25, 35, 50], "thirst_period": [8, 12, 16, 20, 30, 40],
    "fatigue_period": [10, 20, 30, 45, 60], "recover_period": [10, 15, 25, 40, 60],
    "zombie_damage": [1, 2, 3, 4, 5], "zombie_sleep_damage": [3, 5, 7, 9], "zombie_cooldown": [2, 3, 5, 8, 12],
    "skeleton_cooldown": [2, 3, 4, 6, 8], "arrow_damage": [1, 2, 3, 4], "plant_ripe": [100, 300, 600, 1200],
    "day_length": [100, 150, 300, 600, 1200], "zombie_health": [1, 3, 5, 8, 12], "cow_health": [1, 2, 3, 5, 8],
    "skeleton_health": [1, 2, 3, 5, 8], "spawn_cow_chance": [0.02, 0.05, 0.1, 0.2],
    "spawn_zombie_base_chance": [0.005, 0.01, 0.02, 0.04, 0.08],
    "spawn_zombie_night_chance": [0.025, 0.05, 0.1, 0.2, 0.4],
    "spawn_skeleton_chance": [0.0125, 0.025, 0.05, 0.1, 0.2],
}
assert all(Lw.LAWS[k][0] in v for k, v in GRID.items())


def make_runner():
    env = Lw.LawEnv()
    network, net_params, _ = load_expert(PARAMS, obs_dim=int(env.observation_space(Lw.standard()).shape[0]),
                                         action_dim=17, layer_size=LAYER)

    @jax.jit
    def run(params, eps, reset_keys, step_keys):
        n = reset_keys.shape[0]
        obs, s = jax.vmap(env.reset)(reset_keys, params)
        carry = (ScannedRNN.initialize_carry(n, LAYER), s, obs, jnp.zeros(n, bool), jnp.zeros(n, bool),
                 jnp.zeros(n, jnp.int32), jnp.zeros(n, jnp.int32), jnp.zeros(n, bool))

        def body(c, t):
            hidden, s, obs, done_prev, over, length, ach, died = c
            k = jax.vmap(lambda b: jax.random.split(jax.random.fold_in(b, t), 4))(step_keys)   # per world: paired
            hidden, logits, _ = network.apply(net_params, hidden, (obs[None], done_prev[None]))
            act = jnp.where(jax.vmap(jax.random.uniform)(k[:, 2]) < eps, jax.vmap(lambda q: jax.random.randint(q, (), 0, 17))(k[:, 1]),
                            jax.vmap(jax.random.categorical)(k[:, 0], logits[0]))
            obs, s, _, done, _ = jax.vmap(env.step)(k[:, 3], s, act, params)
            live = ~over
            length = length + live
            ach = jnp.where(live, s.achievements.sum(-1), ach)
            died = died | (live & jax.vmap(Lw.dead)(s))
            return (hidden, s, obs, done, over | done, length, ach, died), None

        (_, _, _, _, _, length, ach, died), _ = jax.lax.scan(body, carry, jnp.arange(LIMIT))
        return length, ach, died
    return run


def batched(run, rows, eps, keys, step_keys):
    out = []
    for i in range(0, len(rows), BATCH):
        sl = slice(i, i + BATCH)
        r = run(Lw.stack(rows[sl]), jnp.asarray(eps[sl], jnp.float32), keys[sl], step_keys[sl])
        out.append([np.asarray(x) for x in r])
    return [np.concatenate(z) for z in zip(*out)]


def paired(a, b, rng=np.random.default_rng(0), n=2000):
    d = a - b
    idx = rng.integers(0, len(d), (n, len(d)))
    return [float(d.mean()), *np.percentile(d[idx].mean(1), [2.5, 97.5]).tolist()]


def main():
    run = make_runner()
    key = jax.random.PRNGKey(SEED)
    wkeys = jax.random.split(jax.random.fold_in(key, 0), WORLDS)
    wstep = jax.random.split(jax.random.fold_in(key, 1), WORLDS)       # world j's random stream, shared by all configs
    configs = [("standard", None, 0.0), ("anchor_eps_0.1", None, 0.1)] + \
              [(law, v, 0.0) for law, vals in GRID.items() for v in vals if v != Lw.LAWS[law][0]]
    rows, eps = [], []
    for law, v, e in configs:
        rows += [{} if v is None else {law: v}] * WORLDS; eps += [e] * WORLDS
    t0 = time.time()
    length, ach, died = batched(run, rows, eps, jnp.tile(wkeys, (len(configs), 1)), jnp.tile(wstep, (len(configs), 1)))
    sl = lambda i: slice(i * WORLDS, (i + 1) * WORLDS)
    std, anc = (length[sl(0)], ach[sl(0)]), (length[sl(1)], ach[sl(1)])
    res = {"seconds_one_at_a_time": time.time() - t0,
           "standard": {"length": float(std[0].mean()), "achievements": float(std[1].mean()), "died": float(died[sl(0)].mean())},
           "anchor_eps_0.1": {"length": float(anc[0].mean()), "achievements": float(anc[1].mean()), "died": float(died[sl(1)].mean())},
           "laws": {}}
    for i, (law, v, _) in enumerate(configs[2:], start=2):
        L, A = length[sl(i)], ach[sl(i)]
        ok = bool(A.mean() >= anc[1].mean() and L.mean() >= anc[0].mean())
        res["laws"].setdefault(law, {})[str(v)] = {
            "length": float(L.mean()), "achievements": float(A.mean()), "died": float(died[sl(i)].mean()),
            "length_vs_standard": paired(L, std[0]), "achievements_vs_standard": paired(A, std[1]), "retained": ok}
    retained = {}
    for law, vals in GRID.items():
        std_i = vals.index(Lw.LAWS[law][0])
        keep = lambda v: v == Lw.LAWS[law][0] or res["laws"][law][str(v)]["retained"]
        lo = std_i
        while lo > 0 and keep(vals[lo - 1]):
            lo -= 1
        hi = std_i
        while hi < len(vals) - 1 and keep(vals[hi + 1]):
            hi += 1
        retained[law] = vals[lo:hi + 1]
    res["retained"] = retained
    # the joint draw: each world draws every law uniformly from its retained values
    rng = np.random.default_rng(SEED)
    jrows = [{law: vals[rng.integers(len(vals))] for law, vals in retained.items()} for _ in range(JOINT)]
    jkeys = jax.random.split(jax.random.fold_in(key, 2), JOINT)
    jstep = jax.random.split(jax.random.fold_in(key, 3), JOINT)
    rows, eps = [], []
    for e in (0.0, 0.1, 0.25, 0.5, 1.0):
        for laws_rows in (jrows, [{}] * JOINT):
            rows += laws_rows; eps += [e] * JOINT
    length, ach, died = batched(run, rows, eps, jnp.tile(jkeys, (10, 1)), jnp.tile(jstep, (10, 1)))
    sj = lambda i: slice(i * JOINT, (i + 1) * JOINT)
    res["joint"] = {}
    for j, e in enumerate((0.0, 0.1, 0.25, 0.5, 1.0)):
        Lj, Aj, Ls, As = length[sj(2 * j)], ach[sj(2 * j)], length[sj(2 * j + 1)], ach[sj(2 * j + 1)]
        res["joint"][f"eps_{e}"] = {"length_joint": float(Lj.mean()), "length_standard": float(Ls.mean()),
                                   "achievements_joint": float(Aj.mean()), "achievements_standard": float(As.mean()),
                                   "length_diff": paired(Lj, Ls), "achievements_diff": paired(Aj, As)}
    a = res["joint"]
    res["joint_meets_criterion"] = bool(a["eps_0.0"]["achievements_joint"] >= a["eps_0.1"]["achievements_standard"]
                                        and a["eps_0.0"]["length_joint"] >= a["eps_0.1"]["length_standard"])
    (HERE / "run").mkdir(exist_ok=True)
    (HERE / "run/ranges.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ("standard", "anchor_eps_0.1", "retained", "joint", "joint_meets_criterion")}, indent=1))
    for law, d in res["laws"].items():
        print(law, {v: (round(x["achievements"], 2), round(x["length"]), x["retained"]) for v, x in d.items()})


if __name__ == "__main__":
    main()
