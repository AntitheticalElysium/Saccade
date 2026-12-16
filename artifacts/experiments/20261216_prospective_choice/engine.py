"""Only the evaluator branches game states. All alternatives share external random keys."""

from .lab import np, D, OUT, save, data
from .panels import labels, CTRL
import sys
import time
import jax
import jax.numpy as jnp


def collect(role, part=0, parts=1):
    panel = data(role + "_panel")
    rows = panel["rows"]
    np.testing.assert_array_equal(panel["CTRL"], CTRL)
    eps, L, src, off = labels(role == "dev")
    R = D.RP
    env, params, _, _, _ = R.env_and_render()
    count = {"train": 2, "valid": 8, "dev": 16}[role]
    seed = {"train": 19192, "valid": 22202, "dev": 31561}[role]

    @jax.jit
    def reset(rk, keys, actions, times):
        _, s0 = env.reset(rk, params)

        def advance(s, args):
            k, a = args
            _, st, r, end, _ = env.step(k, s, a, params)
            return st, (s, r, end, st.player_position)

        _, (states, r, dead, nextpos) = jax.lax.scan(advance, s0, (keys, actions))
        return jax.tree.map(lambda x: x[times], states), r[times], dead[times], nextpos[times]

    @jax.jit
    def fork(state, keys):
        def plan(a):
            def run(k):
                def tick(s, z):
                    _, n, r, dead, _ = env.step(z[0], s, z[1], params)
                    return n, (n.player_position - s.player_position, r, dead)

                return jax.lax.scan(tick, state, (k, a))[1]

            return jax.vmap(run)(keys)

        return jax.vmap(plan)(jnp.asarray(CTRL, dtype=jnp.int32))

    unique = np.unique(rows[:, 0])
    stamp = time.monotonic()
    for begin in range(0, len(unique), 32):
        if (begin // 32) % parts != part:
            continue
        name = f"game_{role}_{begin:04}"
        if (OUT / (name + ".npz")).exists():
            continue
        cells = []
        for e in unique[begin : begin + 32]:
            g = eps[e]
            ids = np.flatnonzero(rows[:, 0] == e)
            t = rows[ids, 1]
            a = D.episode_fields(g)["actions_taken"].numpy()
            actions = np.zeros(256, np.int32)
            actions[: min(len(a), 256)] = a[:256]
            rk, keys = R._slot_keys(g.shard, g.slot)
            u = np.zeros(12, np.int32)
            u[: len(t)] = t
            states, r, end, nt = reset(rk, keys[:256], jnp.asarray(actions), u)
            np.testing.assert_array_equal(states.player_position[: len(t)], L["s_pos"][src[e] + t])
            np.testing.assert_array_equal(nt[: len(t)], L["s_pos"][src[e] + t + 1])
            np.testing.assert_allclose(r[: len(t)], L["t_reward"][off[e] + t], atol=1e-6)
            np.testing.assert_array_equal(end[: len(t)], L["t_terminated"][off[e] + t])
            for j, i in enumerate(ids):
                ss = jax.tree.map(lambda x: x[j], states)
                ks = jax.random.split(jax.random.PRNGKey(seed + int(i)), count * 5).reshape(count, 5, 2)
                steps, rw, dead = map(np.asarray, fork(ss, ks))
                cells.append((i, steps, rw, dead))
        save(name, **{k: np.stack(v) for k, v in zip(("index", "steps", "reward", "dead"), zip(*cells))})
        print(role, begin, len(unique), int(time.monotonic() - stamp), flush=True)


def load(role):
    files = sorted(OUT.glob(f"game_{role}_????.npz"))
    chunks = [dict(np.load(x)) for x in files]
    z = {k: np.concatenate([v[k] for v in chunks]) for k in chunks[0]}
    np.testing.assert_array_equal(z["index"], np.arange(len(data(role + "_panel")["rows"])))
    return z


if __name__ == "__main__":
    for k in sys.argv[1:]:
        collect(k)
