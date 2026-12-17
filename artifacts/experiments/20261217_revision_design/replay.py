"""Replay archived CPU action tapes with the original seeds. No policy, model or new laws."""

from pathlib import Path
from importlib import import_module
import sys
import time
import numpy as np
import jax
import jax.numpy as jnp

ROOT = Path(__file__).resolve().parent
old = import_module("artifacts.experiments.20261217_memory_design_review.simulate")
P, L, G = old.P, old.L, old.G
env = L.LawEnv()
T, N = P.BUDGET, P.WORLDS
off = jnp.array([(i, j) for i in range(-3, 4) for j in range(-4, 5)])


def pack(s):
    loc = s.player_position + off
    ok = ((loc >= 0) & (loc < 64)).all(1)
    terrain = jnp.where(ok, s.map[loc[:, 0], loc[:, 1]], 0)
    occupied = jnp.zeros(63, jnp.int32)
    for name in ("zombies", "cows", "skeletons", "arrows"):
        group = getattr(s, name)
        delta = group.position - s.player_position
        visible = group.mask & (abs(delta) <= jnp.array([3, 4])).all(1)
        slot = jnp.where(visible, 31 + delta[:, 0] * 9 + delta[:, 1], 63)
        occupied = occupied.at[slot].set(32, mode="drop")
    return (terrain + occupied).astype(jnp.uint8)


@jax.jit
def run(key, params, actions):
    seeds = jax.random.split(jax.random.fold_in(key, 0), N)
    _, initial = jax.vmap(env.reset)(seeds, params)

    def step(s, x):
        k, a = x
        sk = jax.random.split(k, 4)[3]
        _, s1, _, _, _ = jax.vmap(env.step)(jax.random.split(sk, N), s, a, params)
        dead = jax.vmap(L.dead)(s1)
        resp = jax.vmap(old.restart)(s1, initial, initial.player_position)
        sn = old.choose(dead, resp, s1)
        face = s.player_position + G.DIRECTIONS[s.player_direction]
        u = jnp.arange(N)
        changed = s.map[u, face[:, 0], face[:, 1]] != s1.map[u, face[:, 0], face[:, 1]]
        return sn, dict(
            packed=jax.vmap(pack)(s),
            pos=s.player_position.astype(jnp.int8),
            dead=dead,
            after=sn.player_position.astype(jnp.int8),
            face=face.astype(jnp.int8),
            changed=changed,
            ach=s1.achievements.sum(1).astype(jnp.int8),
            food=s.player_food.astype(jnp.int8),
            raw=s.player_drink.astype(jnp.int8),
            sleep=s.is_sleeping,
        )

    keys = jax.random.split(jax.random.fold_in(key, 1), T)
    return jax.lax.scan(step, initial, (keys[: len(actions)], actions))[1]


def main():
    smoke = "--smoke" in sys.argv
    start = time.monotonic()
    for i in range(4):
        for mode, tag in [("origin", "0"), ("yield", "1")]:
            name = f"{mode}_{i}_{tag}_1.npz"
            out = ROOT / "run" / name
            if not smoke and out.exists():
                continue
            data = dict(np.load(old.OUT / name))
            params = L.standard(N, **{k: data["law_" + k] for k in L.LAWS})
            a = data["a"][: 256 if smoke else T]
            z = jax.tree.map(
                np.asarray, run(jax.random.PRNGKey(P.SEED + i), params, jnp.array(a, dtype=jnp.int32))
            )
            for k in ("pos", "after", "dead", "ach", "face", "food", "raw"):
                np.testing.assert_array_equal(z[k], data[k][: len(a)], err_msg=k)
            print(
                name, len(a), int(z["dead"].sum()), "matches", round(time.monotonic() - start, 1), flush=True
            )
            if smoke:
                return
            # Uncompressed and contiguous by world to make later scans inexpensive.
            tmp = out.with_suffix(".part.npz")
            np.savez(tmp, **{k: z[k].swapaxes(0, 1).copy() for k in ("packed", "sleep", "changed")})
            tmp.replace(out)


if __name__ == "__main__":
    main()
