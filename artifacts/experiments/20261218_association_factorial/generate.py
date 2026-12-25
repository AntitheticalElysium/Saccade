"""Fresh evaluation keys with the corrected persistent Classic implementation and the original expert."""

import time
import jax
import jax.numpy as jnp
import numpy as np
from pathlib import Path
from importlib import import_module

S = import_module("artifacts.experiments.20261217_revision_design.replay")
P, L, old, env = S.P, S.L, S.old, S.env
N = 128
ROOT = Path(__file__).resolve().parent
RUN = ROOT / "run"
SEEDS = [P.SEED + i for i in range(3)] + [18120301 + i for i in range(4)]
EPS = [0.1, 0.25, 0.5, 0.1, 0.25, 0.5, 0.1]


def evolve(state, orig, params, sk, act):
    obs, s1, _, _, _ = jax.vmap(env.step)(jax.random.split(sk, N), state, act, params)
    dead = jax.vmap(L.dead)(s1)
    new = jax.vmap(old.restart)(s1, orig, orig.player_position)
    s = old.choose(dead, new, s1)
    return s, dead, jnp.where(dead[:, None], jax.vmap(env.get_obs)(s), obs)


def initial(key, params):
    return jax.vmap(env.reset)(jax.random.split(jax.random.fold_in(key, 0), N), params)


def generate():
    net, w, _ = P.load_expert(
        P.PARAMS, obs_dim=int(env.observation_space(L.standard()).shape[0]), action_dim=17, layer_size=P.LAYER
    )
    params = L.standard(N)

    @jax.jit
    def replay(key, eps, obs, orig):
        def step(c, k):
            h, s, o, done = c
            ka, kn, ku, sk = jax.random.split(k, 4)
            h, pi, _ = net.apply(w, h, (o[None], done[None]))
            a = jnp.where(
                jax.random.uniform(ku, (N,)) < eps,
                jax.random.randint(kn, (N,), 0, 17),
                jax.random.categorical(ka, pi[0]),
            )
            new, dead, on = evolve(s, orig, params, sk, a)
            return (h, new, on, dead), dict(
                packed=jax.vmap(S.pack)(s),
                pos=s.player_position.astype(jnp.int8),
                a=a.astype(jnp.int8),
                dead=dead,
                light=s.light_level,
            )

        h = P.ScannedRNN.initialize_carry(N, P.LAYER)
        return jax.lax.scan(
            step, (h, orig, obs, jnp.zeros(N, bool)), jax.random.split(jax.random.fold_in(key, 1), 5000)
        )[1]

    tic = time.monotonic()
    for i in range(7):
        path = RUN / f"world{i}.npz"
        if path.exists():
            continue
        if i < 3:
            prev = np.load(old.OUT / f"origin_{i}_0_1.npz")
            d = {k: prev[k] for k in ["pos", "a", "dead", "light"]}
            d["packed"] = np.load(S.ROOT / "run" / f"origin_{i}_0_1.npz")["packed"].transpose(1, 0, 2)
        else:
            key = jax.random.PRNGKey(SEEDS[i])
            d = jax.tree.map(np.asarray, replay(key, jnp.float32(EPS[i]), *initial(key, params)))
        assert d["packed"].shape == (5000, N, 63)
        np.savez(path, **d)
        print(i, SEEDS[i], len(d["a"]), int(d["dead"].sum()), round(time.monotonic() - tic, 1), flush=True)


if __name__ == "__main__":
    generate()
