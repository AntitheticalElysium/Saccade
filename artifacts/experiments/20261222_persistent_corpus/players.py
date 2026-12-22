"""How much late game each player gives in persistent worlds (no frames): the collector's worlds and laws (its own code, the
image left out), at several random shares of the expert's actions. Data only.

    PYTHONPATH=. JAX_PLATFORMS=cpu python artifacts/experiments/20261222_persistent_corpus/players.py      # -> players.txt
"""
import json, sys
from importlib import import_module
from pathlib import Path

import jax, jax.numpy as jnp, numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).parent))
import collect as K                                                     # its laws, step count
from craftax.craftax_classic.constants import Achievement
from craftax.craftax_classic.envs.craftax_state import Inventory

sim = import_module("artifacts.experiments.20261217_memory_design_review.simulate")
P, L, GRID = sim.P, sim.L, sim.R.GRID
env, N = L.LawEnv(), 256
net, W, _ = P.load_expert(P.PARAMS, obs_dim=int(env.observation_space(L.standard()).shape[0]), action_dim=17, layer_size=P.LAYER)
INV = list(Inventory.__dataclass_fields__)
NAMES = ["first place plant", "first eat plant", "first iron", "first iron pickaxe", "first iron sword", "first diamond", "+1 coal", "+1 iron", "+1 diamond", "dies"]


@jax.jit
def run(key, params, eps):
    obs, orig = jax.vmap(env.reset)(jax.random.split(jax.random.fold_in(key, 0), N), params)

    def step(c, x):
        h, s, o, first = c
        ka, kn, ku, sk = jax.random.split(x, 4)
        h, policy, _ = net.apply(W, h, (o[None], first[None]))
        a = jnp.where(jax.random.uniform(ku, (N,)) < eps, jax.random.randint(kn, (N,), 0, 17), jax.random.categorical(ka, policy[0]))
        o, z, _, _, _ = jax.vmap(env.step)(jax.random.split(sk, N), s, a, params)
        dead = jax.vmap(L.dead)(z)
        new = z.achievements & ~s.achievements
        A = Achievement
        up = lambda k: getattr(z.inventory, k) > getattr(s.inventory, k)
        e = jnp.stack([new[:, A.PLACE_PLANT.value], new[:, A.EAT_PLANT.value], new[:, A.COLLECT_IRON.value], new[:, A.MAKE_IRON_PICKAXE.value],
                       new[:, A.MAKE_IRON_SWORD.value], new[:, A.COLLECT_DIAMOND.value], up("coal"), up("iron"), up("diamond"), dead], 1)
        n = sim.choose(dead, jax.vmap(sim.restart)(z, orig, orig.player_position), z)
        return (h, n, jnp.where(dead[:, None], jax.vmap(env.get_obs)(n), o), dead), e
    return jax.lax.scan(step, (P.ScannedRNN.initialize_carry(N, P.LAYER), orig, obs, jnp.zeros(N, bool)),
                        jax.random.split(jax.random.fold_in(key, 1), K.T))[1].sum(0)


gen = np.random.default_rng(7)
rules = [{k: L.LAWS[k][0] if gen.random() < 0.5 else gen.choice([v for v in GRID[k] if v != L.LAWS[k][0]]).item() for k in K.LAWS} for _ in range(N)]
lines = [f"{N} worlds x {K.T} steps per row; events per 1,000 steps (diamond: +- one standard error over worlds)", f"{'':34s}" + "".join(f"{x.replace('first ', '')[:12]:>13s}" for x in NAMES)]
for tag, params in (("own rules", L.stack(rules)), ("standard rules", L.stack([{}] * N))):
    for eps in (0.0, 0.05, 0.1, 0.25):
        e = np.asarray(run(jax.random.PRNGKey(99), params, eps)).astype(float)
        r = 1e3 * e / K.T
        lines.append(f"{tag + f', random share {eps}':34s}" + "".join(f"{x:13.3f}" for x in r.mean(0)) + f"   +-{r[:, 5].std() / N ** .5:.3f}")
        print(lines[-1], flush=True)
text = "\n".join(lines) + "\n"
(Path(__file__).parent / "players.txt").write_text(text); print(text)
