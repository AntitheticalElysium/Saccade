"""Which moments need an old memory? Craftax: the corpus's own expert is asked twice what it would do, with all it has lived in this life, and with nothing older than 64 steps
(20261219_memory_demand). Where its favourite command changes, an old memory decides. The mazes have theirs already (../20261225_free_questions/labels.py, two forgetful teachers).

    PYTHONPATH=../../.. JAX_PLATFORMS=cpu ../../../.venv/bin/python -P needs.py G [G ...]      # batches of the persistent corpus; DEV is 89 to 94
        -> OUT/needs-G.npz: per world J: J_full, J_short [steps]: the favourite command with its whole life, and with 64 steps (255: not asked); J_kl: how far the two are apart, nats

The batch is played again from its own seed by the collector's code; the commands must be those of the corpus, one by one.
"""
import sys, time
from importlib import import_module
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "artifacts/experiments/20261222_persistent_corpus"))
import collect as K  # noqa: E402

OUT, BACK, EVERY = Path.home() / ".cache/saccade_runs/20261225_grown_together", 64, 4
sim = import_module("artifacts.experiments.20261217_memory_design_review.simulate")
P, L, G, GRID, N = sim.P, sim.L, sim.G, sim.R.GRID, K.N
from craftax.craftax_classic.constants import Action  # noqa: E402

env = L.LawEnv()
net, weights, _ = P.load_expert(P.PARAMS, obs_dim=int(env.observation_space(L.standard()).shape[0]), action_dim=17, layer_size=P.LAYER)
place = jnp.array([a.value for a in (Action.PLACE_STONE, Action.PLACE_TABLE, Action.PLACE_FURNACE, Action.PLACE_PLANT)])


@jax.jit
def run(start, orig, params, keys):                                      # collect.py's own step; what the player saw is kept
    def step(c, x):
        h, s, o, first = c
        ka, kn, ku, sk = jax.random.split(x, 4)
        h, policy, _ = net.apply(weights, h, (o[None], first[None]))
        a = jnp.where(jax.random.uniform(ku, (N,)) < K.EPS, jax.random.randint(kn, (N,), 0, 17), jax.random.categorical(ka, policy[0]))
        face = s.player_position + G.DIRECTIONS[s.player_direction]
        onto_home = (face == orig.player_position).all(-1) & (a[:, None] == place).any(-1)
        obs, z, _, _, _ = jax.vmap(env.step)(jax.random.split(sk, N), s, jnp.where(onto_home, 0, a), params)
        dead = jax.vmap(L.dead)(z)
        nxt = sim.choose(dead, jax.vmap(sim.restart)(z, orig, orig.player_position), z)
        return (h, nxt, jnp.where(dead[:, None], jax.vmap(env.get_obs)(nxt), obs), dead), (o, first, a, policy[0], dead)
    return jax.lax.scan(step, start, keys)


@jax.jit
def short(o, f):
    """The policy after BACK + 1 observations [BACK + 1, B, size] from the state in which a life begins."""
    return net.apply(weights, P.ScannedRNN.initialize_carry(o.shape[1], P.LAYER), (o, f.at[0].set(True)))[1][-1]


def batch(g):
    tic, gen, key = time.time(), np.random.default_rng([K.SEED, g]), jax.random.PRNGKey(K.SEED + g)
    rules = [{k: L.LAWS[k][0] if gen.random() < 0.5 else gen.choice([v for v in GRID[k] if v != L.LAWS[k][0]]).item() for k in K.LAWS} for _ in range(N)]
    params = L.stack(rules)
    obs, orig = jax.vmap(env.reset)(jax.random.split(jax.random.fold_in(key, 0), N), params)
    state, keys = (P.ScannedRNN.initialize_carry(N, P.LAYER), orig, obs, jnp.zeros(N, bool)), jax.random.split(jax.random.fold_in(key, 1), K.T)
    tape = []
    for lo in range(0, K.T, K.B):                                        # (as the collector did, block by block)
        state, out = run(state, orig, params, keys[lo:lo + K.B])
        tape.append([np.asarray(x) for x in out])
    o, first, a, policy, dead = (np.concatenate(x) for x in zip(*tape))
    lab = np.load(K.STORE / f"labels/batch-{g:06d}.npz")
    assert np.array_equal(lab["t_action"], np.concatenate([a[:, j] for j in range(N)])), "not the same games"
    since = np.arange(K.T)[:, None] - np.maximum.accumulate(np.where(first | (np.arange(K.T)[:, None] == 0), np.arange(K.T)[:, None], 0), 0)
    t, j = np.nonzero((since > BACK) & (np.arange(K.T)[:, None] % EVERY == 0))
    lp, got = jax.nn.log_softmax(jnp.asarray(policy), -1), []
    for i in range(0, len(t), 1024):
        n = len(t[i:i + 1024])
        tt, jj = (np.pad(x[i:i + 1024], (0, 1024 - n), mode="edge") for x in (t, j))
        ix = tt[None] - np.arange(BACK, -1, -1)[:, None]
        q = jax.nn.log_softmax(short(jnp.asarray(o[ix, jj[None]]), jnp.asarray(first[ix, jj[None]])), -1)
        full = lp[tt, jj]
        got.append(np.stack([np.asarray(q.argmax(-1)), np.asarray((jnp.exp(full) * (full - q)).sum(-1))])[:, :n])
    s, kl = np.concatenate(got, 1)
    out = {}
    for w in range(N):
        on, x, y = j == w, np.full(K.T, 255, np.uint8), np.full(K.T, np.nan, np.float32)
        x[t[on]], y[t[on]] = s[on], kl[on]
        out |= {f"{w}_full": np.asarray(policy[:, w].argmax(-1), np.uint8), f"{w}_short": x, f"{w}_kl": y}
    np.savez_compressed(OUT / f"needs-{g}.npz", **out)
    print(g, f"{len(t)} moments asked twice; the favourite changes in {100 * np.mean(s != policy[t, j].argmax(-1)):.1f}%, more than .1 nats apart in {100 * np.mean(kl > .1):.1f}%; {time.time() - tic:.0f} s", flush=True)


if __name__ == "__main__":
    for g in map(int, sys.argv[1:]):
        batch(g)
