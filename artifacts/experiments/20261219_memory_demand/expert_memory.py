"""How far back does the corpus's player remember? The support-v2 PPO expert (GRU, symbolic observation) plays Classic
at ε = 0.1. At every step its action distribution with its full history is compared with the distribution it gives
when its state restarts k steps back (it sees only the last k + 1 observations). The KL between the two is what an
imitator that sees only that window would lose per step, in nats. Two restarts: from the zero state (the start of a
life, off-distribution mid-life, so it includes a warm-up transient) and from a real state taken from another moment
and world (on-distribution, wrong content): the second measures dependence on content older than k. The expert's state resets at every death, so
imitation can never reward memory across lives.

    JAX_PLATFORMS=cpu python artifacts/experiments/20261219_memory_demand/expert_memory.py
"""

import json
import sys
from pathlib import Path
import numpy as np
import yaml
import jax
import jax.numpy as jnp

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "d4_mamba_jepa"))
from craftax.craftax_env import make_craftax_env_from_name  # noqa: E402
from expert.ppo_expert import ScannedRNN, load_expert  # noqa: E402

CFG = yaml.safe_load((HERE / "config.yaml").read_text())["expert"]


def main():
    env = make_craftax_env_from_name(CFG["env"], auto_reset=True)
    params_env = env.default_params
    A = int(env.action_space(params_env).n)
    E, T = CFG["envs"], CFG["steps"]
    key = jax.random.PRNGKey(CFG["seed"])
    obs, state = jax.vmap(env.reset, in_axes=(0, None))(jax.random.split(key, E), params_env)
    net, params, _ = load_expert(ROOT / CFG["params"], obs_dim=obs.shape[-1], action_dim=A, layer_size=CFG["layer"])

    @jax.jit
    def play(key, obs, state):
        def body(carry, k):
            hidden, state, obs, reset = carry
            ka, kn, ku, ks = jax.random.split(k, 4)
            hidden, logits, _ = net.apply(params, hidden, (obs[None], reset[None]))
            act = jnp.where(jax.random.uniform(ku, (E,)) < CFG["epsilon"], jax.random.randint(kn, (E,), 0, A),
                            jax.random.categorical(ka, logits[0]))
            obs2, state2, _, done, _ = jax.vmap(env.step, in_axes=(0, 0, 0, None))(jax.random.split(ks, E), state, act, params_env)
            return (hidden, state2, obs2, done), (obs, reset, logits[0], done, carry[0])
        init = (ScannedRNN.initialize_carry(E, CFG["layer"]), state, obs, jnp.ones(E, bool))
        return jax.lax.scan(body, init, jax.random.split(key, T))[1]

    obs_t, reset_t, full, done_t, h_in = play(key, obs, state)                 # [T, E, ...]; h_in = state entering t
    first = max(CFG["windows"])                                                 # same scored steps for every window

    @jax.jit
    def window_logits(x, r, h0, zero):
        r = r.at[0].set(r[0] | zero)                                            # zero: restart as at a life's start
        return net.apply(params, h0, (x, r))[1][-1]

    lp_full = jax.nn.log_softmax(full[first:], -1).reshape(-1, A)
    res = {"steps_scored": int(lp_full.shape[0]), "envs": E, "deaths": int(done_t.sum()),
           "expert_entropy": float(-(jnp.exp(lp_full) * lp_full).sum(-1).mean()), "windows": {}}
    ts, es = np.meshgrid(np.arange(first, T), np.arange(E), indexing="ij")
    ts, es = ts.ravel(), es.ravel()
    rng = np.random.default_rng(CFG["seed"])
    donor = (rng.integers(first, T, len(ts)), (es + rng.integers(1, E, len(ts))) % E)   # another world's real state
    for k in CFG["windows"]:
        res["windows"][str(k)] = {}
        for start in ("zero", "other_state"):
            out = []
            for a in range(0, len(ts), CFG["chunk"]):
                t, e = ts[a:a + CFG["chunk"]], es[a:a + CFG["chunk"]]
                idx = t[None] - np.arange(k, -1, -1)[:, None]                   # [k + 1, B]
                h0 = (ScannedRNN.initialize_carry(len(t), CFG["layer"]) if start == "zero"
                      else h_in[donor[0][a:a + CFG["chunk"]], donor[1][a:a + CFG["chunk"]]])
                out.append(window_logits(obs_t[idx, e[None]], reset_t[idx, e[None]], h0, start == "zero"))
            lp = jax.nn.log_softmax(jnp.concatenate(out), -1)
            kl = (jnp.exp(lp_full) * (lp_full - lp)).sum(-1)
            res["windows"][str(k)][start] = {"kl_mean": float(kl.mean()), "kl_median": float(jnp.median(kl)),
                                             "share_kl_over_0.1": float((kl > 0.1).mean()),
                                             "greedy_agreement": float((lp.argmax(-1) == lp_full.argmax(-1)).mean()),
                                             "total_variation": float(0.5 * jnp.abs(jnp.exp(lp) - jnp.exp(lp_full)).sum(-1).mean())}
        print(k, res["windows"][str(k)], flush=True)
    (HERE / "expert_memory.json").write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
