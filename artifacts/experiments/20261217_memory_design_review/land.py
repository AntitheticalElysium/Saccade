"""Matched tests on the first and third respawns of the epsilon .1 demonstrator."""

from .base import P, L, jnp, jax, np, OUT, save, restart
from .simulate import choose
import time
import sys


def run(smoke):
    t0 = time.monotonic()
    n, T, H = (12, 384, 32) if smoke else (128, 5000, 512)
    par = L.standard(n)
    env = L.LawEnv()
    net, weights, _ = P.load_expert(
        P.PARAMS,
        obs_dim=int(env.observation_space(L.standard()).shape[0]),
        action_dim=17,
        layer_size=P.LAYER,
    )
    key = jax.random.PRNGKey(P.SEED)
    reset = jax.random.split(jax.random.fold_in(key, 0), n)
    init, orig = jax.vmap(env.reset)(reset, par)
    spawn = orig.player_position

    def hidden():
        return P.ScannedRNN.initialize_carry(n, P.LAYER)

    def step(h, s, o, first, x):
        ka, kn, ku, sk = jax.random.split(x, 4)
        h, policy, _ = net.apply(weights, h, (o[None], first[None]))
        a = jnp.where(
            jax.random.uniform(ku, (n,)) < 0.1,
            jax.random.randint(kn, (n,), 0, 17),
            jax.random.categorical(ka, policy[0]),
        )
        obs, u, _, _, _ = jax.vmap(env.step)(jax.random.split(sk, n), s, a, par)
        dead = jax.vmap(L.dead)(u)
        return h, obs, u, dead

    @jax.jit
    def collect(initial, s0):
        def advance(c, x):
            h, s, o, first, count, one, three = c
            h, obs, u, dead = step(h, s, o, first, x)
            fresh = jax.vmap(restart)(u, s0, s0.player_position)
            s2 = choose(dead, fresh, u)
            o2 = jnp.where(dead[:, None], jax.vmap(env.get_obs)(s2), obs)
            one = choose(dead & (count == 0), s2, one)
            three = choose(dead & (count == 2), s2, three)
            return (h, s2, o2, dead, count + dead, one, three), dead

        s, done = jax.lax.scan(
            advance,
            (hidden(), s0, initial, jnp.zeros(n, bool), jnp.zeros(n, jnp.int32), s0, s0),
            jax.random.split(jax.random.fold_in(key, 1), T),
        )
        return s[-2], s[-1], s[-3], done

    one, three, number, deaths = collect(init, orig)
    print("captured", np.asarray(number).mean(), round(time.monotonic() - t0, 1))

    @jax.jit
    def branch(s0, seed):
        def advance(c, x):
            h, s, o, over, ach, count = c
            h, o, u, dead = step(h, s, o, over, x)
            return (
                h,
                u,
                o,
                over | dead,
                jnp.where(over, ach, u.achievements.sum(1)),
                count + (~over),
            ), None

        z = jnp.zeros(n, jnp.int32)
        st, _ = jax.lax.scan(
            advance,
            (hidden(), s0, jax.vmap(env.get_obs)(s0), jnp.zeros(n, bool), z, z),
            jax.random.split(seed, H),
        )
        return jnp.stack((st[-1], st[-2], ~st[-3]), 1)

    labels = ["edited", "trees", "map"]
    tree = P.BlockType.TREE.value
    grass = P.BlockType.GRASS.value
    rr, cc = P.RR[None, :, :], P.CC[None, :, :]
    dist = jnp.abs(rr - spawn[:, 0, None, None]) + jnp.abs(cc - spawn[:, 1, None, None])
    records = {}
    for k, s in [(1, one), (3, three)]:
        loc = s.player_position
        in_view = (dist <= 10) & (dist > 0)
        u = (orig.map == tree) & (s.map == grass) & in_view
        tree_only = s.replace(map=jnp.where(u, orig.map, s.map))
        reset_ground = s.replace(
            map=orig.map,
            growing_plants_positions=orig.growing_plants_positions,
            growing_plants_mask=orig.growing_plants_mask,
            growing_plants_age=orig.growing_plants_age,
        )
        eligible = (number >= k) & (loc == spawn).all(1)
        results = []
        for branch_state in [s, tree_only, reset_ground]:
            scores = branch(branch_state, jax.random.PRNGKey(157774 + k))
            results.append(np.asarray(scores))
        results = np.stack(results, axis=1)
        records[f"state_{k}"] = dict(
            scores=results,
            ok=np.asarray(eligible),
            restored=np.asarray(u.sum((1, 2))),
            t=np.asarray(s.timestep),
        )
        print("snapshot", k, int(eligible.sum()), round(time.monotonic() - t0, 1))
    if smoke:
        return
    np.savez_compressed(
        OUT / "land.npz",
        deaths=np.array(deaths),
        **{k + field: x for k, v in records.items() for field, x in v.items()},
    )
    out = {}
    for k, v in records.items():
        mask = v["ok"]
        tag = v["scores"][mask].astype(float)
        rng = np.random.default_rng(137)
        selections = rng.integers(0, len(tag), (5000, len(tag)))
        base = tag[:, 0]
        paired = {}
        for j, key1 in enumerate(labels):
            difference = tag[:, j] - base
            paired[key1] = dict(
                mean=tag[:, j].mean(0),
                change=difference.mean(0),
                ci95=np.quantile(difference[selections].mean(1), [0.025, 0.975], axis=0),
            )
        out[k] = dict(
            n=len(tag),
            restored_mean=v["restored"][mask].mean(),
            no_trees_to_restore=int((v["restored"][mask] == 0).sum()),
            arms=paired,
        )
        print(k, len(tag), tag.mean(0).round(3))
    save("land", out)


if __name__ == "__main__":
    run("--test" in sys.argv)
