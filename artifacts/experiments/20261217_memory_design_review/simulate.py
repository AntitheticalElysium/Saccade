"""Paired law and persistence census. No policy training; simulator information is for measurement only."""

from .base import L, G, P, R, OUT, np, jnp, jax, clear, NAMES, restart
import sys
import time


def choose(sel, one, other):
    return jax.tree.map(lambda a, b: jnp.where(sel.reshape((-1,) + (1,) * (a.ndim - 1)), a, b), one, other)


def stale(z):
    return jnp.concatenate([getattr(z, k).mask for k in NAMES], axis=-1)


def fields(s, a, after, prior):
    acting = (a == 5) & ~s.is_sleeping
    delta = G.DIRECTIONS[s.player_direction]
    face = s.player_position + delta
    tile = s.map[face[0], face[1]]
    in_bounds = G.in_bounds(s, face)

    def at(m):
        return m.mask & (m.position == face).all(-1)

    occupied = jnp.concatenate([at(getattr(s, k)) for k in NAMES]).any()
    drink = acting & ~occupied & in_bounds & (tile == P.BlockType.WATER.value)
    plant = acting & ~occupied & in_bounds & (tile == P.BlockType.RIPE_PLANT.value)
    cow = acting & (at(s.cows) & (s.cows.health <= G.get_player_attack_damage(s))).any()

    def exposed(m):
        # Precisely the old DO overwrite (even on an empty destination) followed by the despawn check.
        return (m.health > 0) & ~m.mask & (jnp.abs(m.position - s.player_position).sum(-1) < 14)

    restored = acting & prior & jnp.concatenate([exposed(getattr(s, k)) for k in NAMES])
    check = (~restored | stale(after)).all()
    return dict(
        restored=restored.any(),
        zombie=restored[: len(s.zombies.mask)].any(),
        check=check,
        drink=drink,
        plant=plant,
        cow=cow,
        face=face.astype(jnp.int8),
        raw=s.player_drink.astype(jnp.int8),
        food=s.player_food.astype(jnp.int8),
        d=(after.player_drink - s.player_drink).astype(jnp.int8),
        f=(after.player_food - s.player_food).astype(jnp.int8),
        ach=after.achievements.sum().astype(jnp.int8),
        pos=s.player_position.astype(jnp.int8),
        tree=(after.inventory.wood > s.inventory.wood),
        light=s.light_level.astype(jnp.float16),
    )


def run(test=False):
    narrow = "--yields" in sys.argv
    full = "--origin" in sys.argv or narrow
    env = L.LawEnv()
    net, weights, _ = P.load_expert(
        P.PARAMS,
        obs_dim=int(env.observation_space(L.standard()).shape[0]),
        action_dim=17,
        layer_size=P.LAYER,
    )
    n = P.WORLDS if not test else 16
    T = P.BUDGET if not test else 128

    @jax.jit
    def replay(key, eps, params, clean, initial, orig):
        if not full:
            reset = jax.random.split(jax.random.fold_in(key, 0), n)
            initial, orig = jax.vmap(env.reset)(reset, params)
        spawn = orig.player_position

        def advance(c, x):
            h, s, o, first, previous = c
            ka, kn, ku, sk = jax.random.split(x, 4)
            h, policy, _ = net.apply(weights, h, (o[None], first[None]))
            a = jnp.where(
                jax.random.uniform(ku, (n,)) < eps,
                jax.random.randint(kn, (n,), 0, 17),
                jax.random.categorical(ka, policy[0]),
            )
            obs, s1, _, _, _ = jax.vmap(env.step)(jax.random.split(sk, n), s, a, params)
            dead = jax.vmap(L.dead)(s1)
            info = jax.vmap(fields)(s, a, s1, previous)
            # After a natural spawn reuses a slot or a dormant one reactivates, do not count it twice.
            carried = previous & ~stale(s1)
            previous = jnp.where(dead[:, None], stale(s1) & ~clean, carried)
            old = jax.vmap(L.respawn)(s1, orig, spawn)
            fresh = jax.vmap(clear)(s1, orig, spawn)
            sr = jax.tree.map(lambda a, b: jnp.where(clean, a, b), fresh, old)
            if full:
                sr = jax.vmap(restart)(s1, orig, spawn)
            s2 = choose(dead, sr, s1)
            o2 = jnp.where(dead[:, None], jax.vmap(env.get_obs)(s2), obs)
            info.update(
                dead=dead,
                after=s2.player_position.astype(jnp.int8),
                offset=(dead & (s2.player_position != spawn).any(-1)),
                a=a.astype(jnp.int8),
                self_excluded=dead
                & (
                    ~jax.vmap(L.G.is_position_in_bounds_not_in_wall_not_in_mob_not_in_lava)(
                        s2, s2.player_position
                    )
                ),
            )
            return (h, s2, o2, dead, previous), info

        h = P.ScannedRNN.initialize_carry(n, P.LAYER)
        obs = jax.lax.scan(
            advance,
            (h, orig, initial, jnp.zeros(n, bool), jnp.zeros_like(stale(orig))),
            jax.random.split(jax.random.fold_in(key, 1), T),
        )[1]
        return obs

    tic = time.monotonic()
    for i, epsilon in enumerate(P.EPS if not test else P.EPS[:1]):
        rng = np.random.default_rng(239185 + i)
        rows = [{k: v[int(rng.integers(len(v)))] for k, v in R.GRID.items()} for _ in range(n)]
        for random, clean in [(False, False), (False, True), (True, True), (True, False)]:
            if narrow and not random:
                continue
            if full and not clean:
                continue
            path = (
                OUT
                / f"{'yield' if narrow else 'origin' if full else 'sim'}_{i}_{int(random)}_{int(clean)}.npz"
            )
            if path.exists() and not test:
                continue
            rows_for_arm = (
                [{k: r[k] for k in ("cow_food", "plant_food", "water_drink")} for r in rows]
                if narrow
                else rows
            )
            params = L.stack(rows_for_arm) if random else L.standard(n)
            raw = jax.random.PRNGKey(P.SEED + i)
            reset = jax.random.split(jax.random.fold_in(raw, 0), n)
            initial, orig = jax.vmap(env.reset)(reset, params) if full else (None, None)
            z = jax.tree.map(
                np.asarray,
                replay(
                    jax.random.PRNGKey(P.SEED + i),
                    jnp.float32(epsilon),
                    params,
                    jnp.array(clean),
                    initial,
                    orig,
                ),
            )
            for key in L.LAWS:
                z["law_" + key] = np.asarray(getattr(params, key))
            assert z["check"].all()
            z.pop("self_excluded")  # the game obstacle helper excludes the player itself
            assert np.all(
                z["d"][z["drink"]] == np.minimum((9 - z["raw"]), z["law_water_drink"])[z["drink"]]
            )
            assert np.all(z["f"][z["cow"]] == np.minimum((9 - z["food"]), z["law_cow_food"])[z["cow"]])
            if not test:
                np.savez_compressed(path, **z)
            print(
                path.name,
                round(time.monotonic() - tic, 1),
                z["dead"].sum(),
                z["restored"].sum(),
                z["offset"].sum(),
                flush=True,
            )


if __name__ == "__main__":
    run("--test" in sys.argv)
