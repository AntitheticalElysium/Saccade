"""Query the actual simulator under two alternatives beyond the screen. Test purposes only."""

from .common import C, archive, save, guard, np, log
import jax
import jax.numpy as jnp


def main(unfiltered=False):
    guard()
    d = C.Data()
    pool = archive("forks_dev")["rows"]
    occupied = np.load(C.OUT / "engine.npz")["choices"][:, 0]
    rng = np.random.default_rng(512139)
    eligible = (pool[:, 1] < 192) & ~np.isin(pool[:, 0], occupied)
    ids = np.unique(pool[eligible, 0])
    assert len(ids) >= 256
    ix = np.array(
        [rng.choice(np.flatnonzero(eligible & (pool[:, 0] == e))) for e in rng.choice(ids, 256, False)]
    )
    pairs = pool[ix]
    if unfiltered:
        from .starts import roots
        from .query_bank import locomotion

        ids = roots(d)
        e = ids[:, 0]
        t = ids[:, 1] - 1
        a = d.l["t_action"][d.offset[e] + t]
        options = np.where(locomotion().any(1).numpy())[0]
        assert len(options) == 4
        ix = np.arange(len(t))
        pairs = np.column_stack((e, t, a, np.tile(options - 1, (len(t), 1))))
    rp = C.D.RP
    _, _, _, step, _ = rp.env_and_render()

    @jax.jit
    def both(root, keys, actions):
        def one(move):
            def roll(keys_):
                def tick(st, key):
                    _, q, r, end, _ = step(key, st, move)
                    return q, (q.player_position - st.player_position, r, end)

                return jax.lax.scan(tick, root, keys_)[1]

            return jax.vmap(roll)(keys)

        return jax.vmap(one)(actions)

    outputs = []
    for i, row in enumerate(pairs):
        if i % 16 == 0:
            guard()
            log("forks", i)
        e, t, a = row[:3]
        g = d.ep[e]
        root = rp.advance_to(g.shard, g.slot, t)
        obs = rp._slot_keys(g.shard, g.slot)[1][t]
        _, nx, reward, done, _ = step(obs, root, a)
        st = d.starts[e] + t
        tr = d.offset[e] + t
        assert (np.asarray(root.player_position) == d.l["s_pos"][st]).all()
        assert (np.asarray(nx.player_position) == d.l["s_pos"][st + 1]).all()
        assert abs(float(reward) - d.l["t_reward"][tr]) < 1e-6 and bool(done) == bool(d.l["t_terminated"][tr])
        keys = jax.random.split(jax.random.PRNGKey((900303 if unfiltered else 800303) + i), 80).reshape(
            16, 5, 2
        )
        step_, r, end = map(
            np.asarray, both(root, keys, jnp.array(row[3 : 7 if unfiltered else 5] + 1, jnp.int32))
        )
        outputs.append(dict(steps=step_, reward=r, stop=end))
    save(
        "broad_games" if unfiltered else "pair_games",
        ids=ix,
        rows=pairs,
        **{k: np.stack([z[k] for z in outputs]) for k in outputs[0]},
    )
    log("done")


if __name__ == "__main__":
    import sys

    main("--all" in sys.argv)
