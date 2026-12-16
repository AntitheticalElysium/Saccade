"""Same state, same environment noise under each of 17 choices."""

from .common import D, Data, OUT, np, save, time
import jax
import jax.numpy as jnp


def main():
    tick = time.monotonic()
    data = Data()
    a = np.load(OUT / "eligible4.npz")["x"]
    seed = np.random.default_rng(1612247)
    chosen = []
    for category in [1, 0]:
        eligible = a[a[:, 3] != 0] if category else a[~np.isin(a[:, 0], [r[0] for r in chosen])]
        for ep in seed.choice(np.unique(eligible[:, 0]), 128, False):
            chosen.append(eligible[seed.choice(np.flatnonzero(eligible[:, 0] == ep))])
    choices = np.stack(chosen)
    assert len(np.unique(choices[:, 0])) == 256
    rp = D.RP
    _, _, _, step, _ = rp.env_and_render()

    @jax.jit
    def many(st, keys):
        def onekey(key):
            def branch(a):
                _, s, r, d, _ = step(key, st, a)
                return s.player_position - st.player_position, r, d

            return jax.vmap(branch)(jnp.arange(17, dtype=jnp.int32))

        return jax.vmap(onekey)(keys)

    results = []
    for i, row in enumerate(choices):
        j, t, a = map(int, row[:3])
        e = data.ep[j]
        s = rp.advance_to(e.shard, e.slot, t)
        key = rp._slot_keys(e.shard, e.slot)[1][t]
        sequence = jnp.concatenate([key[None], jax.random.split(jax.random.PRNGKey(61021 + i), 8)])
        step_, r, d = map(np.asarray, many(s, sequence))
        source = data.l
        assert np.array_equal(
            step_[0, a],
            source["s_pos"][data.starts[j] + t + 1].astype(int) - source["s_pos"][data.starts[j] + t],
        )
        assert (
            np.isclose(r[0, a], source["t_reward"][data.offset[j] + t])
            and d[0, a] == source["t_terminated"][data.offset[j] + t]
        )
        assert np.array_equal(s.player_position, source["s_pos"][data.starts[j] + t])
        assert (step_[0] == step_).all()
        results.append(dict(delta=step_[0], reward=r, stop=d))
        if (i + 1) % 32 == 0:
            print(i + 1, round(time.monotonic() - tick, 1), flush=True)
    buf = {k: np.stack([z[k] for z in results]) for k in results[0]}
    save("engine", choices=choices, **buf)
    print("eligible", (np.ptp(buf["reward"][:, 1:].mean(1), 1) > 1e-6).reshape(2, 128).sum(1))


if __name__ == "__main__":
    main()
