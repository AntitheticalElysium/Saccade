"""All immediate motor alternatives after each unmodified real prefix. No labels go to gaze."""

from .core import D, W, torch, np, log, guard, load, save, write, cat, RUN, exists, time
from .sites import labels, offsets
import jax
import jax.numpy as jnp


def collect():
    cfg = torch.load(W / "ckpt_10.pt", map_location="cpu", mmap=True, weights_only=False)["cfg"]
    episodes = D.load_split(cfg)["dev"]
    lab = labels("dev")
    start, off = offsets(lab, episodes)
    query = load("sites_dev")["rows"]
    env, params, *_ = D.RP.env_and_render()

    @jax.jit
    def replay(root, keys, actions, moments):
        _, initial = env.reset(root, params)

        def step(s, z):
            _, next_state, r, d, _ = env.step(z[0], s, z[1], params)
            return next_state, (s, r, d, next_state.player_position)

        _, (a, r, d, p) = jax.lax.scan(step, initial, (keys, actions))
        return jax.tree.map(lambda x: x[moments], a), r[moments], d[moments], p[moments]

    @jax.jit
    def intervene(s, keys):
        def test(k, c):
            _, u, r, d, _ = env.step(k, s, c, params)
            return r, d, u.player_position - s.player_position

        return jax.vmap(lambda c: jax.vmap(lambda k: test(k, c))(keys))(jnp.arange(17, dtype=jnp.int32))

    tic = time.monotonic()
    for lo in range(0, len(episodes), 32):
        name = f"act{lo:04d}"
        if exists(name):
            continue
        guard()
        group = []
        for e in range(lo, min(lo + 32, len(episodes))):
            ep = episodes[e]
            ids = np.where(query[:, 0] == e)[0]
            if not len(ids):
                continue
            n = len(ids)
            ts = np.zeros(5, int)
            ts[:n] = query[ids, 1]
            k, keys = D.RP._slot_keys(ep.shard, ep.slot)
            action = D.episode_fields(ep)["actions_taken"].numpy().astype("i")
            seq = np.zeros(256, "i")
            seq[: min(256, len(action))] = action[:256]
            states, r, d, p = replay(k, keys[:256], seq, ts)
            np.testing.assert_array_equal(states.player_position, lab["s_pos"][start[e] + ts])
            np.testing.assert_array_equal(p, lab["s_pos"][start[e] + ts + 1])
            np.testing.assert_array_equal(d, lab["t_terminated"][off[e] + ts])
            np.testing.assert_allclose(r, lab["t_reward"][off[e] + ts], atol=1.0e-6)
            for j, i in enumerate(ids):
                s = jax.tree.map(lambda x: x[j], states)
                probes = jnp.concatenate(
                    [keys[ts[j]][None], jax.random.split(jax.random.PRNGKey(1977231 + int(i)), 16)]
                )
                y, killed, move = map(np.asarray, intervene(s, probes))
                a = seq[ts[j]]
                np.testing.assert_allclose(y[a, 0], r[j], atol=1.0e-6)
                assert killed[a, 0] == d[j]
                np.testing.assert_array_equal(move[a, 0] + states.player_position[j], p[j])
                group.append(dict(index=i, y=y[:, 1:], died=killed[:, 1:], moved=move[:, 1:]))
        save(name, **{k: np.stack([v[k] for v in group]) for k in group[0]})
        if lo % 128 == 0:
            log(lo, len(episodes), round(time.monotonic() - tic, 2))
    x = cat([dict(np.load(f)) for f in sorted(RUN.glob("act????.npz"))])
    np.testing.assert_array_equal(x["index"], np.arange(len(query)))
    save("action", **x)
    m = x["y"].mean(2)
    out = {
        k: dict(
            n=int(u.sum()),
            different=int((np.ptp(m[u], axis=1) > 0.01).sum()),
            mean_best=float(m[u].max(1).mean()),
        )
        for k, u in [
            ("all", query[:, 0] >= 0),
            ("uniform", query[:, 2] & 1 != 0),
            ("ending", query[:, 6] > 0),
        ]
    }
    write("action", out)
    log(out)


if __name__ == "__main__":
    collect()
