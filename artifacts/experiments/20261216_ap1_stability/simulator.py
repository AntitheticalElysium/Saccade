"""Engine continuations with common external keys, two prescribed command tapes."""

from .base import C, OUT, output, plans, save, np
import jax
import jax.numpy as jnp


def main():
    d = C.Data()
    src = np.load(C.OLD / "stochastic.npz")
    replay = C.read(C.OLD / "extra_games.json")
    action = plans(src["actions"])
    rp = C.D.RP
    _, _, _, step, _ = rp.env_and_render()

    @jax.jit
    def many(s, ks, a):
        def roll(keys):
            def tick(st, pair):
                key, u = pair
                _, q, r, end, _ = step(key, st, u)
                obs = []
                for typ in C.G.KINDS:
                    z = getattr(q, typ)
                    rel = z.position - q.player_position
                    shown = (jnp.abs(rel) <= jnp.array([3, 4])).all(-1) & z.mask
                    obs.append(jnp.where(shown, 31 + 9 * rel[:, 0] + rel[:, 1], -1).astype(jnp.int8))
                return q, (
                    q.player_position - st.player_position,
                    r,
                    end,
                    tuple(obs),
                    q.player_health,
                    q.is_sleeping,
                )

            return jax.lax.scan(tick, s, (keys, a))[1]

        return jax.vmap(roll)(ks)

    for start in range(0, len(action), 8):
        name = f"game{start:03d}"
        if (OUT / (name + ".npz")).exists():
            continue
        results = []
        for i in range(start, start + 8):
            spec = replay[i]
            j = d.idx[spec["key"]]
            e = d.ep[j]
            t = spec["offset"] + 95
            state = rp.advance_to(e.shard, e.slot, t)
            keys = jax.random.split(jax.random.PRNGKey(840000 + i), 64 * 15).reshape(64, 15, 2)
            original = rp._slot_keys(e.shard, e.slot)[1][t : t + 15]
            tapes = jnp.concatenate((original[None], keys, keys[:15]))
            factual = d.starts[j] + t + np.arange(1, 16)
            result = {}
            for p in (0, 1):
                batches = [
                    many(state, tapes[k : k + 16], jnp.asarray(action[i, p], jnp.int32))
                    for k in range(0, 65, 16)
                ]
                move, r, dead, where, hp, asleep = jax.tree_util.tree_map(
                    lambda *x: np.concatenate(x)[:65], *batches
                )
                if not p:
                    for x, key in [(move, "step"), (r, "reward"), (dead, "end")]:
                        np.testing.assert_array_equal(x, src[key][i])
                    for typ, loc in zip(C.G.KINDS, where):
                        rel = d.l[f"s_{typ}_p"][factual].astype(int) - d.l["s_pos"][factual, None].astype(int)
                        seen = (np.abs(rel) <= [3, 4]).all(-1) & d.l[f"s_{typ}_m"][factual]
                        expect = np.where(seen, 31 + rel @ [9, 1], -1)
                        np.testing.assert_array_equal(loc[0], expect)
                    np.testing.assert_array_equal(hp[0], d.l["s_body"][factual, 0])
                for key, x in dict(
                    move=move, reward=r, dead=dead, hp=hp, asleep=asleep, **dict(zip(C.G.KINDS, where))
                ).items():
                    result.setdefault(key, []).append(x)
            results.append({k: np.stack(v) for k, v in result.items()})
        save(
            name,
            **{k: np.stack([r[k] for r in results]) for k in results[0]},
            action=action[start : start + 8],
        )
        output(start + 8)


if __name__ == "__main__":
    main()
