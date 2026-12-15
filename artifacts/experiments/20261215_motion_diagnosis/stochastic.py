"""Same real state, same command tape, fresh environment randomness. No rendering, no learned model."""

import time
import sys
import numpy as np
from .metrics import read, load, dump, estimate, eq, until, ROOT


def build():
    from .lib import save, D, T
    import torch
    import jax
    import jax.numpy as jnp

    torch.set_num_threads(1)
    rp = D.RP
    _, _, _, step, _ = rp.env_and_render()
    cfg = T.load_cfg()
    eps = {e.key: e for e in D.load_split(cfg)["dev"]}

    @jax.jit
    def many(s, ks, actions):
        def future(keys):
            def one(st, pair):
                k, a = pair
                _, n, r, d, _ = step(k, st, a)
                return n, (n.player_position - st.player_position, r, d)

            return jax.lax.scan(one, s, (keys, actions))[1]

        return jax.vmap(future)(ks)

    rows = []
    tic = time.monotonic()
    for i, item in enumerate(read("extra_games")):
        ep = eps[item["key"]]
        t = item["offset"] + 95
        s = rp.advance_to(ep.shard, ep.slot, t)
        observed = rp._slot_keys(ep.shard, ep.slot)[1][t : t + 15]
        f = D.episode_fields(ep)
        a = f["actions_taken"][t : t + 15].int().numpy()
        real = np.diff(D.position(cfg["memory"]["sensor"], ep, np.arange(t, t + 16)), axis=0)
        rng = jax.random.PRNGKey(840000 + i)
        ks = jax.random.split(rng, 64 * 15).reshape(64, 15, 2)
        # Original random tape and three equal-size chunks plus a final chunk, discarding padding.
        keys = jnp.concatenate((observed[None], ks, ks[:15]))
        q = [many(s, keys[j : j + 16], jnp.asarray(a)) for j in range(0, len(keys), 16)]
        moves, r, end = [np.concatenate([np.asarray(v) for v in col], axis=0)[:65] for col in zip(*q)]
        np.testing.assert_array_equal(moves[0], real)
        np.testing.assert_array_equal(r[0], f["rewards"][t : t + 15].numpy())
        np.testing.assert_array_equal(end[0], f["terminated"][t : t + 15].numpy())
        rows.append(dict(episode=ep.key, actions=a, step=moves, reward=r, end=end))
        if (i + 1) % 16 == 0:
            print("real continuations", i + 1, round(time.monotonic() - tic, 1), flush=True)
    save(ROOT / "stochastic.npz", **{k: np.stack([r[k] for r in rows]) for k in rows[0]})


def score():
    from .trajectory import select
    from .attribute import labels

    x = select(False, True)
    z = load("stochastic")
    ix = np.argsort(z["episode"]).repeat(2)
    np.testing.assert_array_equal(z["episode"][ix], x["episode"][:, 0])
    np.testing.assert_array_equal(z["actions"][ix], x["action"])
    np.testing.assert_array_equal(z["step"][ix, 0], x["actual"])
    np.testing.assert_array_equal(z["reward"][ix, 0], x["r"])
    cause, *_ = labels(x, True)
    moves = z["step"][ix, 1:]
    ends = z["end"][ix, 1:]
    truth = x["actual"]
    step = x["native_step"]
    mismatch = ~eq(step, truth)
    first = mismatch & until(mismatch)
    game_miss = ~eq(moves, truth[:, None])
    elig = until(game_miss) & until(ends)
    game_first = game_miss & elig
    sim_first = mismatch & until(mismatch) & until(x["native_stop"])
    match_count = (elig & eq(moves, step[:, None])).sum(1)
    total = elig.sum(1)
    ep = x["episode"][:, 0]
    summary = {}
    for label, mask in [("all", first), ("live", sim_first)] + [
        (tag, first & (cause == tag)) for tag in ["creature", "moved", "sleep", "terrain", "other"]
    ]:
        ok = total[mask] > 0
        vals = match_count[mask][ok]
        num = total[mask][ok]
        summary[label] = dict(
            n=int(mask.sum()),
            supported=int(ok.sum()),
            any=int((vals > 0).sum()),
            none=int((vals == 0).sum()),
            frequent=int((vals * 10 >= num).sum()),
            majority=int((vals * 2 >= num).sum()),
            mean=estimate(ep, match_count / total.clip(min=1), mask & (total > 0)),
            minimum_survivors=int(num.min()) if ok.any() else None,
        )

    # If a sampled trajectory died before 15, no further moves are judged in this measure.
    def relative(pred):
        return estimate(ep, pred, b=game_first.any(-1).mean(1))

    summary["movement_failure_first"] = relative(sim_first.any(1))
    summary["or_early_death"] = estimate(
        ep,
        (sim_first.any(1) | x["native_stop"][:, :-1].any(1)),
        b=(game_first.any(2) | ends[:, :, :-1].any(-1)).mean(1),
    )
    summary["any_end"] = estimate(ep, x["native_stop"].any(1), b=ends.any(2).mean(1))
    summary["engine_support"] = int((np.any(game_first, axis=(1, 2))).sum() // 2)
    summary["engine_draws"] = len(z["episode"]) * 64
    for kind in ["moved", "creature", "terrain", "sleep", "other"]:
        summary["excess_" + kind] = estimate(
            ep, (sim_first & (cause == kind)).any(1), b=(game_first & (cause == kind)[:, None]).any(2).mean(1)
        )
    print(summary["movement_failure_first"], summary["all"])
    dump("stochastic", summary)


if __name__ == "__main__":
    if "score" in sys.argv:
        score()
    else:
        build()
