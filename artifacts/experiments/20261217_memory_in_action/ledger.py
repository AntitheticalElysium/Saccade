"""Evaluator-only reward availability. Replay identical actions with recognition flags cleared."""

from .core import OLD, np, D, S, save, restore, log, RUN, cat, time, P
from importlib import import_module
import jax
import jax.numpy as jnp


def collect():
    L = dict(np.load(S.LABELS / "s0_dev_labels.npz"))
    ep = S.episodes(L)
    steps = L["ep_T"].astype(int)
    ready = np.r_[0, (steps + 1).cumsum()[:-1]]
    off = ready - np.arange(len(steps))
    p = OLD.data("dev_panel")
    a = p["CTRL"]
    qs = p["rows"]
    g = import_module(P + ".engine").load("dev")
    env, params, _, _, _ = D.RP.env_and_render()

    @jax.jit
    def burn(rk, keys, control, times):
        _, s = env.reset(rk, params)

        def tick(s, x):
            k, a = x
            clear = s.replace(achievements=jnp.zeros_like(s.achievements))
            _, n, r, end, _ = env.step(k, clear, a, params)
            earned = n.achievements
            cur = n.replace(achievements=s.achievements | earned)
            true = r - (s.achievements & earned).sum()
            return cur, (clear, earned, true, end, n.player_position)

        _, (states, earned, true, end, pos) = jax.lax.scan(tick, s, (keys, control))
        return jax.tree.map(lambda z: z[times], states), earned, true, end, pos

    @jax.jit
    def evaluate(root, keys, plan):
        def route(cmds):
            def trial(tape):
                def act(s, x):
                    k, c = x
                    _, u, r, d, _ = env.step(k, s, c, params)
                    return u, (u.player_position - s.player_position, r, d, u.achievements & ~s.achievements)

                return jax.lax.scan(act, root, (tape, cmds))[1]

            return jax.vmap(trial)(keys)

        return jax.vmap(route)(plan)

    tic = time.monotonic()
    for lo in range(0, len(ep), 32):
        name = f"ledger{lo:04d}"
        if (RUN / (name + ".npz")).exists():
            continue
        seq = []
        pan = []
        for i in range(lo, min(lo + 32, len(ep))):
            e = ep[i]
            n = e.T
            acts = D.episode_fields(e)["actions_taken"].numpy()
            bucket = next(v for v in D.RP.BUCKETS if v >= n)
            rk, ks = D.RP._slot_keys(e.shard, e.slot)
            idx = np.flatnonzero(qs[:, 0] == i)
            when = qs[idx, 1]
            take = np.zeros(6, np.int32)
            take[: len(idx)] = when
            states, earned, true, end, xy = burn(
                rk, ks[:bucket], np.pad(acts, (0, bucket - n)).astype("i"), take
            )
            ii = off[i] + np.arange(n)
            jj = ready[i] + np.arange(n) + 1
            np.testing.assert_allclose(true[:n], L["t_reward"][ii], atol=1e-6)
            np.testing.assert_array_equal(end[:n], L["t_terminated"][ii])
            np.testing.assert_array_equal(xy[:n], L["s_pos"][jj])
            np.testing.assert_array_equal(
                np.maximum.accumulate(np.asarray(earned[:n]), axis=0), L["s_ach"][jj]
            )
            seq.append(np.asarray(earned[:n]))
            for j, rid in enumerate(idx):
                s = jax.tree.map(lambda x: x[j], states)
                keys = jax.random.split(jax.random.PRNGKey(31561 + int(rid)), 80).reshape(16, 5, 2)
                delta, reward, dead, won = map(np.asarray, evaluate(s, keys, a.astype("i")))
                flags = L["s_ach"][ready[i] + when[j]]
                np.testing.assert_array_equal(delta, g["steps"][rid])
                np.testing.assert_array_equal(dead, g["dead"][rid])
                actual = reward - (won & flags).sum(-1)
                np.testing.assert_allclose(actual, g["reward"][rid], atol=1e-6)
                live = (dead.cumsum(2) - dead) == 0
                # Which previous award can change the last interaction, and by how much?
                credit = (won * live[..., None]).mean(1)
                pan.append((rid, credit))
        ids, v = zip(*pan)
        save(name, fired=np.concatenate(seq), idx=np.array(ids), opportunity=np.stack(v).astype("f"))
        if lo % 128 == 0:
            log(lo, round(time.monotonic() - tic, 1))
    blocks = [restore(f"ledger{k:04d}") for k in range(0, len(ep), 32)]
    z = cat(blocks)
    np.testing.assert_array_equal(z["idx"], np.arange(len(qs)))
    assert len(z["fired"]) == L["ep_T"].sum()
    save("ledger", **z)
    log("replayed", len(z["fired"]), len(qs))


if __name__ == "__main__":
    collect()
