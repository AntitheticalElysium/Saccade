"""Post hoc failure localization for the gap to the old policy. No simulator quantity goes to any trained model."""

from analysis import gather, save, np, ROOT
from saccade import data as D, train as T
from craftax.craftax_classic.game_logic import is_near_block, BlockType
import jax, jax.numpy as jnp
import sys


def main(extended):
    env, params, reset, _, _ = D.RP.env_and_render()
    eps = D.load_split(T.load_cfg())["dev"]

    def replay(key, keys, acts):
        start = reset(key)[1]

        def step(s, incoming):
            r, a = incoming
            _, q, pay, end, _ = env.step(r, s, a, params)
            near = is_near_block(s, BlockType.CRAFTING_TABLE.value)
            return q, (
                pay,
                end,
                q.achievements,
                s.achievements,
                near,
                s.inventory.wood,
                s.inventory.stone,
                s.is_sleeping,
            )

        return jax.lax.scan(step, start, (keys, acts))[1]

    forward = jax.jit(jax.vmap(replay, in_axes=(0, 1, 0)))
    older = np.load(ROOT.parent / "20261217_memory_in_action/run/policy.npz")
    old = dict(
        rows=older["ep"],
        action=older["reference_act"],
        done=older["reference_death"],
        reward=older["reference_reward"],
        ach=older["reference_ach"],
    )
    results = {}
    keys = {}
    for name in ["older", "post", "prior", "revise"] + (
        ["live_00", "ramp_01", "live_10", "ramp_11"] if extended else []
    ):
        if name == "older":
            q = old
        elif name.startswith(("live", "ramp")):
            q = gather("games_" + name + "_revise")
        else:
            q = gather("games_motors_" + name)
        assert np.array_equal(q["rows"], old["rows"])
        actions = q["action"]
        b = 16 if name == "older" else 32
        rec = []
        for lo in range(0, len(actions), b):
            ix = q["rows"][lo : lo + b]
            init = jnp.stack([D.RP._slot_keys(eps[i].shard, eps[i].slot)[0] for i in ix])
            rng = jax.random.split(
                jax.random.PRNGKey((219011 if name == "older" else 77313) + lo), b * 256
            ).reshape(256, b, 2)
            chunk = forward(init, rng, jnp.array(actions[lo : lo + b], dtype=jnp.int32))
            rec.append([np.asarray(t) for t in chunk])
        pay, dead, ach, prev, table, wood, stone, sleep = [np.concatenate(v) for v in zip(*rec)]
        valid = np.c_[np.full(len(pay), True), ~q["done"][:, :-1].astype(bool)].cumprod(1).astype(bool)
        np.testing.assert_allclose(pay[valid], q["reward"][valid], atol=1e-6, rtol=0)
        assert np.array_equal(ach[valid], q["ach"][valid]) and np.array_equal(dead[valid], q["done"][valid])
        out = {}
        for typ, cmd, slot in [("wood", 11, 5), ("stone", 12, 13)]:
            parts = (wood >= 1) & ((stone >= 1) if cmd == 12 else True)
            opportunity = valid & ~prev[:, :, slot] & ~sleep & parts & table
            attempt = valid & ~prev[:, :, slot] & (actions == cmd)
            delivered = valid & ~prev[:, :, slot] & ach[:, :, slot]
            assert np.array_equal(attempt & opportunity, delivered)
            first = opportunity & (opportunity.cumsum(1) == 1)
            count = first.any(1)
            metrics = dict(
                able=count,
                usable=opportunity.sum(1),
                pressed=attempt.any(1),
                attempts=attempt.sum(1),
                no_table=(attempt & ~table).sum(1),
                missing_resources=(attempt & ~parts).sum(1),
                no_table_alone=(attempt & ~table & parts).sum(1),
                blocked_by_sleep=(attempt & sleep).sum(1),
                immediate=(first & delivered).any(1),
                achieved=delivered.any(1),
            )
            out[typ] = {k: float(v.mean()) for k, v in metrics.items()}
            out[typ].update(
                p_first=float(metrics["immediate"].sum() / count.sum()),
                p_eventual=float(metrics["achieved"].sum() / count.sum()),
                opportunities=int(count.sum()),
                success=int(metrics["achieved"].sum()),
            )
            keys.update({name + "_" + typ + "_" + k: v for k, v in metrics.items()})
        results[name] = out
        print(name, out["wood"], flush=True)
    tag = "mechanics_extended" if extended else "mechanics"
    np.savez_compressed(ROOT / (tag + ".npz"), episode=old["rows"], **keys)
    save(tag, results)


if __name__ == "__main__":
    main("--extended" in sys.argv)
