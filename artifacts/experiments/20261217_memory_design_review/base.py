"""CPU simulation helpers. Import the reviewed implementation directly."""

import sys
from pathlib import Path
import json
import numpy as np  # noqa: F401
import jax
import jax.numpy as jnp

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "run"
sys.path.insert(0, str(ROOT.parent / "20261217_persistent_world_laws"))
import persistent as P  # noqa: E402
import ranges as R  # noqa: E402, F401

L = P.Lw
G = L.GL
NAMES = ["zombies", "skeletons", "cows"]


def save(name, v):
    (OUT / (name + ".json")).write_text(
        json.dumps(v, allow_nan=False, indent=1, default=lambda u: u.tolist()) + "\n"
    )


def clear(s, s0, spawn):
    # Restore environment-initialized transient arrays, including masked positions and cooldowns.
    b = L.respawn(s, s0, spawn)
    return b.replace(
        **{
            key: getattr(s0, key)
            for key in ("mob_map", "zombies", "skeletons", "cows", "arrows", "arrow_directions")
        }
    )


def show(s):
    return {
        k: [int(x) for x in jnp.stack([getattr(s, k).mask.sum(), getattr(s, k).health[0]])] for k in NAMES
    }


def check():
    env = L.LawEnv()
    args = L.standard(
        spawn_cow_chance=0.0,
        spawn_skeleton_chance=0.0,
        spawn_zombie_night_chance=0.0,
        spawn_zombie_base_chance=0.0,
    )

    @jax.jit
    def run(key):
        start = env.reset(key, args)[1]
        pos = start.player_position
        nearby = pos + jnp.array([1, 0])
        m = start.zombies
        st = start.replace(
            player_health=jnp.int32(0),
            zombies=m.replace(
                position=m.position.at[0].set(nearby),
                health=m.health.at[0].set(5),
                mask=m.mask.at[0].set(True),
                attack_cooldown=m.attack_cooldown.at[0].set(2),
            ),
            mob_map=start.mob_map.at[nearby[0], nearby[1]].set(True),
        )
        res = []
        for method in (L.respawn, clear):
            s = method(st, start, pos)
            res.append(s)
            for a in [0, 5]:
                res.append(env.step(key, s, jnp.int32(a), args)[1])
        return res

    s = run(jax.random.PRNGKey(700))
    results = {
        k: dict(
            count_and_slot_zero_health=show(t),
            cooldown=int(t.zombies.attack_cooldown[0]),
            map_count=int(t.mob_map.sum()),
        )
        for k, t in zip(["old", "old_noop", "old_do", "full", "full_noop", "full_do"], s)
    }
    print(results)
    assert bool(s[2].zombies.mask[0])
    assert not s[0].zombies.mask.any() and not s[1].zombies.mask.any()
    assert not s[3].zombies.mask.any() and not s[4].zombies.mask.any() and not s[5].zombies.mask.any()
    save("reset", results)


if __name__ == "__main__":
    check()


def restart(s, s0, spawn):
    # The old avatar is gone. Test spawn occupancy without treating the departed body as an obstacle.
    gone = s.replace(player_position=jnp.full_like(s.player_position, -100))
    return clear(gone, s0, spawn)
