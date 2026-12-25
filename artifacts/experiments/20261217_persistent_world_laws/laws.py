"""Craftax Classic with per-world laws and respawn in the same world (arm; nothing in saccade/ or the package changes).

The game logic's numeric laws become fields of the env params, so a batch of worlds can each carry its own laws
(vmap over params). The patch is a set of exact source replacements, each asserted to occur the expected number of
times, compiled into a private module (the method of 20261122_rule_change/clock_curriculum_eda.py). With the standard
values the patched step is checked bit-identical to the package's (`check`).
"""
import inspect
import re
import sys
import types
from pathlib import Path

import jax
import jax.numpy as jnp
from flax import struct

from craftax.craftax_classic import game_logic as G
from craftax.craftax_classic.constants import BlockType
from craftax.craftax_classic.envs.craftax_symbolic_env import CraftaxClassicSymbolicEnvNoAutoReset
from craftax.craftax_classic.envs.craftax_state import EnvParams

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "d4_mamba_jepa"))

# name: (standard value, dtype); the hard-coded ones first, then the package's own EnvParams fields.
LAWS = {
    "cow_food": (6, jnp.int32), "water_drink": (1, jnp.int32), "plant_food": (4, jnp.int32),
    "hunger_period": (25.0, jnp.float32), "thirst_period": (20.0, jnp.float32), "fatigue_period": (30.0, jnp.float32),
    "recover_period": (25.0, jnp.float32), "zombie_damage": (2, jnp.int32), "zombie_sleep_damage": (7, jnp.int32),
    "zombie_cooldown": (5, jnp.int32), "skeleton_cooldown": (4, jnp.int32), "arrow_damage": (2, jnp.int32),
    "plant_ripe": (600, jnp.int32),
    "day_length": (300, jnp.int32), "zombie_health": (5, jnp.int32), "cow_health": (3, jnp.int32),
    "skeleton_health": (3, jnp.int32), "spawn_cow_chance": (0.1, jnp.float32),
    "spawn_zombie_base_chance": (0.02, jnp.float32), "spawn_zombie_night_chance": (0.1, jnp.float32),
    "spawn_skeleton_chance": (0.05, jnp.float32),
}


@struct.dataclass
class LawParams:
    max_timesteps: int = struct.field(pytree_node=False, default=10000)
    always_diamond: bool = struct.field(pytree_node=False, default=True)
    mob_despawn_distance: int = struct.field(pytree_node=False, default=14)
    fractal_noise_angles: tuple = struct.field(pytree_node=False, default=(None, None, None, None))
    cow_food: jax.Array = None
    water_drink: jax.Array = None
    plant_food: jax.Array = None
    hunger_period: jax.Array = None
    thirst_period: jax.Array = None
    fatigue_period: jax.Array = None
    recover_period: jax.Array = None
    zombie_damage: jax.Array = None
    zombie_sleep_damage: jax.Array = None
    zombie_cooldown: jax.Array = None
    skeleton_cooldown: jax.Array = None
    arrow_damage: jax.Array = None
    plant_ripe: jax.Array = None
    day_length: jax.Array = None
    zombie_health: jax.Array = None
    cow_health: jax.Array = None
    skeleton_health: jax.Array = None
    spawn_cow_chance: jax.Array = None
    spawn_zombie_base_chance: jax.Array = None
    spawn_zombie_night_chance: jax.Array = None
    spawn_skeleton_chance: jax.Array = None


def standard(n=None, **over):
    """LawParams with the standard laws (or overrides); with n, every law batched to [n]."""
    vals = {k: over.get(k, v) for k, (v, _) in LAWS.items()}
    arr = {k: (jnp.asarray(vals[k], LAWS[k][1]) if n is None else jnp.broadcast_to(jnp.asarray(vals[k], LAWS[k][1]), (n,)))
           for k in LAWS}
    return LawParams(**arr)


def stack(rows):
    """A list of {law: value} dicts -> batched LawParams [len(rows)]."""
    return LawParams(**{k: jnp.asarray([r.get(k, v) for r in rows], d) for k, (v, d) in LAWS.items()})


EDITS = [  # (old, new, expected count)
    ("def do_action(rng, state, action, static_params):", "def do_action(rng, state, action, static_params, params):", 1),
    ("state = do_action(_rng, state, action, static_params)", "state = do_action(_rng, state, action, static_params, params)", 1),
    ("jnp.minimum(9, state.player_food + 6)", "jnp.minimum(9, state.player_food + params.cow_food)", 1),
    ("jnp.minimum(9, state.player_drink + 1)", "jnp.minimum(9, state.player_drink + params.water_drink)", 1),
    ("jnp.minimum(9, state.player_food + 4)", "jnp.minimum(9, state.player_food + params.plant_food)", 1),
    ("def update_player_intrinsics(state, action):", "def update_player_intrinsics(state, action, params):", 1),
    ("state = update_player_intrinsics(state, action)", "state = update_player_intrinsics(state, action, params)", 1),
    ("new_hunger > 25", "new_hunger > params.hunger_period", 2),
    ("new_thirst > 20", "new_thirst > params.thirst_period", 2),
    ("new_fatigue > 30", "new_fatigue > params.fatigue_period", 2),
    ("new_recover > 25", "new_recover > params.recover_period", 2),
    ("is_attacking_player, 5, zombies.attack_cooldown[zombie_index] - 1",
     "is_attacking_player, params.zombie_cooldown, zombies.attack_cooldown[zombie_index] - 1", 1),
    ("is_attacking_player, 4, skeletons.attack_cooldown[skeleton_index] - 1",
     "is_attacking_player, params.skeleton_cooldown, skeletons.attack_cooldown[skeleton_index] - 1", 1),
    ("player_health=state.player_health - 2 * hit_player", "player_health=state.player_health - params.arrow_damage * hit_player", 1),
    ("def update_plants(state, static_params):", "def update_plants(state, static_params, params):", 1),
    ("state = update_plants(state, static_params)", "state = update_plants(state, static_params, params)", 1),
    ("growing_plants_age >= 600", "growing_plants_age >= params.plant_ripe", 1),
]
ZOMBIE = (r"zombie_damage = jax\.lax\.select\(\s*state\.is_sleeping,\s*7,\s*2,\s*\)",
          "zombie_damage = jax.lax.select(state.is_sleeping, params.zombie_sleep_damage, params.zombie_damage)")


def patched_module():
    src = inspect.getsource(G)
    for old, new, n in EDITS:
        assert src.count(old) == n, (old, src.count(old))
        src = src.replace(old, new)
    src, k = re.subn(ZOMBIE[0], ZOMBIE[1], src)
    assert k == 1
    mod = types.ModuleType("game_logic_laws")
    mod.__dict__["__file__"] = "<game_logic with per-world laws>"
    exec(compile(src, mod.__dict__["__file__"], "exec"), mod.__dict__)
    return mod


GL = patched_module()


class LawEnv(CraftaxClassicSymbolicEnvNoAutoReset):
    """The support-v2 env (Classic symbolic, no auto-reset) stepping the patched logic."""

    @property
    def default_params(self):
        return standard()

    def step_env(self, rng, state, action, params):
        state, reward = GL.craftax_step(rng, state, action, params, self.static_env_params)
        done = GL.is_game_over(state, params)
        return jax.lax.stop_gradient(self.get_obs(state)), jax.lax.stop_gradient(state), reward, done, {}


PLAYER = ("player_direction", "player_health", "player_food", "player_drink", "player_energy", "is_sleeping",
          "player_recover", "player_hunger", "player_thirst", "player_fatigue", "inventory", "achievements")
R = 5
OFFS = jnp.asarray(sorted(((a, b) for a in range(-R, R + 1) for b in range(-R, R + 1)), key=lambda o: (abs(o[0]) + abs(o[1]), o)),
                   jnp.int32)


def respawn(state, fresh, spawn):
    """Body reset from a freshly generated state's player fields; terrain, plants, time and light kept; creatures
    cleared (Classic keeps creatures only near the player: they despawn beyond 14 cells and respawn by its spawn rules;
    without this the zombies that caused a death stay at the spawn and kill the new body within ~20 steps); position =
    the nearest free cell to the world's spawn (Manhattan order within 5)."""
    s = state.replace(**{f: getattr(fresh, f) for f in PLAYER})
    s = s.replace(mob_map=jnp.zeros_like(s.mob_map),
                  **{m: getattr(s, m).replace(mask=jnp.zeros_like(getattr(s, m).mask)) for m in ("zombies", "cows", "skeletons", "arrows")})
    cand = spawn[None] + OFFS
    ok = jax.vmap(lambda p: G.is_position_in_bounds_not_in_wall_not_in_mob_not_in_lava(s, p))(cand)
    pos = jnp.where(ok.any(), cand[jnp.argmax(ok)], spawn)
    return s.replace(player_position=pos)


def dead(state):
    return (state.map[state.player_position[0], state.player_position[1]] == BlockType.LAVA.value) | (state.player_health <= 0)


def check(n_steps=400, seed=0):
    """Patched logic with standard laws == the package's logic, step for step (random actions, same keys)."""
    from craftax.craftax_env import make_craftax_env_from_name
    base = make_craftax_env_from_name("Craftax-Classic-Symbolic-v1", auto_reset=False)
    env = LawEnv()
    k = jax.random.PRNGKey(seed)
    _, s0 = base.reset(k, base.default_params)
    _, s1 = env.reset(k, standard())
    assert all(bool(jnp.array_equal(a, b)) for a, b in zip(jax.tree.leaves(s0), jax.tree.leaves(s1)))

    @jax.jit
    def run(s0, s1, k):
        def body(c, kk):
            a0, a1 = c
            ka, ks = jax.random.split(kk)
            act = jax.random.randint(ka, (), 0, 17)
            _, n0, r0, d0, _ = base.step(ks, a0, act, base.default_params)
            _, n1, r1, d1, _ = env.step(ks, a1, act, standard())
            same = jnp.stack([jnp.array_equal(x, y) for x, y in zip(jax.tree.leaves(n0), jax.tree.leaves(n1))]).all()
            return (n0, n1), (same & (r0 == r1) & (d0 == d1), d0)
        return jax.lax.scan(body, (s0, s1), jax.random.split(k, n_steps))[1]
    same, done = run(s0, s1, k)
    first = int(jnp.argmax(done)) if bool(done.any()) else n_steps
    return bool(same[:first + 1].all()), first


if __name__ == "__main__":
    for seed in range(4):
        print("parity", seed, check(seed=seed))
