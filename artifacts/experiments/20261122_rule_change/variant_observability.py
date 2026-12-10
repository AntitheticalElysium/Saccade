"""CPU audit of two native Classic parameters, without training a world or policy.

Day length uses paired 300/450-step render fragments with the same initial
phase, map, and noise keys. The pixel observer is fitted on other scenes and
sees the frame's RGB means and standard deviations, with no game clock.
Spawn rate uses real DEV labels and an optimistic Bernoulli observer.
"""

import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax
import jax.numpy as jnp
import numpy as np
from craftax.craftax_classic.constants import Action, OBS_DIM
from craftax.craftax_classic.game_logic import calculate_light_level

from artifacts.eda import replay as RP

ROOT = Path(__file__).resolve().parents[3]
LABELS = ROOT / "artifacts/eda/s0/s0_dev_labels.npz"
HORIZONS = np.array([0, 1, 2, 4, 8, 16, 32, 64])
PERIODS = (300, 450)
PHASES = np.arange(150)
SEED = 221169


def spawn_visibility(labels):
    """Track inactive-to-active slots up to the next observed inactivity."""
    onsets = visible_onsets = visible_do_with_health = 0
    ordinary = ordinary_in_view = ordinary_within_nine = 0
    delays, ordinary_delays = [], []
    offset = action_offset = 0
    for length in labels["ep_T"]:
        sl = slice(offset, offset + length + 1)
        active = labels["s_zombies_m"][sl]
        health = labels["s_zombies_hp"][sl]
        relative = labels["s_zombies_p"][sl] - labels["s_pos"][sl, None, :]
        visible = (abs(relative) <= np.asarray(OBS_DIM) // 2).all(-1) & active
        for step, slot in zip(*np.nonzero(~active[:-1] & active[1:])):
            onset = step + 1
            do = labels["t_action"][action_offset + step] == Action.DO.value
            in_view = bool(visible[onset, slot])
            onsets += 1
            visible_onsets += int(in_view)
            visible_do_with_health += int(in_view and do and health[step, slot] > 0)
            if not do:
                ordinary += 1
                ordinary_in_view += int(in_view)
                ordinary_within_nine += int(abs(relative[onset, slot]).sum() <= 9)
            inactive = np.flatnonzero(~active[onset:, slot])
            stop = onset + inactive[0] if len(inactive) else len(active)
            seen = np.flatnonzero(visible[onset:stop, slot])
            if len(seen):
                delays.append(int(seen[0]))
                if not do:
                    ordinary_delays.append(int(seen[0]))
        offset += length + 1
        action_offset += length
    return {"episodes": len(labels["ep_T"]), "transitions": int(labels["ep_T"].sum()),
            "inactive_to_active": onsets, "in_view_at_activation": visible_onsets,
            "in_view_on_do_with_positive_previous_health": visible_do_with_health,
            "visible_before_next_inactive": len(delays),
            "non_do": {"inactive_to_active": ordinary, "in_view_at_activation": ordinary_in_view,
                       "within_manhattan_nine": ordinary_within_nine,
                       "visible_before_next_inactive": len(ordinary_delays),
                       "delay_to_first_visibility_25_50_75": np.quantile(ordinary_delays, [.25, .5, .75]).tolist()}}


def bernoulli_accuracy(p, q, n):
    """Equal-prior Bayes accuracy given n observed independent Bernoulli draws."""
    def mass(k, x):
        return math.comb(n, k) * x ** k * (1 - x) ** (n - k)

    return 0.5 * sum(max(mass(k, p), mass(k, q)) for k in range(n + 1))


def spawn_oracle(params):
    # Doubling the whole rate is a deliberately strong alternative.
    result = {}
    for light in (1.0, 0.5, 0.0):
        p = params.spawn_zombie_base_chance + params.spawn_zombie_night_chance * (1 - light) ** 2
        q = 2 * p
        result[str(light)] = {"probability_a": p, "probability_b": q,
                              "accuracy_at": {str(n): bernoulli_accuracy(p, q, n) for n in (1, 8, 32, 64)},
                              "opportunities_to_80": next(n for n in range(1, 600) if bernoulli_accuracy(p, q, n) >= .8),
                              "opportunities_to_90": next(n for n in range(1, 600) if bernoulli_accuracy(p, q, n) >= .9)}
    return result


def light_schedule(params, elapsed):
    levels = []
    for period in PERIODS:
        steps = (period // len(PHASES)) * PHASES[:, None] + elapsed[None, :]
        changed = params.replace(day_length=period)
        levels.append(np.asarray(calculate_light_level(jnp.asarray(steps), changed)))
    result = np.stack(levels)
    assert np.max(abs(result[0, :, 0] - result[1, :, 0])) < 1e-6
    result[1, :, 0] = result[0, :, 0]
    return result


def light_oracle(light):
    """Best classification from the known set of 8-bit light histories."""
    quantized = np.rint(255 * light).astype(int)
    result = {}
    for i, horizon in enumerate(HORIZONS):
        a, b = (Counter(map(tuple, v[:, :i + 1])) for v in quantized)
        result[str(horizon)] = sum(max(a[k], b[k]) for k in a.keys() | b.keys()) / (2 * len(PHASES))
    return result


def renderer_samples(labels, frame, light, scenes, phases_per_scene):
    rng = np.random.default_rng(SEED)
    episodes = rng.choice(np.flatnonzero(labels["ep_T"] >= 65), scenes, replace=False)

    def render(state, value, key):
        pixels = frame(state.replace(light_level=value, state_rng=key))[:49].astype(jnp.float32)
        return pixels

    by_frame = jax.vmap(render, in_axes=(None, 0, 0))

    @jax.jit
    def compare(state, levels, keys):
        a = by_frame(state, levels[0], keys)
        b = by_frame(state, levels[1], keys)
        ab = jnp.stack((a, b))
        stats = jnp.concatenate([ab.mean((2, 3)), ab.std((2, 3))], -1)
        pixel_rms = ((a - b) ** 2).mean((1, 2, 3)) ** .5
        return stats, pixel_rms

    data, differences, identifiers = [], [], []
    for i, e in enumerate(episodes):
        t = int(rng.integers(16, min(labels["ep_T"][e], 420)))
        state = RP.advance_to(int(labels["ep_shard"][e]), int(labels["ep_slot"][e]), t)
        phases = rng.choice(PHASES, phases_per_scene, replace=False)
        levels = light[:, phases].reshape(2, -1)
        keys = jax.random.split(jax.random.fold_in(jax.random.PRNGKey(SEED), i), levels.shape[1])
        stats, distance = map(np.asarray, compare(state, jnp.asarray(levels), keys))
        data.append(stats.reshape(2, phases_per_scene, len(HORIZONS), 6))
        differences.append(distance.reshape(phases_per_scene, len(HORIZONS)))
        identifiers.append({"episode": int(e), "frame": t, "phase_anchors": phases.tolist()})
    return np.stack(data), np.concatenate(differences), identifiers


def held_scene_probe(data):
    """Fixed quadratic ridge classifier with four folds split by whole scene."""
    scenes, _, phases, _, channels = data.shape
    targets = np.broadcast_to(np.array([-1, 1]).reshape(1, 2, 1), (scenes, 2, phases))
    result = {}
    for i, horizon in enumerate(HORIZONS):
        cumulative = data[..., :i + 1, :]
        x = np.concatenate((cumulative[..., :1, :], cumulative[..., 1:, :] - cumulative[..., :1, :]), -2)
        x = x.reshape(scenes, 2, phases, (i + 1) * channels).astype(np.float64)
        ii, jj = np.triu_indices(x.shape[-1])
        correct = np.zeros_like(targets, dtype=bool)
        for fold in range(4):
            test = np.arange(scenes) % 4 == fold
            train = x[~test].reshape(-1, x.shape[-1])
            mean, std = train.mean(0), train.std(0).clip(min=1e-6)
            standard = (x - mean) / std
            features = np.concatenate((standard, standard[..., ii] * standard[..., jj]), -1)
            train = features[~test].reshape(-1, features.shape[-1])
            avg = train.mean(0)
            train = train - avg
            weight = np.linalg.solve(train.T @ train / len(train) + .02 * np.eye(train.shape[-1]),
                                     train.T @ targets[~test].ravel() / len(train))
            correct[test] = np.where((features[test] - avg) @ weight >= 0, 1, -1) == targets[test]
        rates = correct.mean((1, 2))
        draws = np.random.default_rng(11).integers(0, scenes, (4000, scenes))
        result[str(horizon)] = {"accuracy": float(rates.mean()),
                                "held_scene_bootstrap_95": np.quantile(rates[draws].mean(1), [.025, .975]).tolist()}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--scenes", default=24, type=int)
    parser.add_argument("--phases", default=32, type=int)
    args = parser.parse_args()
    _, params, _, _, frame = RP.env_and_render()
    with np.load(LABELS) as npz:
        labels = {k: npz[k] for k in ("ep_T", "ep_slot", "ep_shard", "s_zombies_m", "s_zombies_p", "s_zombies_hp",
                                      "s_pos", "t_action")}
    spawn = {"dev_visibility": spawn_visibility(labels), "perfect_opportunity_observer": spawn_oracle(params)}
    print("spawn", json.dumps(spawn), flush=True)
    full_light = light_schedule(params, np.arange(HORIZONS[-1] + 1))
    daylight = full_light[0, :, 0] >= .5
    crossing = {}
    for h in (8, 16, 32, 64):
        crosses = (full_light[:, :, 1:h + 1] < .5).any(-1)
        crossing[str(h)] = int(((crosses[0] != crosses[1]) & daylight).sum())
    light = full_light[:, :, HORIZONS]
    stats, pixel_rms, scenes = renderer_samples(labels, frame, light, args.scenes, args.phases)
    assert (pixel_rms[:, 0] == 0).all(), "the start frame leaks the period"
    day = {"periods": PERIODS, "scenes": scenes, "fixed_scene_pairs": len(pixel_rms),
           "oracle_quantized_light_accuracy": light_oracle(light), "held_scene_pixel_probe": held_scene_probe(stats),
           "phase_anchors_starting_in_daylight": int(daylight.sum()), "different_night_crossing": crossing,
           "pixel_rms": {str(h): {"median": float(np.median(pixel_rms[:, i])),
                                  "exactly_identical": float((pixel_rms[:, i] == 0).mean())}
                         for i, h in enumerate(HORIZONS)}}
    print("day", json.dumps({k: v for k, v in day.items() if k != "scenes"}), flush=True)
    args.out.write_text(json.dumps({"day_length": day, "zombie_spawning": spawn}, indent=2) + "\n")


if __name__ == "__main__":
    main()
