"""Audit stock clock evidence and paired replay coverage for a shorter thirst clock.

Uses sampled DEV trajectories for simulator replay and all archived DEV labels
for the descriptive coverage audit. Simulator rules are changed in memory.
"""

import argparse
from collections import Counter
import inspect
import json
import os
from pathlib import Path
import types

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax
import jax.numpy as jnp
import numpy as np
from craftax.craftax_classic import game_logic as game
from craftax.craftax_classic.constants import Action, BlockType, DIRECTIONS

from artifacts.eda import replay as RP

ROOT = Path(__file__).resolve().parents[3]
LABELS = ROOT / "artifacts/eda/s0/s0_dev_labels.npz"
RULES = {"thirst": (2, 21), "hunger": (1, 26), "fatigue": (3, 31)}
SEED = 221177
ALT_PERIOD = 15


def quantile_median(xs):
    return float(np.median(xs)) if len(xs) else None


def first_run(body, asleep, resets, cell, spacing, count):
    """One uninterrupted awake interval or triple, excluding possible resets."""
    drops = np.flatnonzero(np.diff(body[:, cell].astype(int)) == -1) + 1
    for i in range(len(drops) - count + 1):
        run = drops[i:i + count]
        if not (np.diff(run) == spacing).all():
            continue
        lo, hi = run[0], run[-1]
        if asleep[lo - 1:hi + 1].any() or resets[lo:hi].any():
            continue
        return run.tolist()
    return None


def coverage(intervals, triples, episodes):
    return {"episodes": episodes, "clean_intervals": len(intervals), "clean_triples": len(triples),
            "second_drop_median": quantile_median([r[1] for r in intervals]),
            "third_drop_median": quantile_median([r[2] for r in triples]),
            "by_step": {str(t): {"interval": sum(r[1] <= t for r in intervals),
                                 "triple": sum(r[2] <= t for r in triples)} for t in (64, 128, 212, 256)},
            "same_chunk_given_triple": {str(c): quantile_median([max(0., (c - (r[2] - r[0] + 1)) / c)
                                                                 for r in triples]) for c in (64, 256)}}


def corpus_audit(labels, state_offsets, action_offsets):
    clocks = {name: {"no_do": ([], []), "rule_specific": ([], [])} for name in RULES}
    audited_hits = {"awake_adjacent_drop": [0, 0], "asleep_adjacent_drop": [0, 0]}
    directions = np.asarray(DIRECTIONS)
    for e in range(len(labels["ep_T"])):
        s = slice(state_offsets[e], state_offsets[e + 1])
        a = slice(action_offsets[e], action_offsets[e + 1])
        body, asleep, act = labels["s_body"][s], labels["s_sleep"][s], labels["t_action"][a]
        do = act == Action.DO.value
        offset = directions[labels["s_dir"][s][:-1]]
        front = labels["s_view"][s][np.arange(len(act)), 3 + offset[:, 0], 4 + offset[:, 1]]
        grid = labels["s_zombies_p"][s]
        position = labels["s_pos"][s]
        cow_in_front = ((labels["s_cows_p"][s][:-1] == (position[:-1] + offset)[:, None]).all(2)
                        & labels["s_cows_m"][s][:-1]).any(1)
        # A failed cow attack is excluded too. Capped meals and drinks can
        # reset the clock even when the corresponding HUD digit stays put.
        resets = {"thirst": do & (front == BlockType.WATER.value),
                  "hunger": do & ((front == BlockType.RIPE_PLANT.value) | cow_in_front),
                  "fatigue": np.zeros_like(do)}
        for name, (cell, period) in RULES.items():
            for kind, mask in (("no_do", do), ("rule_specific", resets[name])):
                for count in (2, 3):
                    run = first_run(body, asleep, mask, cell, period, count)
                    if run is not None:
                        clocks[name][kind][count - 2].append(run)
        # A new cooldown of five corroborates attribution to a zombie that
        # was adjacent before the step. This is not a complete attack oracle.
        visible = labels["s_zombies_m"][s]
        adjacent = visible[:-1] & (abs(grid[:-1] - position[:-1, None]).sum(-1) == 1)
        reset = (labels["s_zombies_cd"][s][1:] == 5) & visible[1:]
        damage = np.diff(body[:, 0].astype(int)) < 0
        for tag, sleeping in (("awake_adjacent_drop", ~asleep[:-1]), ("asleep_adjacent_drop", asleep[:-1])):
            proxy = damage & adjacent.any(1) & sleeping
            audited_hits[tag][0] += int(proxy.sum())
            audited_hits[tag][1] += int((proxy & (adjacent & reset).any(1)).sum())
    return {"clocks": {name: {kind: coverage(a, b, len(labels["ep_T"])) for kind, (a, b) in bands.items()}
                       for name, bands in clocks.items()},
            "damage_proxy_events_and_adjacent_cooldown_reset": audited_hits}


def shorter_thirst_step():
    source = inspect.getsource(game.update_player_intrinsics)
    assert source.count("new_thirst > 20") == 2
    namespace = dict(vars(game))
    changed = source.replace("new_thirst > 20", f"new_thirst > {ALT_PERIOD - 1}")
    exec(compile(changed, "<shorter thirst period>", "exec"), namespace)
    return types.FunctionType(game.craftax_step.__code__, namespace)


def simulator_scan(env, params, step):
    static = env.static_env_params

    def read(state):
        body = jnp.stack([state.player_health, state.player_food, state.player_drink, state.player_energy])
        front = state.player_position + DIRECTIONS[state.player_direction]
        water = state.map[front[0], front[1]] == BlockType.WATER.value
        return body, state.is_sleeping, state.player_position, state.zombies.mask, state.zombies.position, water

    @jax.jit
    def run(initial, keys, actions):
        def advance(state, inputs):
            key, action = inputs
            next_state, reward = step(key, state, action, params, static)
            done = env.is_terminal(next_state, params)
            return next_state, (read(next_state), reward, done)

        _, (states, rewards, done) = jax.lax.scan(advance, initial, (keys, actions))
        states = jax.tree.map(lambda first, later: jnp.concatenate((first[None], later)), read(initial), states)
        return states, rewards, done

    return run


def stopping_frame(done, source_length):
    terminal = np.flatnonzero(done[:source_length])
    return int(terminal[0] + 1) if len(terminal) else source_length


def replay_sample(labels, so, ao, episodes, steps):
    env, params, reset, _, _ = RP.env_and_render()
    stock = simulator_scan(env, params, game.craftax_step)
    shorter = simulator_scan(env, params, shorter_thirst_step())
    rows = []
    for e in episodes:
        shard, slot = int(labels["ep_shard"][e]), int(labels["ep_slot"][e])
        n = min(int(labels["ep_T"][e]), steps)
        source = labels["t_action"][ao[e]:ao[e] + n]
        actions = jnp.zeros(steps, dtype=jnp.int32).at[:n].set(source)
        reset_key, keys = RP._slot_keys(shard, slot)
        _, initial = reset(reset_key)
        a, b = (jax.tree.map(np.asarray, f(initial, keys[:steps], actions)) for f in (stock, shorter))
        (ab, asl, ap, azm, azp, aw), ar, ad = a
        (bb, bsl, bp, bzm, bzp, bw), br, bd = b
        i = slice(so[e], so[e] + n + 1)
        j = slice(ao[e], ao[e] + n)
        for read, name in ((ab, "s_body"), (asl, "s_sleep"), (ap, "s_pos"), (azm, "s_zombies_m"), (azp, "s_zombies_p")):
            np.testing.assert_array_equal(read[:n + 1], labels[name][i], err_msg=f"episode {e}: {name}")
        np.testing.assert_allclose(ar[:n], labels["t_reward"][j], atol=1e-6, rtol=0)
        np.testing.assert_array_equal(ad[:n], labels["t_terminated"][j])
        end = stopping_frame(bd, n)
        common = min(end, n)
        body_other = (ab[:common + 1, [0, 1, 3]] != bb[:common + 1, [0, 1, 3]]).any(1)
        position = (ap[:common + 1] != bp[:common + 1]).any(1)
        mobs = (azm[:common + 1] != bzm[:common + 1]).any(1)
        mobs |= ((azp[:common + 1] != bzp[:common + 1]).any(2) & (azm[:common + 1] | bzm[:common + 1])).any(1)
        impact = body_other | position | mobs | (asl[:common + 1] != bsl[:common + 1])
        impact[1:] |= (abs(ar[:common] - br[:common]) > 1e-6) | (ad[:common] != bd[:common])
        first_non_drink = np.flatnonzero(impact)
        early = min(common, 64)
        row = {"episode": int(e), "stock_frames": n, "shorter_frames": end,
               "first_non_drink_divergence": int(first_non_drink[0]) if first_non_drink.size else None,
               "early_drink": [ab[1:early + 1, 2].tolist(), bb[1:early + 1, 2].tolist()]}
        for name, body, sleep, water, stop, period in (("stock", ab, asl, aw, n, 21),
                                                      ("shorter", bb, bsl, bw, end, ALT_PERIOD)):
            do = source[:stop] == Action.DO.value
            row[name] = {kind: {str(count): first_run(body[:stop + 1], sleep[:stop + 1], mask, 2, period, count)
                                for count in (2, 3)}
                         for kind, mask in (("no_do", do), ("rule_specific", do & water[:stop]))}
        rows.append(row)
    return rows


def snapshot_probe(rows):
    """Can one digit, with or without elapsed age, reveal the rule?"""
    results = {}
    for name, key in (("digit_only", lambda t, d: d), ("elapsed_and_digit", lambda t, d: (t, d))):
        scores = {"before_step_15": [0., 0], "steps_21_to_64": [0., 0]}
        for fold in range(4):
            train = [Counter() for _ in range(2)]
            for i, row in enumerate(rows):
                if i % 4 != fold:
                    for rule, digits in enumerate(row["early_drink"]):
                        train[rule].update(key(t, d) for t, d in enumerate(digits, 1))
            for row in rows[fold::4]:
                for rule, digits in enumerate(row["early_drink"]):
                    for t, d in enumerate(digits, 1):
                        if 15 <= t < 21:
                            continue
                        bucket = "before_step_15" if t < 15 else "steps_21_to_64"
                        clue = key(t, d)
                        own, other = train[rule][clue], train[1 - rule][clue]
                        scores[bucket][0] += 1. if own > other else .5 if own == other else 0.
                        scores[bucket][1] += 1
        results[name] = {period: {"examples": n, "accuracy": score / n} for period, (score, n) in scores.items()}
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=96)
    parser.add_argument("--steps", type=int, default=256)
    args = parser.parse_args()
    with np.load(LABELS) as file:
        keys = ("s_body", "s_sleep", "s_pos", "s_dir", "s_view", "s_zombies_p", "s_zombies_m", "s_zombies_cd", "s_cows_p", "s_cows_m",
                "t_action", "t_reward", "t_terminated", "ep_T", "ep_shard", "ep_slot")
        labels = {k: file[k] for k in keys}
    states, actions = np.r_[0, np.cumsum(labels["ep_T"] + 1)], np.r_[0, np.cumsum(labels["ep_T"])]
    report = {"stock_corpus": corpus_audit(labels, states, actions)}
    print("corpus", json.dumps(report["stock_corpus"]), flush=True)
    sample = np.random.default_rng(SEED).choice(len(labels["ep_T"]), args.episodes, replace=False)
    rows = replay_sample(labels, states, actions, sample, args.steps)
    paired = {name: {kind: coverage([r[name][kind]["2"] for r in rows if r[name][kind]["2"]],
                                    [r[name][kind]["3"] for r in rows if r[name][kind]["3"]], len(rows))
                     for kind in ("no_do", "rule_specific")} for name in ("stock", "shorter")}
    paired["shorter_effective_period"] = ALT_PERIOD
    paired["fixed_trace_horizon_cap"] = args.steps
    paired["episodes_truncated_earlier_under_shorter"] = sum(r["shorter_frames"] < r["stock_frames"] for r in rows)
    paired["total_stock_frames"] = sum(r["stock_frames"] for r in rows)
    paired["total_shorter_frames"] = sum(r["shorter_frames"] for r in rows)
    affected = [r["first_non_drink_divergence"] for r in rows if r["first_non_drink_divergence"] is not None]
    paired["episodes_with_other_changes"] = len(affected)
    paired["median_step_to_other_changes"] = quantile_median(affected)
    paired["snapshot_probe"] = snapshot_probe(rows)
    for row in rows:
        del row["early_drink"]
    report.update(paired_replay=paired, episode_rows=rows)
    print("paired", json.dumps(paired), flush=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
