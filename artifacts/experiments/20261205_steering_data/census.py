"""Census exact and image-derived steering events on the existing v2 corpus."""

from collections import Counter, defaultdict
import importlib
import json
from pathlib import Path

import numpy as np

from saccade import data as D


HERE = Path(__file__).resolve().parent
RUN = HERE.parent / "20261205_pacman_canonical" / "run"
TAPE = HERE.parent / "20261205_state_display" / "run" / "detail.jsonl"
POS = HERE.parent / "20261204_pacman_corpus_v2" / "run" / "positions_v2.npz"
CFG = {"data": {"corpus": "artifacts/pacman_v2", "monitor_fraction": .05}}
J = importlib.import_module("artifacts.experiments.20261204_ap1p_world_test.judge")


def displacement(x, y):
    out = np.asarray(x - y, dtype=np.float64)
    out[..., 0] = (out[..., 0] + 112) % 224 - 112
    return out


def speed(x):
    return np.linalg.norm(x, axis=-1)


def cos(x, y):
    return (x * y).sum(-1) / np.maximum(speed(x) * speed(y), 1e-9)


def visual_turns(p):
    v = displacement(p[1:], p[:-1])
    before, after = v[:-1], v[1:]
    usable = (speed(before) > 2) & (speed(after) > 2) & (speed(before) <= 9) & (speed(after) <= 9)
    a = cos(before, after)
    return usable, usable & (np.abs(a) < .3), usable & (a < -.7)


def open_ahead(start, before, after):
    """Geometric filter only. Exact released-input behavior must come from replay."""
    x = np.abs(before[0]) >= np.abs(before[1])
    pivot = start + (np.array([after[0], 0]) if x else np.array([0, after[1]]))
    col, row = J.tile_of(float(pivot[0]), float(pivot[1]))
    dx, dy = (int(np.sign(before[0])), 0) if x else (0, int(np.sign(before[1])))
    return J.floor(col + dx, row + dy)


def corpus(splits, positions, offsets):
    stats, truth_stats, accuracy, candidates = defaultdict(Counter), defaultdict(Counter), Counter(), []
    tape = {row["key"]: np.asarray(row["values"]) for row in map(json.loads, TAPE.read_text().splitlines())}
    for split, episodes in splits.items():
        for ep in episodes:
            obs = D.episode_fields(ep)
            job = obs["job"]
            ids = offsets[ep.key]
            p = positions[ids:ids + ep.T + 1]
            action = np.r_[0, obs["actions_taken"].numpy()]
            phase = obs["game_state"].numpy()
            active = (phase[2:] == 0) & (phase[1:-1] == 0) & (phase[:-2] == 0)
            usable, turn, reverse = visual_turns(p)
            u = usable & active
            row = Counter(frames=ep.T, active=int(active.sum()), trackable=int(u.sum()),
                          key_changes=int((active & (action[2:] != action[1:-1])).sum()),
                          apparent_right_angles=int((turn & active).sum()), apparent_reversals=int((reverse & active).sum()))
            stats[split].update(row)
            if split == "train":
                stats[f"train/{job['player']}"].update(row)
            if ep.key not in tape:
                continue
            x = tape[ep.key]
            expected = np.column_stack((action, np.r_[0, obs["rewards"].numpy().cumsum()], obs["lives"], obs["level"], phase))
            if not np.array_equal(x[:, :5], expected) or ep.key == "pacman-10031":
                continue
            prev, curr = x[1:-1, 5], x[2:, 5]
            turn_true = np.abs(curr - prev) % 2 == 1
            reverse_true = np.abs(curr - prev) == 2
            before = active & (prev > 0) & (curr > 0)
            selected = before & turn_true
            _eligible = u & before
            accuracy.update(physical_right_angles=int((selected & _eligible).sum()), proxy_right_angles=int((turn & _eligible).sum()),
                            true_positive=int((turn & selected & _eligible).sum()), eligible=int(_eligible.sum()))
            in_direction = action[2:] == curr
            high = before & (action[2:] > 0)
            row = Counter(episodes=1, active_with_heading=int(before.sum()), right_angles=int(selected.sum()),
                          reversals=int((before & reverse_true).sum()),
                          turn_key_matches=int((selected & in_direction).sum()),
                          turn_key_already_held=int((selected & in_direction & (action[2:] == action[1:-1])).sum()),
                          turn_key_pressed_this_step=int((selected & in_direction & (action[2:] != action[1:-1])).sum()),
                          turn_without_current_key=int((selected & (action[2:] == 0)).sum()),
                          turn_with_other_key=int((selected & high & ~in_direction).sum()))
            truth_stats[split].update(row)
            if split == "train":
                truth_stats[f"train/{job['player']}"].update(row)
                candidate = np.flatnonzero(selected & in_direction & turn & usable) + 2
                for t in candidate:
                    if not 80 <= t < ep.T - 9 or not (phase[t - 4:t + 5] == 0).all():
                        continue
                    old, new = displacement(p[t - 1], p[t - 2]), displacement(p[t], p[t - 1])
                    if open_ahead(p[t - 1], old, new):
                        truth_stats[split]["open_candidates"] += 1
                        candidates.append((ep.key, int(t), int(x[t - 1, 5]), int(x[t, 5]), job['player']))
    return dict(visual=stats, exact=truth_stats, proxy=accuracy, open_train=dict(episodes=len({x[0] for x in candidates}),
                                                                               candidates=len(candidates), raw=candidates))


def branch_outcomes(positions, offsets):
    def rows(filename):
        return list(map(json.loads, (RUN / filename).read_text().splitlines()))

    def branches(item):
        begin = item["frame"] - 1
        last = positions[offsets[item["key"]] + begin - 1]
        values = item["values"]
        ref = np.array(next(iter(values.values()))["anchor"][:2])
        old = displacement(ref, last)
        move = {k: displacement(np.array(a["states"][0][:2]), ref) for k, a in values.items() if a["states"][0][5] == 0}
        turn = {k: abs(cos(old, v)) < .3 and speed(v) > 2 for k, v in move.items()}
        straight = {k: cos(old, v) > .85 and speed(v) > 2 for k, v in move.items()}
        if not np.isfinite(old).all() or speed(old) <= 2:
            return values, {}, {}
        return values, turn, straight

    def denom(items):
        total = Counter(roots=len(items))
        for item in items:
            values, turn, straight = branches(item)
            total["right_angle_at_first_frame"] += int(any(turn.values()))
            total["right_angle_and_straight_at_first_frame"] += int(any(turn.values()) and any(straight.values()))
            total["right_angle_vs_straight_pairs"] += int(sum(turn.values()) * sum(straight.values()))
            if "recorded" not in values:
                continue
            k = next(k for k in values if k != "recorded")
            left, right = (np.asarray(values[a]["states"]) for a in ("recorded", k))
            d = speed(displacement(left[:, :2], right[:, :2]))
            total["first_separation_at_least_4px"] += int(d[0] >= 4)
            total["separation_30_at_least_16px"] += int(d[4] >= 16)
            total["late_only_4px_then_16px"] += int(d[0] < 4 and d[4] >= 16)
        return total

    return {"train_five_commands": denom(rows("train_forks_engine.jsonl")),
            "train_captured_pairs": denom(rows("train_captured.jsonl"))}


def main():
    s = D.load_split(CFG)
    with np.load(POS, allow_pickle=False) as p:
        pos = p["pos"]
        offset = dict(zip(p["keys"], np.r_[0, np.cumsum(p["lengths"])]))
    report = corpus(s, pos, offset)
    report["branch_dose"] = branch_outcomes(pos, offset)
    (HERE / "candidate_roots.json").write_text(json.dumps(report["open_train"].pop("raw")) + "\n")
    text = json.dumps(report, indent=2) + "\n"
    (HERE / "census.json").write_text(text)
    print(text, end="", flush=True)


if __name__ == "__main__":
    main()
