"""Validate turn-focused collection yield with the existing exact replay worker."""

import argparse
from collections import Counter
import json

import numpy as np

from .census import CFG, D, HERE, POS, TAPE, cos, displacement, speed


def jobs():
    train = {ep.key: ep for ep in D.load_split(CFG)["train"]}
    candidates = json.loads((HERE / "candidate_roots.json").read_text())
    chosen, used = [], set()
    for i in np.random.default_rng(18846).permutation(len(candidates)):
        key, t, old, new, player = candidates[i]
        if key in used:
            continue
        used.add(key)
        obs = D.episode_fields(train[key])
        a = obs["actions_taken"]
        h = 6
        controls = {"recorded": a[t - 1:t - 1 + h].tolist(), "turn": [new] * h, "straight": [old] * h,
                    "release": [0] * h, "delay": [old] + [new] * (h - 1)}
        chosen.append(dict(key=key, frame=t, job=obs["job"], prefix=a[:t - 1].tolist(), actions=controls,
                           old=old, new=new, player=player))
    (HERE / "turn_tape_input.json").write_text(json.dumps(chosen) + "\n")
    print(len(chosen), "independent train roots", dict(Counter(row["player"] for row in chosen)))


def score():
    groups = json.loads((HERE / "turn_tape_input.json").read_text())
    outcomes = [json.loads(q) for q in (HERE / "turn_tape_results.jsonl").read_text().splitlines()]
    assert len(groups) == len(outcomes)
    train = {ep.key: ep for ep in D.load_split(CFG)["train"]}
    validity = Counter()
    modes = {k: Counter() for k in ("natural", "early_or_held", "pressed_this_frame")}
    with np.load(POS, allow_pickle=False) as pos:
        offsets = dict(zip(pos["keys"], np.r_[0, np.cumsum(pos["lengths"])]))
        xy = pos["pos"]
    for group, outcome in zip(groups, outcomes):
        t = group["frame"]
        key = group["key"]
        assert (key, t) == (outcome["key"], outcome["frame"])
        q = outcome["values"]
        measured = np.asarray(q["recorded"]["states"])
        anchor = q["recorded"]["anchor"]
        states = D.episode_fields(train[key])
        scores = np.r_[0, states["rewards"].numpy().cumsum()]
        h = len(measured)
        expected = np.column_stack((scores[t:t + h], states["lives"][t:t + h], states["level"][t:t + h], states["game_state"][t:t + h]))
        valid = np.array_equal(measured[:, 2:], expected) and (speed(displacement(measured[:, :2], xy[offsets[key] + t:offsets[key] + t + h])) <= 3).all()
        validity["all"] += 1
        if not valid:
            validity["mismatching_facts"] += 1
            continue
        assert all(outcome["anchor"] == anchor for outcome in q.values())
        validity["verified"] += 1
        # Judge headings against the commanded axes and actual engine positions.
        directions = {1: np.array([0, -1]), 2: np.array([-1, 0]), 3: np.array([0, 1]), 4: np.array([1, 0])}
        prior, goal = directions[group["old"]], directions[group["new"]]
        v = {a: displacement(np.asarray(outcome["states"][0][:2]), np.asarray(anchor[:2])) for a, outcome in q.items()}
        m = {a: q[a]["states"][0][5] == 0 and speed(d) > 2 for a, d in v.items()}
        turn = lambda a: m[a] and cos(v[a], goal) > .85
        straight = lambda a: m[a] and cos(v[a], prior) > .85
        previous_motion = displacement(np.asarray(anchor[:2]), xy[offsets[key] + t - 2])
        strict = (speed(previous_motion) > 2 and m["recorded"] and m["straight"]
                  and abs(cos(v["recorded"], previous_motion)) < .3 and cos(v["straight"], previous_motion) > .85)
        flags = Counter(verified=1, turn_with_own_key=int(turn("recorded")), turn_with_hold=int(turn("turn")),
                        straight_with_held_prior=int(straight("straight")), straight_with_release=int(straight("release")),
                        turn_with_release=int(turn("release")),
                        turn_and_continue_pair=int(turn("recorded") and straight("straight") and speed(v["recorded"] - v["straight"]) >= 4),
                        strict_right_angle_and_straight_pair=int(strict),
                        turn_and_release_pair=int(turn("recorded") and straight("release") and speed(v["recorded"] - v["release"]) >= 4),
                        timing_changes_first_step=int(speed(v["turn"] - v["delay"]) >= 4))
        modes["natural"].update(flags)
        age = ("early_or_held" if states["actions_taken"][t - 2] == group["new"] else "pressed_this_frame")
        modes[age].update(flags)
    data = dict(engine_parity=validity, results=modes)
    text = json.dumps(data, indent=2) + "\n"
    (HERE / "turn_tape_summary.json").write_text(text)
    print(text, end="", flush=True)


def timing_jobs():
    train = {ep.key: ep for ep in D.load_split(CFG)["train"]}
    valid = {r["key"]: np.asarray(r["values"]) for r in map(json.loads, TAPE.read_text().splitlines())}
    jobs = json.loads((HERE / "turn_tape_input.json").read_text())
    result = []
    for row in jobs:
        t, key = row["frame"], row["key"]
        old, new = row["old"], row["new"]
        if not (valid[key][t - 3:t, 5] == old).all():
            continue
        a = D.episode_fields(train[key])["actions_taken"]
        anchor = t - 3
        h = 8
        result.append(dict(key=key, frame=anchor + 1, job=row["job"], prefix=a[:anchor].tolist(), pivot=2,
                           actions={"recorded": a[anchor:anchor + h].tolist(), "early": [new] * h,
                                    "straight": [old] * h, "on_time": [old, old] + [new] * (h - 2),
                                    "late": [old] * 3 + [new] * (h - 3)}))
        if len(result) == 32:
            break
    (HERE / "timing_tape_input.json").write_text(json.dumps(result) + "\n")
    print(len(result), "timing roots", flush=True)


def timing_score():
    jobs = json.loads((HERE / "timing_tape_input.json").read_text())
    tape = [json.loads(q) for q in (HERE / "timing_tape_results.jsonl").read_text().splitlines()]
    train = {ep.key: ep for ep in D.load_split(CFG)["train"]}
    assert len(tape) == len(jobs)
    out = Counter(seen=len(tape))
    hits = Counter()
    with np.load(POS, allow_pickle=False) as pos:
        offsets = dict(zip(pos["keys"], np.r_[0, np.cumsum(pos["lengths"])]))
        xy = pos["pos"]
    for a, b in zip(jobs, tape):
        key, t, p = a["key"], a["frame"], a["pivot"]
        assert (key, t) == (b["key"], b["frame"])
        values = {k: np.asarray(v["states"]) for k, v in b["values"].items()}
        obs = D.episode_fields(train[key])
        h = len(values["recorded"])
        actual = np.column_stack((np.r_[0, obs["rewards"].numpy().cumsum()][t:t + h], obs["lives"][t:t + h],
                                  obs["level"][t:t + h], obs["game_state"][t:t + h]))
        recorded = values["recorded"]
        positions_match = (speed(displacement(recorded[:, :2], xy[offsets[key] + t:offsets[key] + t + h])) <= 3).all()
        if not np.array_equal(recorded[:, 2:], actual) or not positions_match:
            continue
        out["verified"] += 1
        evidence = speed(displacement(values["early"][:, :2], values["straight"][:, :2]))
        if (evidence[:p] < 4).all() and evidence[p] >= 4:
            out["early_effect_waits_until_factual_turn"] += 1
        out["early_changes_trajectory_before_factual_turn"] += int((evidence[:p] >= 4).any())
        separated = np.flatnonzero(evidence >= 4)
        hits[str(int(separated[0]) + 1) if len(separated) else "no_4px_separation"] += 1
        delayed = speed(displacement(values["on_time"][:, :2], values["late"][:, :2]))
        out["one_late_frame_changes_the_pivot_step"] += int(delayed[p] >= 4)
    txt = json.dumps({"counts": out, "first_early_vs_continue_4px_at_step": hits}, indent=2) + "\n"
    (HERE / "timing_tape_summary.json").write_text(txt)
    print(txt, end="", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    commands = {"jobs": jobs, "score": score, "timing_jobs": timing_jobs, "timing_score": timing_score}
    ap.add_argument("mode", choices=commands)
    args = ap.parse_args()
    commands[args.mode]()
