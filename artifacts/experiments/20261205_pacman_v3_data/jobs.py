"""Prepare bounded jobs for exact source telemetry and v3 branch capture."""

import argparse
import hashlib
import importlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from saccade import data as D


ROOT = Path(__file__).resolve().parent
RUN = ROOT / "run"
CFG = {"data": {"corpus": "artifacts/pacman_v2", "monitor_fraction": .05}}
PLAY = ROOT.parent / "20261204_pacman_corpus_v2" / "run" / "positions_v2.npz"
J = importlib.import_module("artifacts.experiments.20261205_steering_data.census")
PRIOR_DEV = Path("/tmp/claude-1000/s/311812486044/scratchpad/key_vs_history.json")


def dump(path, value):
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_text(json.dumps(value) + "\n")
    tmp.replace(path)


def split_jobs(name, jobs, lanes):
    target = RUN / name
    target.mkdir(parents=True, exist_ok=True)
    order = sorted(jobs, key=lambda row: -row["length"]) if name == "telemetry" else jobs
    if name == "dev_reserve":
        groups = defaultdict(list)
        for row in order:
            groups[row["key"]].append(row)
        blocks = sorted(groups.values(), key=lambda seq: -sum(q["frame"] for q in seq))
        for w in range(lanes):
            dump(target / f"jobs_{w}.json", [row for block in blocks[w::lanes] for row in block])
    else:
        for w in range(lanes):
            dump(target / f"jobs_{w}.json", order[w::lanes])
    dump(target / "jobs.json", jobs)


def census(lanes):
    jobs = []
    splits = D.load_split(CFG)
    for split in ("train", "dev"):
        for i, ep in enumerate(splits[split]):
            job = D.episode_fields(ep)["job"]
            jobs.append(dict(key=ep.key, split=split, index=i, job=job, length=ep.T + 1,
                             witness=[ep.T // 3, 2 * ep.T // 3]))
    split_jobs("telemetry", jobs, lanes)
    print("Telemetry jobs", dict(Counter(x["split"] for x in jobs)), flush=True)


def play_hash(frame):
    value = 2166136261
    for b in frame[24:272, 32:256].tobytes():
        value = ((value ^ b) * 16777619) & 0xffffffff
    return value


def target_clock(obs):
    keys = obs["actions_taken"].numpy()
    return np.column_stack((np.r_[0, keys], np.r_[0, np.cumsum(obs["rewards"].numpy())],
                            obs["lives"].numpy(), obs["level"].numpy(), obs["game_state"].numpy())).astype(int)


def proposals(ep, clock, telemetry, pos, split):
    heading = telemetry[:, 5]
    phase = clock[:, 4]
    action = clock[:, 0]
    healthy = (phase[1:] == 0) & (phase[:-1] == 0)
    roots = np.flatnonzero(healthy & ((heading[1:] - heading[:-1]) % 2 == 1) & (action[1:] == heading[1:])) + 1
    for t in roots:
        if not 64 <= t <= ep.T - 18:
            continue
        old, new = int(heading[t - 1]), int(heading[t])
        prefix = 1 if split == "train" else 0
        if not (old and new and (heading[t - 3:t] == old).all() and (phase[t - 4:t + 1] == 0).all()):
            continue
        previous, forward = J.displacement(pos[t - 1], pos[t - 2]), J.displacement(pos[t], pos[t - 1])
        if not (2 < J.speed(previous) < 9 and 2 < J.speed(forward) < 9):
            continue
        if not J.open_ahead(pos[t - 1], previous, forward):
            continue
        # Favor clean geometric turns first. The branch worker verifies the actual intervention independently.
        quality = 0 if abs(J.cos(previous, forward)) < .3 else 1
        coord = tuple(np.nan_to_num(pos[t - 1]).astype(int) // 24)
        yield (quality, int(t), old, new, tuple(map(int, coord)), prefix)


def make_job(split, episode, obs, clock, pos, cand):
    quality, t, old, new, coord, pivot = cand
    begin = t - pivot
    horizon = 16
    actions = clock[1:, 0]
    before = begin - 1
    actual = actions[before: before + horizon].tolist()
    move = {"recorded": actual, "turn": [old] * pivot + [new] * (horizon - pivot),
            "straight": [old] * horizon, "release": [old] * pivot + [0] * (horizon - pivot),
            "late": [old] * (pivot + 1) + [new] * (horizon - pivot - 1)}
    if pivot:
        move["early"] = [new] * horizon
    prefix_image = D.frames_of(episode, before, before)[0]
    return dict(key=episode.key, split=split, frame=begin, intended_frame=t, job=obs["job"], prefix=actions[:before].tolist(),
                actions=move, pivot=pivot, heading=[old, new], geography=coord, priority=quality,
                observed=clock[before:before + horizon + 1, 1:].tolist(),
                positions=np.where(np.isfinite(pos[before:before + horizon + 1]), pos[before:before + horizon + 1], -1).tolist(),
                anchor_hash=play_hash(prefix_image))


def capture(lanes, n_train, n_dev, reserve=False):
    splits = D.load_split(CFG)
    with np.load(PLAY, allow_pickle=False) as p:
        xy = p["pos"]
        offsets = dict(zip(p["keys"], np.r_[0, np.cumsum(p["lengths"])]))
    matches = {}
    for f in sorted((RUN / "telemetry").glob("tape_*.jsonl")):
        matches.update({r["key"]: r for r in map(json.loads, f.read_text().splitlines())})
    if PRIOR_DEV.is_file():
        excluded = {splits["dev"][r["e"]].key for r in json.loads(PRIOR_DEV.read_text())}
    else:
        excluded = set()
    rng = np.random.default_rng(120625)
    report = {"telemetry_rows": len(matches), "junction_dev_exclusions": sorted(excluded), "selection": {}}
    for split in ("train", "dev"):
        stats = Counter()
        bins = defaultdict(list)
        obs = {}
        prior = defaultdict(list)
        skip_games = set()
        if reserve:
            for row in json.loads((RUN / split / "jobs.json").read_text()):
                prior[row["key"]].append(row["intended_frame"])
            if split == "dev":
                for f in (RUN / split).glob("lane_*/index.jsonl"):
                    skip_games.update(r["key"] for r in map(json.loads, f.read_text().splitlines()) if r["ok"])
        for episode in splits[split]:
            if episode.key not in matches or episode.key in excluded or episode.key in skip_games:
                continue
            data = D.episode_fields(episode)
            time = matches.pop(episode.key)
            clock = target_clock(data)
            reported = np.asarray(time["values"])
            stats["episodes_checked"] += 1
            if not np.array_equal(clock, reported[:, :5]):
                stats["telemetry_mismatch"] += 1
                continue
            if not time["hashes"] or any(play_hash(D.frames_of(episode, int(t), int(t))[0]) != val
                                         for t, val in time["hashes"].items()):
                stats["witness_mismatch"] += 1
                continue
            stats["episodes_verified"] += 1
            p = xy[offsets[episode.key]:offsets[episode.key] + episode.T + 1]
            for event in proposals(episode, clock, reported, p, split):
                quality, t, old, new, coord, _ = event
                if reserve and (quality != 0 or any(abs(t - before) < (48 if split == "train" else 2)
                                                      for before in prior[episode.key])):
                    continue
                bins[(old, new, coord, data["job"]["player"])].append((episode.key, event))
                stats["candidate_roots"] += 1
                obs[episode.key] = (episode, data, clock, p)
        stats["candidate_games"] = len(obs)
        for rows in bins.values():
            rng.shuffle(rows)
            rows.sort(key=lambda row: row[1][0], reverse=True)
        chosen, seen = [], defaultdict(list)
        size = n_train if split == "train" else n_dev
        cap = ((2 if split == "train" else 4) if reserve else (3 if split == "train" else 1))
        while bins and len(chosen) < size:
            ks = list(bins)
            rng.shuffle(ks)
            for key in ks:
                vals = bins[key]
                while vals:
                    e, row = vals.pop()
                    t = row[1]
                    if len(seen[e]) < cap and all(abs(t - v) >= 48 for v in seen[e]):
                        chosen.append(make_job(split, *obs[e], row))
                        seen[e].append(t)
                        break
                if not vals:
                    del bins[key]
                if len(chosen) >= size:
                    break
        stats["dispatched_roots"] = len(chosen)
        stats["dispatched_games"] = len(seen)
        report["selection"][split] = dict(stats)
        split_jobs(split + ("_reserve" if reserve else ""), chosen, lanes)
    report["collector_sha256"] = hashlib.sha256((ROOT.parent / "20261203_pacman_world/generator/worker.js").read_bytes()).hexdigest()
    dump(RUN / ("reserve_selection.json" if reserve else "selection.json"), report)
    print(json.dumps(report["selection"], indent=2), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=("telemetry", "capture"))
    ap.add_argument("--lanes", type=int, default=4)
    ap.add_argument("--train", type=int, default=1450)
    ap.add_argument("--dev", type=int, default=130)
    ap.add_argument("--reserve", action="store_true")
    args = ap.parse_args()
    if args.mode == "telemetry":
        census(args.lanes)
    else:
        capture(args.lanes, args.train, args.dev, args.reserve)
