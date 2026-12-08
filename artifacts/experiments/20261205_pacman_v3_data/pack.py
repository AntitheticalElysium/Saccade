"""Build the compact trainer store and disjoint exact-engine evaluation contract."""

import argparse
import hashlib
import json
import zlib
from collections import Counter
from itertools import batched
from pathlib import Path

import numpy as np
import torch

from saccade import data as D

from .jobs import CFG, ROOT, RUN, dump, play_hash


PREFIX = 48
SUFFIX = 16
SHAPE = (288, 224, 3)
BYTES = int(np.prod(SHAPE))


def known():
    jobs = []
    for split in ("train", "dev", "train_reserve", "dev_reserve"):
        source = RUN / split / "jobs.json"
        if source.is_file():
            jobs.extend(json.loads(source.read_text()))
    return {(r["split"], r["key"], r["frame"]): r for r in jobs}


def accepted(split):
    seen, rows, rejected = set(), [], Counter()
    indexes = sorted((RUN / split).glob("lane_*/index.jsonl")) + sorted((RUN / (split + "_reserve")).glob("lane_*/index.jsonl"))
    for index in indexes:
        for row in map(json.loads, index.read_text().splitlines()):
            key = row["key"], row["frame"]
            assert key not in seen and row["split"] == split
            seen.add(key)
            if row["ok"]:
                rows.append((index.parent, row))
            else:
                rejected[row["reason"]] += 1
    return rows, rejected


def unpack(path, sizes):
    data = path.read_bytes()
    assert len(sizes) == SUFFIX and sum(sizes) == len(data) and min(sizes) > 100
    t = 0
    frames = []
    for n in sizes:
        part = data[t:t + n]
        assert len(zlib.decompress(part)) == BYTES
        frames.append(part)
        t += n
    return frames


def build_root(ep, row, directory, expected):
    assert set(row["branches"]) == {"turn", "straight", "release", "early", "late"}
    obs = D.episode_fields(ep)
    last = row["frame"] - 1
    start = last - (PREFIX - 1)
    assert start >= 0 and last <= ep.T and len(row["recorded"]) == SUFFIX + 1
    wire, indices = obs["observations"].numpy(), obs["frame_offsets"].numpy()
    prefix = [wire[indices[t]:indices[t + 1]].tobytes() for t in range(start, last + 1)]
    assert len(prefix) == PREFIX
    prefix_end = np.frombuffer(zlib.decompress(prefix[-1]), np.uint8).reshape(SHAPE)
    assert play_hash(np.pad(prefix_end, ((0, 0), (32, 32), (0, 0)))) == expected["anchor_hash"]
    original = np.asarray(expected["observed"])
    factual = np.asarray(row["recorded"])
    assert np.array_equal(factual[:, 2:6], original)
    assert np.all(factual[:, 2] == np.r_[int(obs["rewards"][:last].sum()),
                                         int(obs["rewards"][:last].sum()) + np.cumsum(obs["rewards"][last:last + SUFFIX].numpy())])
    pivot = row["pivot"]
    assert row["branches"]["turn"]["states"][:pivot] == row["branches"]["straight"]["states"][:pivot]
    assert row["branches"]["turn"]["keys"][:pivot] == row["branches"]["straight"]["keys"][:pivot]
    for name, branch in row["branches"].items():
        assert branch["keys"] == expected["actions"][name]
        future = unpack(directory / branch["file"], branch["sizes"])
        states = np.asarray([row["recorded"][0], *branch["states"]], dtype=int)
        assert states.shape == (SUFFIX + 1, 7)
        terminated = torch.from_numpy(states[1:, 5] == 4)
        assert not terminated[:-1].any()
        truncated = torch.zeros(PREFIX - 1 + SUFFIX, dtype=torch.bool)
        truncated[-1] = not terminated[-1]
        packed = prefix + future
        entry = {
            "observations": torch.frombuffer(bytearray(b"".join(packed)), dtype=torch.uint8),
            "frame_offsets": torch.as_tensor(np.r_[0, np.cumsum([len(f) for f in packed])], dtype=torch.int64),
            "actions_taken": torch.cat((obs["actions_taken"][start:last], torch.as_tensor(branch["keys"], dtype=torch.int64))),
            "rewards": torch.cat((obs["rewards"][start:last], torch.from_numpy(np.diff(states[:, 2])).float())),
            "terminated": torch.cat((obs["terminated"][start:last], terminated)),
            "truncated": truncated,
            "lives": torch.cat((obs["lives"][start:last + 1], torch.from_numpy(states[1:, 3]))),
            "level": torch.cat((obs["level"][start:last + 1], torch.from_numpy(states[1:, 4]))),
            "game_state": torch.cat((obs["game_state"][start:last + 1], torch.from_numpy(states[1:, 5]))),
            "split": "train", "episode_id": f"v3-{ep.key}-{row['frame']}-{name}", "job": obs["job"],
            "source_episode": ep.key, "source_first_fork_frame": row["frame"], "branch": name,
            "prefix_observations": PREFIX, "decision_observation": PREFIX + row["pivot"],
        }
        assert len(entry["actions_taken"]) + 1 == len(packed) == PREFIX + SUFFIX
        assert entry["actions_taken"][PREFIX - 1:].tolist() == branch["keys"]
        yield entry


def atomic_torch(value, path):
    temp = path.with_suffix(path.suffix + ".part")
    torch.save(value, temp)
    temp.replace(path)


def file_hash(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def train_store(base, jobs, rows, limit):
    s = {ep.key: ep for ep in base["train"]}
    held = {ep.key for label in ("dev", "monitor", "final") for ep in base[label]}
    assert not held.intersection(s)
    store = RUN / "train_store"
    store.mkdir(exist_ok=True)
    assert not (store / "manifest.json").is_file(), "A published store already exists"
    storepath = str(store.relative_to(D.ROOT))
    shuffled = np.random.default_rng(120626).permutation(len(rows))
    kept, per_source = [], Counter()
    for i in shuffled:
        directory, row = rows[i]
        if per_source[row["key"]] < 3:
            kept.append((directory, row))
            per_source[row["key"]] += 1
        if len(kept) == limit:
            break
    rows = kept
    assert len(rows) == limit, f"Requested {limit} TRAIN roots, only {len(rows)} available after the episode cap"
    shards, roots, branch_effect = [], [], Counter()
    policy, level = Counter(), Counter()
    for i, batch in enumerate(batched(rows, 32)):
        entries = []
        for directory, row in batch:
            key = row["key"]
            entries.extend(build_root(s[key], row, directory, jobs[("train", key, row["frame"])]))
            roots.append({k:row[k] for k in ("key", "frame", "split", "pivot", "heading", "strict", "separation")})
            policy[jobs[("train", key, row["frame"])]["job"]["player"]] += 1
            level[str(row["recorded"][0][4])] += 1
            pivot = row["pivot"]
            states = {k: np.asarray(b["states"]) for k, b in row["branches"].items()}
            for label, a, b in (("early_vs_timed", "early", "turn"), ("late_vs_timed", "late", "turn"),
                                ("release_vs_continue", "release", "straight")):
                step = states[a][:, :2] - states[b][:, :2]
                step[:, 0] = (step[:, 0] + 112) % 224 - 112
                difference = np.linalg.norm(step, axis=1)
                branch_effect[label + "_4px_at_pivot"] += int(difference[pivot] >= 4)
                branch_effect[label + "_4px_in_suffix"] += int(difference.max() >= 4)
        name = f"shard-{i:06d}.pt"
        atomic_torch({"episodes": entries}, store / name)
        shards.append(dict(file=name, episodes=len(entries), transitions=sum(len(e["actions_taken"]) for e in entries),
                           sha256=file_hash(store / name)))
        if i % 5 == 0:
            print(f"TRAIN packed {len(roots)}/{len(rows)} roots", flush=True)
    episodes = sum(s["episodes"] for s in shards)
    transitions = sum(s["transitions"] for s in shards)
    assert episodes == len(rows) * 5 and transitions == episodes * (PREFIX + SUFFIX - 1)
    dump(store / "source_roots.json", roots)
    manifest = dict(format="d4mj_episode_store_v1", kind="pacman_v3_paired_train_only", complete=True,
                    frame=SHAPE, k_updates_per_frame=6, codec="zlib6_packed", shards=shards,
                    episodes=episodes, transitions=transitions, observations=transitions + episodes,
                    prefix_observations=PREFIX, suffix_observations=SUFFIX,
                    source_store="artifacts/pacman_v2", source_split="train",
                    source_manifest_sha256=file_hash(D.ROOT / "artifacts/pacman_v2/manifest.json"))
    dump(store / "manifest.json", manifest)
    opened = D.load_split({"data": {"corpus": storepath, "monitor_fraction": 0}})
    actual = opened["train"]
    assert all(not opened[s] for s in ("monitor", "dev", "final"))
    assert len(actual) == episodes and len({e.key for e in actual}) == episodes
    assert all(D.frames_of(ep, PREFIX - 1, PREFIX).shape == (2, 288, 288, 3) for ep in actual[::241])
    return {"path": storepath, "roots": len(rows), "source_episodes": len({r["key"] for r in roots}),
            "strict_first_pivot_roots": sum(r["strict"] for r in roots), "median_pivot_separation_px": float(np.median([r["separation"] for r in roots])),
            "branches": episodes, "observations": transitions + episodes, "suffix_observations": episodes * SUFFIX,
            "transition_rows": transitions, "branch_effect_roots": dict(branch_effect),
            "policies": dict(policy), "starting_levels": dict(level)}


def dev_panel(base, jobs, rows, limit):
    allowed = {ep.key: i for i, ep in enumerate(base["dev"])}
    training = {ep.key for ep in base["train"]}
    scouted, certified = set(), []
    for directory, row in rows:
        key = row["key"]
        assert key in allowed and key not in training and key not in scouted
        scouted.add(key)
        assert row["pivot"] == 0 and row["strict"] and row["separation"] >= 4
        q = jobs["dev", key, row["frame"]]
        assert np.array_equal(np.asarray(row["recorded"])[:, 2:6], np.asarray(q["observed"]))
        arms = {}
        for name, branch in row["branches"].items():
            filename = directory / branch["file"]
            unpack(filename, branch["sizes"])
            arms[name] = dict(states=branch["states"], keys=branch["keys"], sizes=branch["sizes"],
                              path=str(filename.relative_to(ROOT)))
        certified.append({"key":key, "frame":row["frame"], "source_index":allowed[key], "heading":row["heading"],
                          "geography":row["geography"], "anchor":row["recorded"][0], "recorded":row["recorded"][1:],
                          "separation":row["separation"], "branches":arms, "policy":q["job"]["player"]})
    np.random.default_rng(20261206).shuffle(certified)
    cases = certified[:limit]
    panel = RUN / "sealed_dev_panel.json"
    value = dict(format="v3_exact_open_turns_v1", split="dev", source="artifacts/pacman_v2",
                 fps=10, k_updates_per_frame=6, horizon=SUFFIX,
                 state_columns=["x", "y", "score", "lives", "level", "phase", "heading"],
                 meaning_of_frame="first generated observation. Warmup ends at frame - 1", trials=cases)
    if panel.is_file():
        assert json.loads(panel.read_text()) == value, "Published sealed DEV panel would change"
    else:
        dump(panel, value)
    return dict(path=str(panel.relative_to(D.ROOT)), roots=len(cases), all_candidates=len(certified),
                policies=dict(Counter(r["policy"] for r in cases)), sha256=hashlib.sha256(panel.read_bytes()).hexdigest(),
                median_first_separation_px=float(np.median([r["separation"] for r in cases])))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--roots", type=int, default=1000)
    ap.add_argument("--dev", type=int, default=96)
    ap.add_argument("--min-train", type=int, default=950)
    ap.add_argument("--min-dev", type=int, default=60)
    args = ap.parse_args()
    torch.set_num_threads(2)
    s = D.load_split(CFG)
    tasks = known()
    train, train_reject = accepted("train")
    dev, dev_reject = accepted("dev")
    if len(train) < args.min_train or len(dev) < args.min_dev:
        raise ValueError(f"Only {len(train)} TRAIN and {len(dev)} DEV accepted. Complete capture before publishing")
    t = train_store(s, tasks, train, args.roots)
    v = dev_panel(s, tasks, dev, args.dev)
    main_frames = sum(e.T + 1 for e in s["train"])
    branch = t["observations"]
    suffix_fraction = t["suffix_observations"] / branch
    native_multiplicity = 5
    branch_multiplicity = 3
    ratio_5_3 = branch_multiplicity * branch / (native_multiplicity * main_frames + branch_multiplicity * branch)
    mix = {"base_train_observations": main_frames, "uniform_branch_frame_share": branch / (main_frames + branch),
           "target_total_branch_share": .15, "target_nominal_suffix_share": .15 * suffix_fraction,
           "native_to_branch_repeat_5_3_branch_share": ratio_5_3,
           "native_to_branch_repeat_5_3_suffix_share": ratio_5_3 * suffix_fraction,
           "branch_share_for_15pct_suffix_burnin_masked": .15 / (.15 + .85 * suffix_fraction),
           "repeat_weight_relative_to_native_for_15pct_all_branch_observations": .15 * main_frames / (.85 * branch)}
    output = {"train": t, "dev": v, "train_rejections": train_reject, "dev_rejections": dev_reject, "mix": mix}
    dump(RUN / "verified.json", output)
    print(json.dumps(output, indent=2), flush=True)


if __name__ == "__main__":
    main()
