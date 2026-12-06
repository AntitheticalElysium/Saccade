"""Verify the published shards and exercise a mixed native and branch batch."""

from collections import defaultdict
import json

import numpy as np
import torch

from saccade import data as D

from .jobs import CFG, RUN, dump
from .pack import PREFIX, SUFFIX, file_hash
from .score import measure, starts_and_targets


def main():
    torch.set_num_threads(2)
    base = D.load_split(CFG)
    path = RUN / "train_store"
    manifest = json.loads((path / "manifest.json").read_text())
    train_keys = {ep.key for ep in base["train"]}
    held_keys = {ep.key for split in ("monitor", "dev", "final") for ep in base[split]}
    expected_branches = {"turn", "straight", "release", "early", "late"}
    count = 0
    for shard in manifest["shards"]:
        file = path / shard["file"]
        assert file_hash(file) == shard["sha256"]
        episodes = torch.load(file, map_location="cpu", mmap=True, weights_only=False)["episodes"]
        groups = defaultdict(list)
        assert len(episodes) == shard["episodes"]
        assert sum(len(row["actions_taken"]) for row in episodes) == shard["transitions"]
        for row in episodes:
            src = row["source_episode"]
            assert src in train_keys and src not in held_keys
            assert row["split"] == "train" and row["prefix_observations"] == PREFIX
            assert row["decision_observation"] == PREFIX + 1
            assert len(row["actions_taken"]) == PREFIX + SUFFIX - 1
            assert len(row["frame_offsets"]) == PREFIX + SUFFIX + 1
            assert int(row["frame_offsets"][-1]) == len(row["observations"])
            groups[(src, row["source_first_fork_frame"])].append(row)
        for group in groups.values():
            assert len(group) == 5 and {r["branch"] for r in group} == expected_branches
            prefix = group[0]["observations"][:int(group[0]["frame_offsets"][PREFIX])]
            assert all(torch.equal(prefix, row["observations"][:int(row["frame_offsets"][PREFIX])]) for row in group[1:])
        count += len(episodes)
    assert count == manifest["episodes"] == 5000
    panel_path = RUN / "sealed_dev_panel.json"
    panel = json.loads(panel_path.read_text())
    cases = {row["key"] for row in panel["trials"]}
    assert len(cases) == len(panel["trials"]) == 96 and cases.isdisjoint(train_keys)
    assert cases <= {row.key for row in base["dev"]}
    anchor, truth = starts_and_targets(panel, ("turn", "straight"))
    result = measure(panel, {a: r[:, :, :2] for a, r in truth.items()})
    copied = measure(panel, {a: np.repeat(anchor[:, None], SUFFIX, axis=1) for a in truth})
    assert result["both_first_directions_correct"] == 96 and copied["both_first_directions_correct"] == 0
    branches = D.load_split({"data": {"corpus": str(path.relative_to(D.ROOT)), "monitor_fraction": 0}})["train"]
    stream = D.Streams([base["train"][0], base["train"][-1], branches[0], branches[-1]], 4, 8, seed=1206)
    batch = stream.next(64)
    assert batch["frames"].shape == (4, 72, 288, 288, 3)
    assert batch["valid"][:, 8:].all()
    out = dict(shards=len(manifest["shards"]), train_episodes=count, all_prefixes_identical_by_root=True,
               dev_panel_sha256=file_hash(panel_path), same_start_engine_direction_pairs=96,
               same_start_copy_direction_pairs=0, stream_batch_shape=batch["frames"].shape)
    dump(RUN / "integrity.json", out)
    print(json.dumps(out, indent=2), flush=True)


if __name__ == "__main__":
    main()
