"""Independently verify the packed pairs and split ancestry through Saccade's loader."""
import argparse
from collections import Counter, defaultdict
from hashlib import file_digest
import json
from pathlib import Path

import torch

from saccade import data


def verify(store):
    manifest=json.loads((store/"manifest.json").read_text())
    assert manifest["complete"] and manifest["training_coverage_passed"]
    cfg=json.loads((store/"loader_options.json").read_text())
    splits=data.load_split(cfg)
    held=defaultdict(set)
    pairs={}
    lengths={}
    verified=Counter()
    strict=Counter()
    for split,episodes in splits.items():
        lengths[split]=sum(ep.T+1 for ep in episodes)
        for ep in episodes:
            row=data.episode_fields(ep)
            held[split].add(row["parent_seed"])
            if root:=row.get("matched_decision"):
                target=root["target_frame"]
                actual=int(row["actions_taken"][target-1])
                arm=root["arm"]
                expected=root["geometry"][3 if arm=="turn" else 2]
                assert actual==expected,ep.key
                prefix_end=int(row["frame_offsets"][target])
                prefix=row["observations"][:prefix_end]
                key=root["key"]
                if (prior:=pairs.pop(key,None)) is None:
                    pairs[key]=(split,arm,prefix,target)
                else:
                    other_split,other_arm,other_prefix,other_target=prior
                    assert other_split==split and other_arm!=arm and other_target==target,key
                    assert torch.equal(prefix,other_prefix),key
                    verified[split]+=1
                    if root["strict"]:strict[split]+=1
    assert not pairs
    assert verified=={"train":12000,"dev":100,"final":120}
    assert len(set.union(*held.values()))==sum(map(len,held.values()))
    assert sum(lengths.values())==manifest["observations"]
    for shard in (manifest["shards"][0],manifest["shards"][-1]):
        with (store/shard["file"]).open("rb") as file:
            assert file_digest(file,"sha256").hexdigest()==shard["sha256"]
    return dict(packed_pairs_verified=dict(verified),strict_pairs=dict(strict),split_observations=lengths,
                parent_counts={name:len(seeds) for name,seeds in held.items()},manifest_edge_shards_verified=2)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("store",type=Path)
    args=ap.parse_args()
    result=verify(args.store)
    (args.store/"pair_integrity.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2),flush=True)
