"""Check sustained-release frequencies on the actual v2 and v3 action tapes."""
from collections import Counter
import importlib
from itertools import groupby
import json

import torch

from saccade import data
from .common import BASELINE, RUN, records


def release_lengths(actions):
    return Counter(sum(1 for _ in events) for key,events in groupby(actions) if key==0)


def main():
    ref=importlib.import_module("artifacts.experiments.20261206_pacman_redesign.stream_exposure")
    prior=json.loads(BASELINE.read_text())["history"]
    result={}
    for name,root in ref.BASE.items():
        checkpoint=torch.load(root/"ckpt_10.pt",map_location="cpu",mmap=True,weights_only=False)
        loader=data.load_split if name=="v2" else ref.NR.load_split
        episodes=loader(checkpoint["cfg"])["train"]
        completed,partial=ref.stream(checkpoint,episodes)
        counts=Counter()
        for index,visits in completed.items():
            actions=data.episode_fields(episodes[index])["actions_taken"].numpy()
            counts.update({length:n*visits for length,n in release_lengths(actions).items()})
        for index,observations in partial:
            actions=data.episode_fields(episodes[index])["actions_taken"][:observations-1].numpy()
            counts.update(release_lengths(actions))
        assert sum(length*n for length,n in counts.items())==prior[name]["events"]["command_all_0"]
        result[name]=dict(sorted(counts.items()))
    counts=Counter()
    for row in records(RUN/"train_episodes.jsonl"):counts.update(release_lengths(row["actions"]))
    result["new_physical"]=dict(sorted(counts.items()))
    (RUN/"release_durations.json").write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":main()
