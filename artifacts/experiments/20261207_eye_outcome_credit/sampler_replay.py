"""Reconstruct exact labelled site selection through update 3,500, without rendering."""
from collections import Counter
import importlib
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from saccade import data as D, model as M, predictive_eye as PE
from .teacher import sites as joint_sites

HERE = Path(__file__).resolve().parent
FT = importlib.import_module("artifacts.experiments.20261207_ap1p4_finetune.train")
META = importlib.import_module("artifacts.experiments.20261207_ap1p4_review.contracts")


def main():
    torch.set_num_threads(1)
    ck = torch.load(FT.SOURCE, map_location="cpu", weights_only=False, mmap=True)
    cfg = FT.recipe()
    settings = cfg["fixation"]["predictive_eye"]
    episodes = D.load_split(cfg)["train"]
    streams = D.Streams(episodes, 16, cfg["data"]["context_prefix"], FT.WORLD_SEED, D.frame_offsets(episodes))
    streams.load_state(ck["streams"])
    edges = ck["model"]["outcome.edges"]
    n_bins = len(ck["model"]["outcome.bin_value"])
    def bins(r):
        return ((M.SYMLOG(r) - edges[0]) / (edges[-1] - edges[0]) * n_bins).floor().long().clamp(0, n_bins - 1)
    model = SimpleNamespace(outcome=SimpleNamespace(bin_value=torch.zeros(1), bin_of=bins))

    fields = {}
    def metadata(_eps, records, offsets, sensor):
        for lane in records:
            for item in lane:
                if item is None or item[0] in fields:
                    continue
                ep = episodes[item[0]]
                f = D.episode_fields(ep)
                fields[item[0]] = dict(T=ep.T, reward=np.r_[0, f["rewards"].numpy()],
                                       terminal=np.flatnonzero(f["terminated"].numpy()) + 1,
                                       phase=f["game_state"].numpy())
        chunk = META.gather_metadata(fields, records, offsets, sensor)
        ended = np.zeros_like(chunk["valid"], dtype=bool)
        indices = chunk["episode_index"]
        for i in np.unique(indices[chunk["valid"]]):
            same = chunk["valid"] & (indices == i)
            ended[same] = np.isin(chunk["ts"][same], fields[i]["terminal"])
        chunk["terminated"] = ended
        return chunk

    counts = []
    examples = []
    with patch.object(D, "gather", metadata):
        seen = Counter()
        paired = Counter()
        for update in range(3500):
            frames = FT.SOURCE_FRAMES + update * FT.FRAMES_PER_UPDATE
            after = frames + FT.FRAMES_PER_UPDATE
            start = settings["label_after_frames"]
            interval = settings["label_interval"]
            chunk = streams.next(64)
            if (after - start) // interval > (frames - start) // interval:
                seed = FT.WORLD_SEED * 1_000_003 + 17 * (FT.SOURCE_UPDATE + update)
                picks = PE.select_sites(chunk, model, streams.prefix, settings["sites"], np.random.default_rng(seed + 1))
                for lane, t in joint_sites(chunk, model, streams.prefix, settings["sites"], np.random.default_rng(seed + 1)):
                    i, tick = int(chunk["episode_index"][lane, t]), int(chunk["ts"][lane, t]) + 1
                    distances = fields[i]["terminal"] - tick
                    paired["sites"] += 1
                    paired["terminal_targets"] += int((distances == 0).any())
                    paired["terminal_window_24"] += int(((distances >= 0) & (distances < 24)).any())
                for lane, t in picks:
                    i, tick = int(chunk["episode_index"][lane, t]), int(chunk["ts"][lane, t]) + 1
                    row = fields[i]
                    distances = row["terminal"] - tick
                    seen["sites"] += 1
                    seen["nonzero_rewards"] += int(row["reward"][tick] != 0)
                    seen["terminal_targets"] += int((distances == 0).any())
                    seen["terminal_window_24"] += int(((distances >= 0) & (distances < 24)).any())
                    if (distances == 0).any():
                        examples.append(dict(update=update+1, game=episodes[i].key,
                                             frame=tick, reward=float(row["reward"][tick]), phase=int(row["phase"][tick])))
            if update + 1 in (500, 1000, 1500, 2000, 2500, 3000, 3500):
                counts.append(dict(updates=update+1, original=dict(seen), joint_sampler=dict(paired)))
    report = dict(counts=counts, terminal_targets=examples)
    print(json.dumps(report),flush=True)
    (HERE / "run/sampler_replay.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
