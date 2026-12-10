"""Reconstruct the actual eye teacher sites without reading image data."""
from collections import Counter
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from saccade import data as D, predictive_eye as PE
from . import train as E


def gather_metadata(targets, records):
    n, length = len(records), len(records[0])
    columns = dict(episode=np.zeros((n, length), np.int64), ts=np.zeros((n, length), np.int64),
                   valid=np.zeros((n, length), bool), reward=np.zeros((n, length), np.float32),
                   terminated=np.zeros((n, length), bool))
    for i, lane in enumerate(records):
        start = 0
        while start < length:
            if lane[start] is None:
                start += 1
                continue
            ep, uid, first = lane[start][:3]
            end = start + 1
            while end < length and lane[end][1] == uid:
                end += 1
            section = slice(start, end)
            ticks = slice(first, first+end-start)
            reward, terminated = targets[ep]
            columns["episode"][i, section] = uid
            columns["ts"][i, section] = np.arange(ticks.start, ticks.stop)
            columns["valid"][i, section] = True
            columns["reward"][i, section] = reward[ticks]
            columns["terminated"][i, section] = terminated[ticks]
            start = end
    return columns


def audit(out, checkpoint):
    ck = E.load(checkpoint)
    cfg, model = E.load_world(torch.device("cpu"))
    assert ck["cfg"] == cfg and ck["fingerprint"] == E.fingerprint(model)
    assert ck["update"] == E.UPDATES
    train = D.load_split(cfg)["train"]
    targets = []
    for e in train:
        data = D.episode_fields(e)
        targets.append((np.r_[np.float32(0), data["rewards"].numpy()],
                        np.r_[False, data["terminated"].numpy()]))
    settings = cfg["fixation"]["predictive_eye"]
    prefix = cfg["data"]["context_prefix"]
    lanes = cfg["data"]["streams"]
    streams = D.Streams(train, lanes, prefix, seed=E.SEED)
    tape = np.memmap(checkpoint.parent / "predictive_gaze.bin", mode="r", dtype=PE.TRACE)
    tape = tape.reshape(ck["update"], lanes, E.STEPS)
    counts = {"bootstrap": Counter(), "online": Counter()}
    num_pairs = Counter()
    every = settings["label_interval"]
    start = settings["label_after_frames"]
    with patch.object(D, "gather", lambda eps, recs, off, sensor: gather_metadata(targets, recs)):
        for j, acquired in enumerate(tape):
            chunk = streams.next(E.STEPS)
            assert np.array_equal(chunk["episode"][:, prefix:], acquired["episode"])
            assert np.array_equal(chunk["ts"][:, prefix:], acquired["time"])
            before = E.ARM.START_FRAMES + j * E.FRAMES
            if (before - start) // every == (before + E.FRAMES - start) // every:
                continue
            seed = E.SEED*1_000_003 + 17*(E.ARM.START + j)
            lane, step = E.ARM.JOINT.sites(chunk, model, prefix, settings["sites"],
                                            np.random.default_rng(seed+1)).T
            r, end = (chunk[key][lane, step+1] for key in ("reward", "terminated"))
            mode = "bootstrap" if num_pairs["bootstrap"] < settings["bootstrap_sites"] else "online"
            num_pairs[mode] += len(r)
            for reward, terminal in zip(r, end):
                sign = "negative" if reward < 0 else "positive" if reward > 0 else "zero"
                counts[mode][sign + ("_terminal" if terminal else "_alive")] += 1
    assert sum(num_pairs.values()) == ck["eye"]["labelled"]
    assert num_pairs["bootstrap"] == len(ck["eye"]["anchor"][0])
    result = dict(counts=counts, sites=num_pairs, verified_training_rows=tape.size, exposure=ck["exposure"])
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    audit(args.output, args.checkpoint)
