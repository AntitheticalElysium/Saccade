"""Reconstruct real training frame IDs and estimate coverage for fixed gaze policies."""
import json
from pathlib import Path

import numpy as np
import torch

from .audit import C, D, E, HUD_WINDOW, WIN

HERE = Path(__file__).resolve().parent
KINDS = ("zombies", "cows", "skeletons", "arrows")


def training_tape(labels, saved, episodes, epochs=3000, steps=64):
    """Same stream queue and RNG as training. Replace image I/O with frame IDs."""
    offsets = np.r_[0, np.cumsum(labels["ep_T"] + 1)]
    indices = {(s, k): i for i, (s, k) in enumerate(zip(labels["ep_shard"], labels["ep_slot"]))}
    lookup = np.array([indices[e.shard, e.slot] for e in episodes])
    np.testing.assert_array_equal(labels["ep_T"][lookup], [e.T for e in episodes])
    starts = offsets[lookup]
    cfg, seed = saved["cfg"], saved["world_seed"]
    prefix, streams = (cfg["data"][k] for k in ("context_prefix", "streams"))
    src = D.Streams(episodes, streams, prefix, seed)
    src.load_state(saved["streams"])

    def indices_only(episodes, recs, offsets):
        return np.array([[starts[e] + t for e, _, t, *_ in lane[prefix:]] for lane in recs], np.int32)

    gather = D.gather
    try:
        D.gather = indices_only
        data = np.stack([src.next(steps) for _ in range(epochs)])
    finally:
        D.gather = gather
    return data


def count(labels, data):
    tape = data.reshape(-1)
    position = labels["s_pos"]
    light = labels["s_light"]
    pos = [labels[f"s_{name}_p"] for name in KINDS]
    exist = [labels[f"s_{name}_m"] for name in KINDS]
    is_map = (WIN < 63).all(1)
    chosen = np.full(49, 0.2 / 49)
    chosen[HUD_WINDOW] += 0.8
    out = {}
    for name in ("all", "after_collapse"):
        ids = tape if name == "all" else data[150:].reshape(-1)
        night_ids = ids[light[ids] < 0.5]
        report = {"frames": len(ids), "unique_frames": len(np.unique(ids)), "night_frames": len(night_ids)}
        table = {k: dict(eligible=0, uniform=0.0, fixed=0.0) for k in ("map_only", "all_overlaps")}
        for a in range(0, len(night_ids), 8192):
            ix = night_ids[a:a+8192]
            occ = np.zeros((len(ix), 81), bool)
            base = position[ix].astype(np.int32)
            for p, m in zip(pos, exist):
                d = p[ix].astype(np.int32) - base[:, None]
                valid = m[ix] & (np.abs(d[..., 0]) <= 3) & (np.abs(d[..., 1]) <= 4)
                row, target = np.nonzero(valid)
                loc = d[row, target]
                occ[row, (loc[:, 0] + 3) * 9 + (loc[:, 1] + 4)] = True
            ent = occ[:, WIN].any(-1)
            for k, mask in (("map_only", is_map), ("all_overlaps", np.ones(49, bool))):
                useful = ent & mask
                table[k]["eligible"] += int(useful.any(1).sum())
                table[k]["uniform"] += useful.sum() / 49
                table[k]["fixed"] += (useful * chosen).sum()
        out[name] = {**report, "expected_night_creature_draws": table}
    return out


if __name__ == "__main__":
    saved = torch.load(E.ROOT / E.CFG["start"], map_location="cpu", mmap=True, weights_only=False)
    train = D.load_split(saved["cfg"])["train"]
    with np.load(E.ROOT / "artifacts/eda/s0/s0_train_labels.npz") as labels:
        data = training_tape(labels, saved, train)
        report = count(labels, data)
    (HERE / "training_exposure.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)
