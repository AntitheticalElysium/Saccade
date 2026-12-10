import importlib
from pathlib import Path
import numpy as np
import torch
from saccade import data as D
from saccade.eval import s1 as S

A = importlib.import_module("artifacts.experiments.20261115_awake_duration.audit")
HERE = Path("/tmp/saccade_temporal_teaching")


def features(raw):
    # Inputs are the existing coarse measurements, without estimating an age.
    p = A.pool(raw)
    b = p.reshape(len(p), 81, 3, 9)
    channel_means = b.mean(-1, keepdims=True)
    # Nine luminance samples and per-channel means. Uniform over patches.
    x = np.concatenate([b.mean(-2), channel_means[..., 0]], -1).astype(np.uint8)
    key = A.signature(p)
    event = np.r_[np.zeros((1, 81), bool), (key[1:] != key[:-1]).any(-1)]
    return x, event


def main():
    HERE.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    rng = np.random.default_rng(617)
    for split in ("train", "dev"):
        with np.load(S.LABELS / f"s0_{split}_labels.npz") as f:
            eps = S.episodes(f)
        selected = (
            np.sort(rng.choice(len(eps), 480, replace=False))
            if split == "train"
            else np.arange(4, len(eps), 5)
        )
        counts = np.array([eps[e].T + 1 for e in selected])
        xs = np.empty((counts.sum(), 81, 12), np.uint8)
        cs = np.empty((counts.sum(), 81), bool)
        act = np.empty(counts.sum(), np.uint8)
        off = np.r_[0, np.cumsum(counts)]
        for j, e in enumerate(selected):
            ep = eps[e]
            f = D.RP.episode_fields(ep.shard, ep.slot)
            raw = f["observations"].numpy()
            sl = slice(off[j], off[j + 1])
            xs[sl], cs[sl] = features(raw)
            act[sl] = np.r_[f["actions_taken"].numpy(), 0]
            if j % 120 == 0:
                print(split, j, len(selected), flush=True)
        np.savez(
            HERE / f"{split}.npz", x=xs, change=cs, action=act, ep=selected, off=off
        )
        print(split, len(act), float(cs.mean()), flush=True)


if __name__ == "__main__":
    main()
