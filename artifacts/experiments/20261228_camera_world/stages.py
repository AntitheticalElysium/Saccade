"""Matched update clock, one exposure phase at a time.
Excludes checkpoints and scientific evaluation. All stages require the live eye.
"""

import gc
import sys
import torch
from pathlib import Path
from unittest.mock import patch
import end_check as E


def other(seed):
    original = E.init

    def sample(*a):
        net, cfg, book, streams, eye, opt = original(*a)
        # A different 16-stream realization with an independent order and
        # different episodes from both the camera learner and price screen.
        eligible = E.TR.D.load_split(cfg)["train"][512:]
        assert len(eligible) >= 512
        new = E.TR.D.Streams(eligible, 16, 8, seed=seed, sensor=None, corpora=cfg["data"]["corpora"])
        return net, cfg, book, new, eye, opt

    return sample


def price(tag, flavor, part):
    E.check()
    choices = {
        "start": (64, 24, 8),
        "learn": (64, 24, 8),
        "middle": (64, 24, 8),
        "bootstrap": (64, 156, 4),
        "short": (64, 40, 8),
        "long": (256, 20, 4),
    }
    assert part in (*choices, "early")
    for k in ["start", "learn", "middle"] if part == "early" else [part]:
        L, n, w = choices[k]
        code = tag + "_" + k
        dst = Path(__file__).parent / (code + ".json")
        if dst.exists():
            raise FileExistsError(dst)
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        with patch.object(E, "init", other(824) if k in ("long", "short") else E.init):
            E.run(code, L, n, w, flavor, k if k not in ("short", "long") else "full")


if __name__ == "__main__":
    price(*sys.argv[1:])
