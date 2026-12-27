"""Delay only the score publication on 64-step replay for four successive segments."""

import contextlib
import sys
from unittest.mock import patch
import torch
import instrument
import scale
import online
from expected import judge as J
from dataclasses import replace


@contextlib.contextmanager
def more(cls):
    base = cls.collect
    age = 0
    completed = []
    memory = None

    def delayed(self, h, worlds, shape):
        nonlocal age, memory
        if getattr(h, "fact", None) is None:
            completed.clear()
            age = 0
            memory = None
        else:
            completed.append(h.fact)
            age += 1
            if age % 4 == 0:
                memory = torch.stack(completed).mean(0)
                completed.clear()
        if hasattr(h, "fact"):
            h = replace(h, fact=memory)
        base(self, h, worlds, shape)

    with patch.object(cls, "collect", delayed):
        yield


def run(name):
    cls, use, key = (
        (online.Online, online.active, "online") if name == "online" else (scale.Scalar, scale.use, "pilot")
    )
    with use("cue"), more(cls), instrument.rename(key, "long"):
        J.run(key, ["clean", "intact"])


if __name__ == "__main__":
    run(sys.argv[1])
