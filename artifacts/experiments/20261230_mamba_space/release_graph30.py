"""Collect unreachable Python reference cycles when the detached visual graph has no backward.
No learning or model changes. Training receipts still pin the unmodified computational code."""

import gc, sys, functools
from unittest.mock import patch
from base30 import torch, save, HERE, RUN, sha, check
import develop30 as A

f = A.Engine.forward
s = A.Engine.step
counts = []


@functools.wraps(f)
def forward(self, *args, **kwargs):
    out = f(self, *args, **kwargs)
    if hasattr(self, "arm") and self.arm.interface in ("lesson", "together"):
        # Collect immediate reference cycles after each microbatch. Disable neither
        # autograd nor any component of the actual forward.
        gc.collect(0)
    return out


@functools.wraps(s)
def step(self):
    result = s(self)
    current = torch.cuda.memory_allocated()
    if self.arm.interface in ("lesson", "together"):
        gc.collect(1)
        if torch.cuda.memory_allocated() > 1700000000:
            gc.collect()
    after = torch.cuda.memory_allocated()
    counts.append((int(current), int(after)))
    if len(counts) <= 5 or len(counts) % 150 == 0:
        print(
            "alloc before/after GC, MB",
            len(counts),
            round(current / 1e6),
            round(after / 1e6),
            flush=True,
        )
    return result


if __name__ == "__main__":
    arm = sys.argv[1]
    assert arm in ("lesson", "together")
    with (
        patch.object(A.Engine, "forward", forward),
        patch.object(A.Engine, "step", step),
    ):
        A.train("bridge.json", arm, int(sys.argv[2]) if len(sys.argv) > 2 else None)
    save(
        "clock_memory_" + arm,
        dict(
            wrapper=sha(__file__),
            steps=len(counts),
            first=counts[:10],
            last=counts[-1],
            maximum=max(v for k, v in counts),
            program=A.sources(),
        ),
    )
