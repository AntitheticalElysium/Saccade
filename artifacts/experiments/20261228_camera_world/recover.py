"""Inspect allocation and number of active spatial matches without changing the trainer or its RNG."""

import gc
from pathlib import Path
from unittest.mock import patch
import json
import torch
import pilot
import exercise_time as A
from runtime import M

HERE = Path(__file__).resolve().parent


def run():
    memory = torch.cuda
    step = A.step
    path = HERE / "run" / "allocations.jsonl"

    def watch(net, cfg, opt, book, c, i, *a, **kw):
        def status():
            return [
                round(v() / 2**20, 1)
                for v in (memory.memory_allocated, memory.memory_reserved, memory.max_memory_allocated)
            ]

        info = dict(step=i + 1, pre=status(), uid=book["store"].t, n=0)
        if i % 16 == 0 or memory.memory_allocated() > 1.3 * 2**30:
            info["collected"] = gc.collect()
            info["aftergc"] = status()
        if i % 128 == 0:
            memory.empty_cache()
        active = M.PlaceStore.candidates

        def lookup(st, *args):
            t = active(st, *args)
            info["n"] += len(t[0])
            info["read"] = status()
            return t

        with patch.object(M.PlaceStore, "candidates", lookup):
            try:
                ret = step(net, cfg, opt, book, c, i, *a, **kw)
                info["ok"] = True
                return ret
            finally:
                info["end"] = status()
                with path.open("a") as w:
                    print(json.dumps(info), file=w)
                if i % 32 == 0:
                    print(info, flush=True)

    with patch.object(A, "step", watch):
        pilot.run("pilot")


if __name__ == "__main__":
    run()
