"""One GPU user at a time. Run only after paired.npz is assembled."""

import gc, sys, time
import torch
from fresh import ROOT
import before, loop, proxy

if __name__ == "__main__":
    assert (ROOT / "paired.npz").exists()
    for name, fn in (("prelook", before.extract), ("free", loop.main), ("cache", proxy.run)):
        if sys.argv[1:] and name not in sys.argv[1:]:
            continue
        start = time.monotonic()
        print("starting", name, flush=True)
        fn()
        gc.collect()
        torch.cuda.empty_cache()
        print(
            "complete",
            name,
            round(time.monotonic() - start, 2),
            int(torch.cuda.max_memory_allocated() / 2**20),
            flush=True,
        )
