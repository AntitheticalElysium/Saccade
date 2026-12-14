"""Use a bounded share of unused memory only for independent paired quality panels."""

import json
import sys

import torch

from .common import OUT
from .queue_case import execute

if __name__ == "__main__":
    torch.set_num_threads(1)
    free, total = torch.cuda.mem_get_info()
    # Keep at least 2 GiB free beyond this worker's allocator allowance and
    # allow the primary evaluation to resume every case if the cap is binding.
    budget = min(1536 * 2**20, ((free - 2 * 2**30) // (64 * 2**20)) * (64 * 2**20))
    if budget < 896 * 2**20:
        print("Insufficient headroom", free, flush=True)
        sys.exit(0)
    print("Allocator cap, MiB", budget // 2**20, flush=True)
    torch.cuda.set_per_process_memory_fraction(budget / total)
    selection = json.load(open(OUT / "selected.json"))["candidate"]
    seed = int(sys.argv[1])
    panel = sys.argv[2]
    slow = sys.argv[3] if len(sys.argv) > 3 else None
    try:
        if slow:
            execute(seed, panel, selection, 1, "none", slow)
        else:
            # Work back from the main queue. No worker waits on a peer while
            # another independent, as-yet unowned panel is available.
            for available in ("load", "replicate", "ordinary"):
                if execute(seed, available, selection, 2, "none", None, opportunistic=True):
                    break
    except torch.OutOfMemoryError as e:
        print("Local allocator cap reached; normal worker retains this case:", str(e)[:260], flush=True)
        sys.exit(3)
