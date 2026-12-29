"""Single instrument for the three predeclared intact private-state readings."""

import private30 as P
import linear30 as L
import twodates30 as T
from base30 import check, torch, sha, save, HERE, RUN
from pathlib import Path
import gc, sys, json, time


def clear():
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    check(True)


def main(names):
    assert P.GPU
    torch.backends.cuda.matmul.allow_tf32 = False
    for key in names:
        assert key in ("parent", "direct", "joint")
        began = time.monotonic()
        stats = {}
        for f, k in [(P.collect, "extract"), (L.run, "recent"), (T.run, "earlier")]:
            clear()
            tic = time.monotonic()
            print(key, k, "begin", round(tic - began, 1), flush=True)
            torch.cuda.reset_peak_memory_stats()
            f(key)
            clear()
            stats[k] = dict(
                seconds=time.monotonic() - tic, peak=torch.cuda.max_memory_allocated()
            )
        root = L.matrixfile(key)
        files = {q.name: sha(q) for q in sorted(root.glob("*.npz"))}
        assert len(files) == len(L.ORDER) * 3
        outputs = {
            q: sha(HERE / (q + "_" + key + ".json")) for q in ("ridge", "twodates")
        }
        save("inspected_" + key, dict(input=files, outputs=outputs, stats=stats))
        print("done", key, round(time.monotonic() - began, 1), flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
