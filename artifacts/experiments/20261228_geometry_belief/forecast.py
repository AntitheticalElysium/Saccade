"""Full frozen world. Five arms, one replay per walk per arm, with cold resume at a completed walk."""

from pathlib import Path
import time, sys, json, os, gc, resource, hashlib
import torch, numpy as np
import segments as F
import world as W
from world import HOME, HERE, network
import confidence as L
import carrier as C
from binding import E

ARMS = [("poor", "bare"), ("poor", "time"), ("poor", "shared"), ("clean", "bare"), ("clean", "time")]
A = ["-".join(k) for k in ARMS]
FIRST = [0, 3, 7, 12, 16, 21]
ORDER = [(g, j) for j in FIRST + [i for i in range(24) if i not in FIRST] for g in E.DEV]
rng = np.random.default_rng(561)


# Split inside the sizes. Each process gets entire independent worlds.
def lane(g, j):
    return (g - 2) // 2


def path(g, j, i):
    return HERE / f"frame-{g}-{j}-{A[i]}.npz"


def history():
    return {
        n: W.N.sha(HOME / n)
        for n in (
            "world.py",
            "world_fast.py",
            "forecast.py",
            "segments.py",
            "segment.cpp",
            "confidence.py",
            "confidence_eval.py",
            "carrier.py",
        )
    }


def run(worker, groups):
    net, cfg, metadata = network(2)
    reader = W.rgb()
    trial = history()
    trial["model"] = metadata["model"]
    trial["reader"] = W.N.sha(HERE / "reader.pt")
    trial["kernel"] = W.N.sha(W.OUT / "segment.so")
    assert not torch.cuda.is_available()
    for tag in ("time", "shared"):
        trial[tag] = W.N.sha(L.path(tag, W.TAPE))
    trial["basis"] = W.N.sha(C.path("conditional", "delta", W.TAPE))
    header = json.dumps(trial, sort_keys=True)
    start = time.monotonic()
    for g, j in ORDER:
        if worker != -1 and lane(g, j) != worker:
            continue
        t, kinds = W.panel_pairs(g, j)
        assert kinds.shape == (8, 81)
        length = 1001
        print("life", g, j, round(time.monotonic() - start, 1), flush=True)
        cache = None
        for i in groups:
            dest = path(g, j, i)
            if dest.exists():
                with np.load(dest) as z:
                    assert str(z["source"]) == header and np.array_equal(z["t"], t)
                continue
            sensor, arm = ARMS[i]
            if sensor != cache:
                d = W.collect(net, g, j, sensor, length)
                cache = sensor
            print("begin", A[i], g, j, flush=True)
            with F.active():
                out = W.evaluate(net, cfg, reader, d, arm, t)
            assert out["scores"].shape == (8, 81, 5) and out["prior"].shape == (1000,)
            with dest.with_suffix(".tmp").open("wb") as f:
                np.savez(
                    f,
                    **out,
                    source=header,
                    arm=A[i],
                    g=g,
                    j=j,
                    t=t,
                    kind=kinds,
                    reward=d[1]["reward"][0, 1:].numpy(),
                )
            dest.with_suffix(".tmp").replace(dest)
            gc.collect()
            print("saved", A[i], g, j, round(time.monotonic() - start, 1), flush=True)
        if cache is not None:
            del d
        W.D.shard.cache_clear()
        gc.collect()
    print("complete", worker, groups, round(time.monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    run(int(sys.argv[1]), list(map(int, sys.argv[2:])) if sys.argv[2:] else list(range(len(ARMS))))
