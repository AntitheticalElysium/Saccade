"""CPU-only common inputs. No changes to the upstream modules or saved runs on disk."""

from importlib import import_module
from pathlib import Path
import os
import sys

# Constrain only this experiment's entry points on the shared training host.
if hasattr(os, "sched_getaffinity") and "20261216_aw1_readouts" in sys.argv[0]:
    lanes = sorted(os.sched_getaffinity(0))
    if set((6, 8, 10)) <= set(lanes):
        os.sched_setaffinity(0, {6, 8, 10})
    os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
import time
import json
import numpy as np
import torch

P = "artifacts.experiments.20261216_ap1_integration"
C = import_module(P + ".common")
R = import_module(P + ".dream")
HERE = Path(__file__).resolve().parent
OUT = HERE / "run"
OUT.mkdir(exist_ok=True)


def dump(name, result):
    p = HERE / (name + ".json")
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, indent=1, allow_nan=False, default=lambda t: t.tolist()) + "\n")
    tmp.replace(p)


def save(name, **kw):
    path = OUT / (name + ".npz")
    tmp = path.with_suffix(".partial.npz")
    np.savez(tmp, **kw)
    tmp.replace(path)


def log(*x):
    print(round(time.monotonic(), 1), *x, flush=True)


def archive(name):
    return dict(np.load(OUT / (name + ".npz")))


def guard():
    for _ in range(240):
        gb = int(Path("/proc/meminfo").read_text().split("MemAvailable:")[1].split()[0]) / 2**20
        if gb > 6:
            return
        log("waiting for headroom", gb)
        time.sleep(15)
    raise MemoryError("insufficient headroom")


def data(cfg, dev):
    d = C.D.load_split(cfg)["dev" if dev else "train"]
    with np.load(C.S.LABELS / ("s0_dev_labels.npz" if dev else "s0_train_labels.npz")) as a:
        lookup = {(int(s), int(slot)): i for i, (s, slot) in enumerate(zip(a["ep_shard"], a["ep_slot"]))}
        index = np.array([lookup[(e.shard, e.slot)] for e in d])
        lens = a["ep_T"].astype(int)
        starts = np.r_[0, (lens + 1).cumsum()[:-1]]
        flags = a["t_exogenous"]
    s = index
    if dev:
        np.testing.assert_array_equal(s, np.arange(len(s)))
        with np.load(C.W / "s1/results.samples.npz") as f:
            gaze = f["gaze_history"]
        offset = starts
    else:
        fs = archive("tape")
        offset = fs["offset"]
        gaze = C.C.CENTRES.numpy()[fs["window"]]
    return d, offset, gaze, starts[s] - s, flags


def gather(spec, rows, L):
    ep, off, looks, ti, flags = spec
    recs = []
    expert = []
    for lane, e in enumerate(rows):
        length = min(ep[e].T, L)
        assert off[e] >= 0 and length == L
        recs.append(
            [(int(e), lane + 1, t, int(x), int(y)) for t, (x, y) in enumerate(looks[off[e] : off[e] + L + 1])]
        )
        expert.append(~flags[ti[e] : ti[e] + L].astype(bool))
    c = C.T.tensors(C.D.gather(ep, recs, sensor="artifacts/eda/s0"), C.CPU)
    assert c["first"][:, 0].all() and not c["first"][:, 1:].any()
    c["expert"] = torch.tensor(np.stack(expert))
    return c


def measure(ids, x, mask=None, y=None):
    return C.measure(ids, x, mask, y)
