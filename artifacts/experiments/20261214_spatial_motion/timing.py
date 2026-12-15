"""Complete AP1 updates from the SAME warmed optimizer, streams, memory and serving eye. Reverse order by seed."""

import sys, time, json
from contextlib import nullcontext
from tempfile import TemporaryDirectory
from pathlib import Path
import torch
from saccade import train as T, data as D, model as M, predictive_eye as PE
from .common import load, folder, dump
from .spatial import installed
from .train import fit


def bench(seed, arm):
    short, long = 28, 10
    name = "timed_" + arm
    root = folder(seed, name)
    root.mkdir(exist_ok=True)
    if not (root / "latest.pt").exists():
        src = folder(seed, "native") / "latest.pt"
        ck = load(src)
        assert ck["experiment"] == (seed, "native", 256, 24)
        assert ck["place"]["seen"].numel() > 0
        assert ck["opt"]["state"]
        ck["fixation_controller"].update(trace_rows=0, log_bytes=0)
        ck["state"] = dict(update=12500 - short, frames=(12500 - short) * 1024, next_ckpt=1)
        for k in ("experiment", "motion", "motion_opt"):
            ck.pop(k)
        T.atomic_checkpoint(ck, root / "latest.pt")
        del ck
    fit(seed, arm, short, long, tag=name)


def timed(f, *aa):
    torch.cuda.synchronize()
    start = time.perf_counter()
    result = f(*aa)
    torch.cuda.synchronize()
    return time.perf_counter() - start, result


def checkpoint(seed, arm):
    # Measure the final matched worlds and candidate heads before any release. Never update these snapshots.
    root = folder(seed, arm)
    dest = root / "monitor.json"
    if dest.exists():
        return
    cfg = T.load_cfg()
    dev = torch.device("cuda")
    src = root / "latest.pt"
    split = D.load_split(cfg)
    ck = torch.load(src, map_location=dev, weights_only=False)
    assert ck["experiment"] == (seed, arm, 256, 24)
    m = M.M0(cfg).to(dev)
    m.load_state_dict(ck["model"])
    hooks = installed() if arm == "spatial" else nullcontext()
    with hooks, TemporaryDirectory(dir=root) as wd:
        eye = PE.Controller(m, cfg, Path(wd), dev, ck["world_seed"])
        state = ck["fixation_controller"]
        state.update(trace_rows=0, log_bytes=0)
        eye.load_state(state)
        assert eye.initialized
        with torch.random.fork_rng(devices=[0]):
            rt, passed = timed(eye.release, m, split["monitor"], ck["state"]["frames"])
        report = json.loads(eye.log.read_text().splitlines()[-1])
        assert report["passed"] == passed
        print("release", arm, rt, report["passed"], flush=True)
        ck["fixation_controller"] = eye.state()
        if arm == "native":
            ck.pop("motion")
            ck.pop("motion_opt")
        snap = sum(timed(T.atomic_checkpoint, ck, Path(wd) / name)[0] for name in ("save.pt", "latest.pt"))
        del ck
        elapsed, read = timed(T.monitor, m, cfg, split["monitor"])
        row = dict(
            arm=arm,
            seed=seed,
            release_s=rt,
            release=report,
            save_pair_s=snap,
            monitor_s=elapsed,
            monitor=read,
            peak_gib=torch.cuda.max_memory_allocated() / 2**30,
        )
        dump(dest, row)
        print("checkpoint", arm, row, flush=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    {"bench": bench, "checkpoint": checkpoint}[sys.argv[1]](int(sys.argv[2]), sys.argv[3])
