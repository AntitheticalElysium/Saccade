"""Standalone NVIDIA-only qualification in an explicitly separate directory.

The evaluated function is the live qualification routine with one read-only capture of
its aggregated draws before bootstrap. No training state is changed or resumed.
"""

from pathlib import Path
import os
import json
import sys
import subprocess
import time
import inspect
import torch
from saccade import predictive_eye as eye, model as M, data as D, train as T
import numpy as np

HERE = Path(__file__).parent
OUT = HERE / "run"
W = T.ROOT / "artifacts/saccade_ap1/p1_world1"


def check_card():
    pids = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"], text=True
    )
    for line in pids.splitlines():
        pid, mem = map(int, line.split(","))
        if pid != os.getpid() and mem > 200:
            raise SystemExit(f"GPU busy (pid {pid}, {mem} MiB). No new work dispatched.")


def capture():
    source = inspect.getsource(eye.qualify)
    marker = "    def lower(values,ids,keep):"
    assert source.count(marker) == 1
    extra = '    captured.update(episode=games,lp=lp,cl=cl,rw=rw,end=end,ending=cat("ending"),visual=cat("visual"))\n'
    scope = dict(vars(eye), captured={})
    exec(source.replace(marker, extra + marker), scope)
    return scope["qualify"], scope["captured"]


@torch.no_grad()
def main(names):
    assert names
    check_card()
    torch.set_num_threads(1)
    dev = torch.device("cuda")
    snap = torch.load(W / "ckpt_10.pt", weights_only=False, map_location="cpu", mmap=True)
    c = snap["fixation_controller"]
    cfg = snap["cfg"]
    assert cfg == T.load_cfg()
    assert c["served_version"] == 3521 and c["version"] == 6021
    torch.manual_seed(1)
    model = M.M0(cfg).to(dev)
    model.load_state_dict(snap["model"])
    model.denoiser.checkpoint = cfg["p1"]["activation_checkpointing"]
    model.train()
    episodes = D.load_split(cfg)["monitor"]
    ctrl = eye.Controller(model, cfg, OUT, dev, 1)
    ctrl.initialized = True
    # The training unit captures its look pass on the carried, fp32 stream states.
    b = cfg["data"]["streams"]
    p = cfg["data"]["context_prefix"]
    streams = D.Streams(episodes, b, p, 1, sensor=cfg["memory"]["sensor"])
    raw = streams.next(64)
    data = {
        k: torch.as_tensor(raw[k], device=dev)
        for k in ("frames", "prev_action", "first", "valid", "reward", "terminated", "action", "position")
    }
    ctrl.rollout(
        data,
        p,
        model.belief.initial(b, dev),
        torch.zeros(b, p + 1, cfg["belief"]["width"], device=dev),
        model.record.zero(b, dev),
        torch.full((b, 64), 0.5, device=dev, dtype=torch.float64),
        cfg["edm"]["shortcut"]["context_signal"],
        31,
        eye.Trace(p + 63),
    )
    print("graph dtypes", [(str(v.dtype), tuple(v.shape)) for v in ctrl.rollout.buffers], flush=True)
    test, arrays = capture()
    for name in names:
        check_card()
        path = HERE / f"monitor_{name}.json"
        start = time.monotonic()
        print("start", name, flush=True)
        if name in ("candidate", "published"):
            head = c[name]
        else:
            head = torch.load(OUT / (name + ".pt"), map_location="cpu", weights_only=True)
        ctrl.candidate.load_state_dict(head)
        for k in ("mean", "std", "scale"):
            getattr(ctrl, k).copy_(c[k])
        data = test(model, ctrl, episodes)
        torch.cuda.synchronize()
        if name == "candidate":
            last = json.loads((W / "predictive_gaze.jsonl").read_text().splitlines()[-1])
            diff = {k: abs(data[k]["mean"] - last["readings"][k]["mean"]) for k in eye.GUARDS}
            print("vs log", diff, flush=True)
            data["vs_logged"] = diff
        data["passed"] = all(data[k]["lower"] >= -(0.0002 if k == "visual" else 0.01005) for k in eye.GUARDS)
        np.savez_compressed(OUT / f"monitor_{name}.npz", **arrays)
        path.write_text(json.dumps(data, indent=1) + "\n")
        print(
            name,
            data["passed"],
            [(k, round(data[k]["mean"], 6), round(data[k]["lower"], 6)) for k in eye.GUARDS],
            round(time.monotonic() - start, 1),
            flush=True,
        )


if __name__ == "__main__":
    main(sys.argv[1:])
