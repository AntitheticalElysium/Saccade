"""Bounded eight-stream camera development experiment from scratch.
No old world, no teacher action, no served eye, no long training endpoint.
"""

import hashlib
import sys
import json
import math
import time
from pathlib import Path
import torch
import numpy as np
import exercise_time as A
import replay
import runtime as R
from local import V
from combined import pinned

HERE = Path(__file__).parent.resolve()
LAB = HERE / "run"
UPDATES = 1024
B = 8
L = 64


def hashes():
    paths = [
        HERE / k
        for k in ["pilot.py", "local.py", "session.py", "exercise_time.py", "replay.py", "chronology.py"]
    ]
    paths += [
        V / k
        for k in [
            "place_ref.py",
            "walk3.cu",
            "walk3.py",
            "evidence_kernel.py",
            "before.py",
            "installation.py",
        ]
    ]
    from installation import additional

    return {
        **R.hashes(),
        **additional(),
        **{f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in paths},
        "reference": hashlib.sha256(pinned).hexdigest(),
    }


def schedule(net, cfg):
    options = cfg["optimizer"]
    senses = set(net.sensor.parameters())
    rows = []
    for group in net.param_groups():
        for sensor in (False, True):
            member = [p for p in group["params"] if (p in senses) == sensor]
            if member:
                rows.append(
                    dict(group, params=member, maximum=0.001 if sensor else options["lr"] * group["lr_scale"])
                )
    return torch.optim.AdamW(rows, lr=options["lr"], betas=options["betas"], eps=options["eps"])


def stash(dst, i, net, optimizer, state, streams, info):
    st = state["store"]
    fixed = {k: v for k, v in state.items() if k != "store"}
    mem = {k: getattr(st, k) for k in list(st.ROWS) + ["value"]}
    x = dict(
        i=i,
        model=net.state_dict(),
        state=fixed,
        memory=mem,
        at=st.t,
        pad=st.first_observation,
        opt=optimizer.state_dict(),
        streams=streams.state(),
        cpu=torch.get_rng_state(),
        gpu=torch.cuda.get_rng_state(),
        info=info,
    )
    torch.save(x, dst.with_suffix(".partial"))
    dst.with_suffix(".partial").replace(dst)


def restore(dst, net, opt, state, streams, info):
    x = torch.load(dst, weights_only=False, map_location="cpu", mmap=True)
    assert x["info"]["hashes"] == info["hashes"]
    info["history"] = x["info"]["history"]
    net.load_state_dict(x["model"])
    opt.load_state_dict(x["opt"])
    streams.load_state(x["streams"])
    st = state["store"]
    for k, v in x["memory"].items():
        getattr(st, k).copy_(v)
    st.t = x["at"]
    st.first_observation = x["pad"]

    def device(d):
        if isinstance(d, (tuple, list)):
            return type(d)(device(v) for v in d)
        if isinstance(d, torch.Tensor):
            return d.cuda()
        if isinstance(d, dict):
            return {k: device(v) for k, v in d.items()}
        if hasattr(d, "__dataclass_fields__"):
            return type(d)(*(device(v) for v in vars(d).values()))
        if d is None:
            return None
        raise TypeError(type(d))

    state.update(device(x["state"]))
    torch.set_rng_state(x["cpu"])
    torch.cuda.set_rng_state(x["gpu"])
    return x["i"]


def run(name, stop=UPDATES):
    assert name in ("pilot", "smoke") and 1 <= int(stop) <= UPDATES
    R.check()
    torch.cuda.set_per_process_memory_fraction(0.868)
    R.TR.pin_kernels()
    net, cfg, _, book, _ = A.build("cuda", B, cap=1265)
    episodes = R.D.load_split(cfg)["train"][:512]
    assert len(episodes) == 512
    streams = R.D.Streams(episodes, B, 8, seed=188, sensor=None)
    R.TR.set_reward_values(net, episodes)
    optimizer = schedule(net, cfg)
    field = net.denoiser.place.fields
    start = 0
    label = LAB / (name + ".pt")
    statefile = LAB / (name + "-recovery.pt")
    assert not label.exists()
    info = dict(
        hashes=hashes(),
        regions=len(episodes),
        streams=B,
        updates=UPDATES,
        seed=711,
        stream_seed=188,
        slice=L,
        history=[],
        eye="uniform",
        optimizer=dict(peak=0.0001, encoder=0.3, camera=0.001, clip=1.0, warm=100),
    )
    if statefile.exists():
        start = restore(statefile, net, optimizer, book, streams, info)
    print("start", start, "to", stop, flush=True)
    then = time.monotonic()
    with A.context("cuda"), replay.use(shared=True):
        for i in range(start, int(stop)):
            st = book["store"]
            if st.t + 64 > 1265:
                st.room(64, 8)
                st.first_observation = 0
            data = streams.next(64)
            # Camera and world learn together. One quarter of lanes has reliable
            # odometry, the others encounter different disturbance amplitudes.
            strength = np.array([0.0, 0.0, 0.015, 0.02, 0.03, 0.04, 0.05, 0.06]) * min(1.0, (i + 1) / 205.0)
            decay = (0.1 + 0.9 * (0.5 + 0.5 * math.cos(math.pi * i / UPDATES))) * min(1.0, (i + 1) / 100.0)
            for group in optimizer.param_groups:
                group["lr"] = group["maximum"] * decay
            # The contribution and surprise fields start after one tenth of
            # full AP1. All pilot encounters are earlier than that.
            field.join(B * i * 64)
            field.watching = True
            trace = i < 2 or i % 32 == 31
            out = A.step(net, cfg, optimizer, book, data, i, chronology=True, noise=strength, take=trace)
            field.publish()
            if trace:
                measurements, _ = out
                row = dict(
                    index=i + 1,
                    elapsed=time.monotonic() - then,
                    peak=torch.cuda.max_memory_allocated() / 2**30,
                    amplitude=float(strength.max()),
                    **measurements,
                )
                info["history"].append(row)
                print(
                    i + 1,
                    *[
                        round(row[k], 5)
                        for k in ("elapsed", "g1", "photo", "position", "global_grad", "peak")
                    ],
                    flush=True,
                )
            if (i + 1) % 128 == 0 or i + 1 == int(stop):
                if i + 1 == UPDATES:
                    torch.save(
                        dict(model=net.state_dict(), info=info, cfg=cfg), label.with_suffix(".partial")
                    )
                    label.with_suffix(".partial").replace(label)
                else:
                    stash(statefile, i + 1, net, optimizer, book, streams, info)
    info["current"] = int(stop)
    (HERE / (name + ".json")).write_text(json.dumps(info, allow_nan=False, indent=1) + "\n")


if __name__ == "__main__":
    run(*sys.argv[1:])
