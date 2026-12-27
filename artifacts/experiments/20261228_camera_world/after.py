"""Continue a trained camera with and without serving its calibrated reliability read.
A new paired experiment, with a read-only source. No production recovery paths.
"""

import sys
import hashlib
import json
import gc
from pathlib import Path
import subprocess
import torch
import numpy as np
from unittest.mock import patch
import instrument
import scale
import stable
import pilot
import continuity
from expected import R, replay, judge as J
import exercise_time as A
from resume import fingerprint

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
LAB = HERE / "run"
SOURCE = LAB / "pilot-recovery.pt"
ARCHIVE = "25c50a12e6428a60c7ce13e8cb147c2b97c001878fc4a3665301334c7c8c6fe6"
UPDATES = 256
PREFIX = "artifacts/experiments/20261228_maze_clock/"
CAL = HERE / "pre_896.json"


def verify():
    assert hashlib.file_digest(SOURCE.open("rb"), "sha256").hexdigest() == ARCHIVE
    state = torch.load(SOURCE, map_location="cpu", mmap=True, weights_only=False)
    assert state["i"] == 896 and state["info"]["streams"] == 8
    original = state["info"]["hashes"]
    assert original == json.load(open(HERE / "pilot.json"))["hashes"]
    now = pilot.hashes()
    differences = {k: v for k, v in original.items() if v != now[k]}
    assert set(differences) == {PREFIX + "runtime.py", PREFIX + "installation.py", "installation.py"}
    for k, v in differences.items():
        path = k if k.startswith(PREFIX) else PREFIX + k
        old = subprocess.check_output(["git", "show", "71b2512d:" + path], cwd=ROOT)
        assert hashlib.sha256(old).hexdigest() == v
    return state, dict(ancestor=ARCHIVE, version="71b2512d", different_source=differences, current=now)


def calibrate():
    verify()
    with (
        scale.use("off"),
        patch.object(scale, "TRAIN", LAB / "pre_896.npz"),
        patch.object(scale, "CAL", CAL),
        patch.object(scale, "SOURCE", SOURCE),
    ):
        if not scale.TRAIN.exists():
            R.variants.replacement(
                scale.prepare,
                [
                    ("[1024:1120]", "[400:496]"),
                    ('cfg = ck["cfg"]', 'cfg = R.configuration()\n    cfg["data"]["channels"] = 3'),
                ],
            )()
        scale.fit()


def restore(state, net, opt, book, streams):
    # Transfer into the new experimental variant after verifying the parent.

    net.load_state_dict(state["model"])
    opt.load_state_dict(state["opt"])
    streams.load_state(state["streams"])
    st = book["store"]
    for k, v in state["memory"].items():
        getattr(st, k).copy_(v)
    st.t = state["at"]
    st.first_observation = state["pad"]
    book.update(continuity.carry(state["state"], torch.device("cuda")))
    torch.set_rng_state(state["cpu"])
    torch.cuda.set_rng_state(state["gpu"])
    audited = dict(
        model=net.state_dict(),
        opt=opt.state_dict(),
        streams=streams.state(),
        state={k: v for k, v in book.items() if k != "store"},
        cpu=torch.get_rng_state(),
        gpu=torch.cuda.get_rng_state(),
        memory={k: getattr(st, k) for k in state["memory"]},
        at=st.t,
        pad=st.first_observation,
    )
    equality = {k: fingerprint(v) == fingerprint(state[k]) for k, v in audited.items()}
    assert all(equality.values()), equality
    return equality


def develop(name):
    import time

    assert name in ("later", "shadow")
    served = name == "later"
    mode = "cue" if served else "off"
    R.check()
    R.TR.pin_kernels()
    torch.cuda.set_per_process_memory_fraction(0.867)
    dest = LAB / (name + ".pt")
    assert not dest.exists()
    source, contract = verify()
    contract.update(
        calibration=hashlib.sha256(CAL.read_bytes()).hexdigest(),
        new={
            str(x.name): hashlib.sha256(x.read_bytes()).hexdigest()
            for x in [
                Path(__file__),
                Path(scale.__file__),
                Path(stable.__file__),
                HERE / "ordered.py",
                HERE / "lagged.py",
            ]
        },
    )
    with scale.use(mode), patch.object(scale, "CAL", CAL):
        m, cfg, _, book, _ = A.build("cuda", 8, 1265)
        episodes = R.D.load_split(cfg)["train"][:512]
        streams = R.D.Streams(episodes, 8, 8, seed=188, sensor=None)
        R.TR.set_reward_values(m, episodes)
        opt = pilot.schedule(m, cfg)
        eq = restore(source, m, opt, book, streams)
        first = source["i"]
        del source
        current = dict(
            transferred=eq, rate=[p["lr"] for p in opt.param_groups], history=[], sources=contract, arm=name
        )
        row = m.denoiser.place.fields
        h = hashlib.sha256()
        then = time.monotonic()
        with (
            stable.use(),
            A.context("cuda"),
            patch.object(scale.Scalar, "compare", replay.share(replay.contiguous_slices())),
        ):
            for i in range(first, first + UPDATES):
                if i % 8 == 0:
                    gc.collect()
                st = book["store"]
                if st.t + 64 > 1265:
                    st.room(64, 8)
                    st.first_observation = 0
                raw = streams.next(64)
                for k in ("world", "ts", "fixation", "action", "felt"):
                    h.update(raw[k].tobytes())
                row.join(8 * 64 * i)
                row.watching = True
                strength = np.array([0.0, 0.0, 0.015, 0.02, 0.03, 0.04, 0.05, 0.06])
                save = i < first + 2 or (i + 1) % 32 == 0
                output = A.step(m, cfg, opt, book, raw, i, chronology=True, noise=strength, take=save)
                row.publish()
                if save:
                    x, probes = output
                    measurement = dict(
                        update=i + 1,
                        elapsed=time.monotonic() - then,
                        peak=torch.cuda.max_memory_allocated() / 2**30,
                        rng=fingerprint(torch.cuda.get_rng_state()),
                        digest=h.hexdigest(),
                        **x,
                    )
                    current["history"].append(measurement)
                    print(name, i + 1, x["g1"], x["global_grad"], measurement["elapsed"], flush=True)
        torch.save(dict(model=m.state_dict(), cfg=cfg, info=current), dest.with_suffix(".partial"))
        dest.with_suffix(".partial").replace(dest)
    (HERE / (name + ".json")).write_text(json.dumps(current, indent=1, allow_nan=False) + "\n")


if __name__ == "__main__":
    task = sys.argv[1]
    if task == "train":
        develop(sys.argv[2])
    elif task == "test":
        name = sys.argv[2]
        with scale.use("cue"), patch.object(scale, "CAL", CAL):
            J.run(name, J.TESTS)
    elif task == "blind":
        with scale.use("off"), instrument.rename("later", "blind"):
            J.run("later", ["clean", "intact"])
    elif task == "verify":
        state, tag = verify()
        print(state["i"], tag["ancestor"])
    elif task == "calibrate":
        calibrate()
    else:
        raise ValueError()
