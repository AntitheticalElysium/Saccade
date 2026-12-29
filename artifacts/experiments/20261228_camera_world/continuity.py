"""The camera and active eye in two processes at the real batch boundary.
The model, trace and checkpoints are local to the test. The two processes
use independent CUDA captures. Never call this on a production folder.
"""

import sys
import gc
from pathlib import Path
import time
import contextlib
from unittest.mock import patch
import json
import hashlib
import numpy as np
import torch
import end_check as E
import stream_rgb
import work_order
import pilot
from runtime import TR, check
from resume import fingerprint

HERE = Path(__file__).parent.resolve()
CUT = 16
TOTAL = CUT + 2


def sources():
    w = [
        "chronology.py",
        "end_check.py",
        "active.py",
        "quick_live.py",
        "live.cu",
        "instant.py",
        "bundle.py",
        "stream_rgb.py",
        "pool.py",
        "keep.py",
        "continuity.py",
    ]
    w.extend(
        [
            "online.py",
            "scale.py",
            "noise_read.json",
            "lagged.py",
            "expected.py",
            "instrument.py",
            "adaptive.py",
            "scaled_live.py",
        ]
    )
    files = [HERE / k for k in w] + [pilot.V / "work_order.py", HERE / "run/pilot.pt"]
    return dict(pilot.hashes(), **{f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in files})


def carry(t, dev):
    if isinstance(t, torch.Tensor):
        return t.to(dev)
    if isinstance(t, dict):
        return {k: carry(v, dev) for k, v in t.items()}
    if isinstance(t, (tuple, list)):
        return type(t)(carry(v, dev) for v in t)
    if hasattr(t, "__dataclass_fields__"):
        return type(t)(*(carry(x, dev) for x in vars(t).values()))
    if t is None or isinstance(t, (float, bool, int)):
        return t
    raise ValueError(type(t))


def snapshot(net, cfg, book, streams, eye, opt, indices, contract):
    tape = book["store"]
    mem = {k: getattr(tape, k)[:, : tape.t] for k in tape.ROWS}
    mem.update(value=tape.value[:, :, : tape.t])
    active = dict(t=tape.t, pad=tape.first_observation)
    keep = book["h"]
    return dict(
        weights=net.state_dict(),
        optimizer=opt.state_dict(),
        carry=book["carry"],
        cache=book["cache"],
        record=book["record"],
        streams=streams.state(),
        memory=mem,
        store=active,
        pose=(keep.center, keep.covariance, keep.measured),
        history=tuple(vars(keep).values())[3:],
        eye=eye.state(),
        steps=indices.copy(),
        rng=(torch.get_rng_state(), torch.cuda.get_rng_state()),
        cfg=cfg,
        provenance=contract,
    )


def digest(record):
    return {k: fingerprint(v) for k, v in record.items()}


def restore(path, net, cfg, book, streams, eye, opt, contract):
    before = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    if before["cfg"] != cfg or before["provenance"] != contract:
        raise ValueError("Trial configuration or source changed")
    net.load_state_dict(before["weights"])
    opt.load_state_dict(before["optimizer"])
    streams.load_state(before["streams"])
    dev = book["cache"].device
    for k in ("carry", "cache", "record"):
        book[k] = carry(before[k], dev)
    tape = book["store"]
    tape.load(before["memory"])
    assert tape.t == before["store"]["t"]
    tape.first_observation = before["store"]["pad"]
    if len(before["history"]) == 2:
        cls = E.S.History
    else:
        from lagged import History

        cls = History
    book["h"] = cls(*carry(before["pose"] + before["history"], dev))
    eye.load_state(before["eye"])
    torch.set_rng_state(before["rng"][0])
    torch.cuda.set_rng_state(before["rng"][1])
    return before["steps"]


@contextlib.contextmanager
def accelerated(flavor):
    assert flavor in ("rapid", "retained")
    with (
        E.world("full"),
        stream_rgb.use(),
        work_order.active("global"),
        E.pool.shared(),
        E.replay.use(shared=True),
        E.keep.projections() if flavor == "retained" else contextlib.nullcontext(),
        patch.object(E.S, "prepare", E.coherent()),
    ):
        yield


def check_group(a, b):
    return {k: a[k] == b[k] for k in a}


def exercise(mode, mark="rapid"):
    assert mode in ("first", "resume")
    assert mark in ("rapid", "retained")
    check()
    params = TR.pin_kernels()
    torch.cuda.set_per_process_memory_fraction(0.868)
    family = E.Live.__module__
    proof = dict(sources=sources(), flavor=mark, kernels=params, capture=family)
    folder = HERE / "run" / ("restart-" + mark)
    folder.mkdir(exist_ok=True)
    latest = folder / "latest.pt"
    before = folder / "start.json"
    meta = folder / "full.json"
    if mode == "first":
        assert not latest.exists() and not meta.exists()
    net, cfg, book, streams, eye, opt = E.init(folder, 1, True)
    eye._phase = "full"
    live = E.Live(net, True)
    indices = dict(update=0, frames=0, worlds=0)

    def state():
        return snapshot(net, cfg, book, streams, eye, opt, indices, proof)

    def logbook():
        return dict(
            trace=hashlib.sha256(eye.trace.read_bytes()).hexdigest(),
            log=hashlib.sha256(eye.log.read_bytes()).hexdigest(),
        )

    if mode == "resume":
        indices = restore(latest, net, cfg, book, streams, eye, opt, proof)
        hashes = json.loads(before.read_text())
        after = digest(state())
        equality = check_group(hashes["groups"], after)
        trace_load = check_group(hashes["trace"], logbook())
        print("load checks", equality, trace_load, flush=True)
        assert all(equality.values()) and all(trace_load.values())
    cost = 0
    rows = []
    with accelerated(mark):
        for i in range(indices["update"], TOTAL):
            n = 64 if i < CUT else 256
            if i % 8 == 0:
                gc.collect()
            start = time.monotonic()
            raw = streams.next(n)
            results = E.chronology_step(
                net, book, eye, opt, cfg, streams, live, raw, n, i, mark, indices["frames"]
            )
            indices["frames"] += 16 * n
            indices["worlds"] += int(raw["first"][:, 8:].sum())
            indices["update"] += 1
            assert eye.trace_rows == indices["frames"]
            torch.cuda.synchronize()
            rows.append(dict(i=i + 1, length=n, seconds=time.monotonic() - start, **results))
            print(
                i + 1,
                book["store"].t,
                round(rows[-1]["seconds"], 3),
                eye.labelled,
                indices["worlds"],
                flush=True,
            )
            if i + 1 == CUT:
                raw_record = state()
                t = time.monotonic()
                torch.save(raw_record, latest.with_suffix(".partial"))
                latest.with_suffix(".partial").replace(latest)
                cost = time.monotonic() - t
                before.write_text(json.dumps(dict(groups=digest(raw_record), trace=logbook())))
                del raw_record
    stamp = digest(state())
    data = dict(
        groups=stamp,
        trace=logbook(),
        times=rows,
        steps=indices,
        serialized_s=cost,
        checkpoint_bytes=latest.stat().st_size,
        peak=torch.cuda.max_memory_allocated() / 2**30,
    )
    if mode == "first":
        meta.write_text(json.dumps(data, allow_nan=False))
        return
    ref = json.loads(meta.read_text())
    trace_final = check_group(ref["trace"], data["trace"])
    comparison = check_group(ref["groups"], stamp)
    errors = []
    for x, y in zip(ref["times"][CUT:], rows, strict=True):
        a, b = [np.array([*z["objectives"], z["norm"]]) for z in (x, y)]
        errors.append((np.abs(a - b) / np.maximum(1e-7, np.abs(a))).tolist())
    result = dict(
        load=equality,
        logs=trace_load,
        endpoint=comparison,
        trace=trace_final,
        maximum_relative=max(map(max, errors)),
        difference=errors,
        whole=ref,
        restart=data,
    )
    (HERE / ("recovery_" + mark + ".json")).write_text(json.dumps(result, indent=1, allow_nan=False) + "\n")
    print(comparison, trace_final, errors)
    assert all(equality.values()) and indices["worlds"] == 32
    assert all(comparison.values()) and all(trace_final.values())


if __name__ == "__main__":
    exercise(*sys.argv[1:])
