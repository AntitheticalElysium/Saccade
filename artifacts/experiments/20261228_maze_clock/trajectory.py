"""160 matched steps, including eye bootstrap and the actual full monitor.
Never a production launch. No promotion and no persistent model.
"""

import hashlib
import json
from pathlib import Path
import sys
import tempfile
import time
import numpy as np
import torch
from unittest.mock import patch
import contextlib
from runtime import TR, OUT, FAST, configuration, install, check, save
import installation
from measure import telemetry


def digest(net):
    data = hashlib.sha256()
    for k, q in (net if isinstance(net, dict) else net.state_dict()).items():
        data.update(k.encode())
        data.update(q.detach().cpu().contiguous().view(-1).view(torch.uint8).numpy().tobytes())
    return data.hexdigest()


def run(tag):
    check()
    assert tag in ("reference", "opt")
    n = 160
    torch.cuda.set_per_process_memory_fraction(0.868)
    cfg = configuration()
    cfg["p1"]["checkpoint_every_fraction"] = n * 1024 / cfg["p1"]["frames"]
    eye = cfg["fixation"]["predictive_eye"]
    assert (eye["bootstrap_sites"], eye["bootstrap_steps"], eye["bootstrap_alternatives"]) == (600, 700, 49)
    eye["label_after_frames"] = 0
    if tag == "opt":
        installation.mark(cfg)
        installation.pin()
    label = "trajectory_" + tag
    then = time.monotonic()
    measurements = []
    first = {}

    def timing(original, key):
        def timed(*a, **kw):
            torch.cuda.synchronize()
            at = time.monotonic()
            ans = original(*a, **kw)
            torch.cuda.synchronize()
            note = dict(operation=key, seconds=time.monotonic() - at)
            if key == "write":
                note.update(size=a[1].stat().st_size, where=a[1].name)
                if not first:
                    first["hash"] = digest(a[0]["model"]) if isinstance(a[0]["model"], dict) else None
            measurements.append(note)
            print(note, flush=True)
            return ans

        return timed

    stages = installation.chosen() if tag == "opt" else install(FAST)
    with tempfile.TemporaryDirectory(dir=OUT, prefix="study-") as tmp, stages, telemetry(True) as hw:
        folder = Path(tmp)

        def defer(controller, *a):
            assert controller.initialized and controller.served_version == 0 and controller.labelled >= 600

        with (
            open(OUT / (label + ".log"), "w") as report,
            contextlib.redirect_stdout(report),
            patch.object(TR.Controller, "release", defer),
            patch.object(TR, "encoder_diagnostics", timing(TR.encoder_diagnostics, "diagnostics")),
            patch.object(TR, "monitor", timing(TR.monitor, "monitor")),
            patch.object(TR, "atomic_checkpoint", timing(TR.atomic_checkpoint, "write")),
        ):
            net = TR.p1(cfg, 1, folder, updates=n, log_every=1, checkpoints=True)
            torch.cuda.synchronize()
        elapsed = time.monotonic() - then
        data = [json.loads(x) for x in (folder / "log.jsonl").read_text().splitlines()]
        rows = [x for x in data if "grad_norm" in x]
        mon = next(x for x in data if "monitor" in x)
        eye_log = [json.loads(x) for x in (folder / "predictive_gaze.jsonl").read_text().splitlines()]
        trace = (folder / "predictive_gaze.bin").read_bytes()
        assert (
            len(rows) == n and len(eye_log) == n and mon["update"] == n and mon["monitor"]["windows"] == 2000
        )
        assert all(x["learned_fraction"] == 0 for x in eye_log)
        times = np.array([x["sec_per_update"] for x in rows])
        keys = [k for k in rows[0] if k not in ("steps", "sigma", "lr", "update", "peak_gib", "frames")]
        means = {k: np.mean([x[k] for x in rows[-32:]]) for k in keys}
        assert all(np.isfinite(list(means.values())))
        table = dict(
            label=tag,
            start=first,
            final=digest(net),
            eye=eye_log[-1],
            tape=hashlib.sha256(trace).hexdigest(),
            hardware=hw,
            total=elapsed,
            clock=measurements,
            times=times,
            check=mon,
            end=means,
            peak=torch.cuda.max_memory_allocated() / 2**30,
        )
        print(label, tag, elapsed, mon["monitor"]["g1"], table["peak"], flush=True)
        save(label, table)


if __name__ == "__main__":
    run(sys.argv[1])
