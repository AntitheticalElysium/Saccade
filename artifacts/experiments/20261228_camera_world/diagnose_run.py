"""Replay a single optimizer step from an unmodified private recovery file.
Compare raw adjoints, not just the final rounded loss or clipped norm."""

from pathlib import Path
import json
from unittest.mock import patch
import shutil
import sys
import tempfile
import torch
import time
import numpy as np
import scaled_live as G
import continuity as C
import end_check as E

HERE = Path(__file__).resolve().parent
LAB = HERE / "run"
ORIGINAL = LAB / "restart-rapid"


def replay(name, mode="normal"):
    import os

    C.check()
    torch.cuda.set_per_process_memory_fraction(0.868)
    kernels = C.TR.pin_kernels()
    contract = dict(sources=C.sources(), flavor="rapid", kernels=kernels, capture=E.Live.__module__)
    if mode == "conv":
        torch.backends.cudnn.deterministic = True
    if mode in ("det", "both"):
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.deterministic = True
    with tempfile.TemporaryDirectory(dir=LAB) as temp:
        temp = Path(temp)
        net, cfg, book, streams, eye, opt = E.init(temp, 1, True)
        eye._phase = "full"
        expected = json.loads((ORIGINAL / "start.json").read_text())
        for f in ("predictive_gaze.bin", "predictive_gaze.jsonl"):
            shutil.copyfile(ORIGINAL / f, temp / f)
        state = C.restore(ORIGINAL / "latest.pt", net, cfg, book, streams, eye, opt, contract)
        original = C.snapshot(net, cfg, book, streams, eye, opt, state, contract)
        assert C.digest(original) == expected["groups"]
        del original
        old = torch.nn.utils.clip_grad_norm_
        grads = {}

        def extract(*args, **kwargs):
            for k, v in net.named_parameters():
                if v.grad is not None and k not in grads:
                    grads[k] = v.grad.detach().cpu().clone()
            return old(*args, **kwargs)

        with C.accelerated("rapid"), patch.object(torch.nn.utils, "clip_grad_norm_", extract):
            live = E.Live(net, True)
            raw = streams.next(256)
            then = time.monotonic()
            result = E.chronology_step(
                net, book, eye, opt, cfg, streams, live, raw, 256, state["update"], "rapid", state["frames"]
            )
            print(name, result, "time", time.monotonic() - then, flush=True)
        end = C.snapshot(net, cfg, book, streams, eye, opt, state, contract)
        torch.save(
            dict(grads=grads, digest=C.digest(end), eye=C.fingerprint(eye.trace.read_bytes()), result=result),
            LAB / (name + ".pt"),
        )


def compare(a, b):
    p, q = [torch.load(LAB / (k + ".pt"), weights_only=False, map_location="cpu") for k in (a, b)]
    assert set(p["grads"]) == set(q["grads"])
    changed = []
    for name, x in p["grads"].items():
        y = q["grads"][name]
        if not torch.equal(x, y):
            d = x.float() - y.float()
            changed.append(
                [
                    name,
                    d.norm().item(),
                    x.float().norm().item(),
                    d.abs().max().item(),
                    int(torch.count_nonzero(d)),
                ]
            )
    changed.sort(key=lambda z: -z[1])
    details = dict(
        labels=[a, b],
        a=p["result"],
        b=q["result"],
        hashes=C.check_group(p["digest"], q["digest"]),
        trace=p["eye"] == q["eye"],
        params=len(p["grads"]),
        gradients=changed,
    )
    print("different", len(changed), details["hashes"], details["trace"])
    for k in changed[:12]:
        print(k)
    (HERE / (a + "-" + b + ".json")).write_text(json.dumps(details, indent=1, allow_nan=False) + "\n")


if __name__ == "__main__":
    if sys.argv[1] == "compare":
        compare(*sys.argv[2:])
    else:
        import runpy

        args = sys.argv[1:]

        def probe(*_):
            assert E.Live.__module__ == "__main__"
            import ordered
            import contextlib

            if args[-1] == "stable":
                import stable

                with stable.use():
                    replay(*args)
                return
            with ordered.enable() if args[-1] in ("order", "both", "conv") else contextlib.nullcontext():
                replay(*args)
            if args[-1] in ("order", "both", "conv"):
                assert ordered.calls

        path = HERE / "scaled_live.py"
        with (
            patch.object(C, "exercise", probe),
            patch.object(sys, "argv", [str(path), "replay", "resume", "rapid"]),
        ):
            runpy.run_path(str(path), run_name="__main__")
