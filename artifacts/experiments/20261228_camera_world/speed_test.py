"""Compare scoped camera graphs inside multiple publications of real AP1.6.
No snapshot from this experiment can serve as a training checkpoint.
"""

import contextlib
import copy
import sys
import gc
import json
from pathlib import Path
from unittest.mock import patch
import torch
import exercise_time as A
from runtime import TR, check
import replay
import keep
import bundle
import pool
from local import Camera


def relative(x, y):
    return [float((x - y).norm() / y.norm().clamp(min=1.0e-12)), float((x - y).abs().max())]


def read(m):
    parts = []
    scene = []
    for key, p in m.named_parameters():
        v = torch.zeros(p.numel()) if p.grad is None else p.grad.detach().cpu().float().flatten()
        parts.append(v)
        if key.startswith("sensor."):
            scene.append(v)
    return torch.cat(parts), torch.cat(scene)


def run(label):
    check()
    TR.pin_kernels()
    torch.cuda.set_per_process_memory_fraction(0.868)
    rows = []
    for n, t in ((2, 256), (8, 64)):
        gc.collect()
        torch.cuda.empty_cache()
        model, cfg, opt, state, s = A.build("cuda", n, cap=560)
        with A.context("cuda"):
            for j in range(2):
                A.step(model, cfg, opt, state, s.next(64), j, chronology=True)
            data = s.next(t)
            init = copy.deepcopy(model.state_dict())
            # No further motion of weights during the fixed parameter contrast.
            for part in opt.param_groups:
                part["lr"] = 0.0
            ref = {}
            for mode in (
                ("reference", "bundle", "keep", "end")
                if "extra" in label
                else ("reference", "pool", "end")
                if "pool" in label
                else ("reference", "replay", "verify", "share", "end")
            ):
                model.load_state_dict(init)
                torch.cuda.reset_peak_memory_stats()
                with contextlib.ExitStack() as stack:
                    if mode == "bundle":
                        stack.enter_context(bundle.use())
                    if mode == "keep":
                        stack.enter_context(keep.projections())
                    if mode == "pool":
                        stack.enter_context(pool.shared())
                        stack.enter_context(replay.use(shared=True))
                    if mode in ("replay", "share"):
                        stack.enter_context(replay.use(shared=mode == "share"))
                    if mode == "verify":
                        stack.enter_context(
                            patch.object(Camera, "compare", replay.share(replay.contiguous_slices(), True))
                        )
                    now = copy.deepcopy(state)
                    obs, out = A.step(
                        model, cfg, opt, now, data, 3, chronology=True, take=True, bootstrap=True
                    )
                    out["aggregate"], out["camera"] = read(model)
                    out["objective"] = torch.tensor([obs["loss"]])
                    out["stored"] = now["store"].point[:, : now["store"].t].cpu()
                    if mode == "reference":
                        ref = out
                    err = {k: relative(q, ref[k]) for k, q in out.items()}
                    row = dict(
                        n=n, t=t, variant=mode, errors=err, peak=torch.cuda.max_memory_allocated() / 2**30
                    )
                    row["passed"] = (
                        max(err[k][0] for k in ("pre", "x", "stored", "picture", "objective")) < 0.005
                        and max(err[k][0] for k in ("camera", "aggregate")) < 0.03
                    )
                    rows.append(row)
                    print(
                        n,
                        t,
                        mode,
                        row["passed"],
                        {
                            k: round(q[0], 6)
                            for k, q in err.items()
                            if k in ("x", "pre", "picture", "camera", "aggregate")
                        },
                        round(row["peak"], 3),
                        flush=True,
                    )
                    (Path(__file__).parent / (label + ".json")).write_text(
                        json.dumps(rows, indent=1, allow_nan=False) + "\n"
                    )
                    del now, out
                gc.collect()
        del state, init, model, opt, ref
    assert all(r["passed"] for r in rows)


if __name__ == "__main__":
    run(sys.argv[1])
