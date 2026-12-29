"""Price full updates over complete histories. Profiles use nested events and are excluded from acceptance clocks."""

import argparse
import contextlib
import hashlib
import time
import threading
import subprocess
import os
import tempfile
import json
import resource
from pathlib import Path
from unittest.mock import patch
from collections import defaultdict
from runtime import (
    M,
    TR,
    AS,
    FAST,
    torch,
    np,
    check,
    save,
    phase,
    serve,
    install,
    optimized,
    OUT,
)


def device():
    return subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=temperature.gpu,power.draw,clocks.sm,clocks.mem,memory.free",
            "--format=csv,noheader",
        ],
        text=True,
    ).strip()


@contextlib.contextmanager
def telemetry(active):
    if not active:
        yield []
        return
    start = time.monotonic()
    log = []
    keys = [
        "temperature.gpu",
        "power.draw",
        "clocks.sm",
        "clocks.mem",
        "memory.free",
        "utilization.gpu",
        "utilization.memory",
        "clocks_event_reasons.active",
    ]
    stop = threading.Event()

    def record():
        while not stop.wait(2.5):
            try:
                cmd = [
                    "nvidia-smi",
                    "-i",
                    "0",
                    "--query-gpu=" + ",".join(keys),
                    "--format=csv,noheader,nounits",
                ]
                values = subprocess.check_output(cmd, text=True, timeout=4).strip().split(", ")
                log.append({"time": time.monotonic() - start, **dict(zip(keys, values, strict=True))})
            except (ValueError, subprocess.SubprocessError) as exc:
                log.append({"warning": str(exc)})

    reader = threading.Thread(target=record, daemon=True)
    reader.start()
    try:
        yield log
    finally:
        stop.set()
        reader.join()


class Trace:
    def __init__(self, enabled):
        self.enabled = enabled
        self.reset()

    def reset(self):
        self.stack = []
        self.pairs = []

    def pair(self, name):
        torch.cuda.current_stream()
        start = torch.cuda.Event(enable_timing=True)
        start.record()
        self.stack.append((name, start))

    def end(self):
        x = torch.cuda.Event(enable_timing=True)
        x.record()
        path = "/".join(z[0] for z in self.stack)
        self.pairs.append((path, self.stack.pop()[1], x))

    def tap(self, fn, label):
        def active(*a, **kw):
            if torch.cuda.is_current_stream_capturing():
                return fn(*a, **kw)
            self.pair(label)
            try:
                return fn(*a, **kw)
            finally:
                self.end()

        return active

    def finish(self):
        torch.cuda.synchronize()
        result = defaultdict(float)
        for k, a, b in self.pairs:
            result[k] += a.elapsed_time(b)
        self.reset()
        return dict(result)

    @contextlib.contextmanager
    def profile(self):
        if not self.enabled:
            yield
            return
        import inspect

        entries = [
            (TR, "p1_losses", "loss"),
            (TR.D.Streams, "next", "data"),
            (TR.Controller, "prepare", "plan"),
            (TR.Controller, "learn", "teach"),
            (torch.Tensor, "backward", "backward"),
            (getattr(torch.optim.AdamW, "func", torch.optim.AdamW), "step", "adam"),
            (M.PlaceStore, "candidates", "pairs"),
            (M.PlaceStore, "rekey", "rekey"),
            (M.PlaceMemory, "run", "store"),
            (M.PlaceMemory, "read", "read"),
            (M.PlaceMemory, "ask", "ask"),
            (M.PlaceMemory, "hear", "hear"),
            (M.Recollection, "past", "past"),
            (M.Recollection, "ask", "question"),
            (M.Belief, "forward", "mind"),
            (M.Denoiser, "forward", "den"),
            (M.Block, "forward", "block"),
            (M.Block, "dense_time", "time"),
            (AS.Recall, "forward", "fetch"),
            (AS.Recall, "backward", "transpose"),
            (M.Record, "scan", "scan"),
            (M.Perception, "forward", "sense"),
            (AS.Fields, "thing", "key"),
            (AS.Fields, "publish", "stats"),
            (M.FunctionalMamba3, "forward", "mix"),
            (M.Outcome, "features", "result"),
            (M.Denoiser, "_places", "poses"),
            (torch.nn.utils, "clip_grad_norm_", "clip"),
        ]
        with contextlib.ExitStack() as s:
            for obj, fn, label in entries:
                hook = self.tap(getattr(obj, fn), label)
                if isinstance(inspect.getattr_static(obj, fn), staticmethod):
                    hook = staticmethod(hook)
                s.enter_context(patch.object(obj, fn, hook))
            yield


def time_arm(cfg, a, arm, n, length, force):
    durations = []
    traces = []
    fix = []
    t0 = time.monotonic()
    g = torch.cuda
    with (
        tempfile.TemporaryDirectory(dir=OUT, prefix="ap16-clock-") as tmp,
        install(FAST),
        optimized(arm),
        serve(force),
    ):
        actor = TR.Controller.prepare

        def looks(self, chunk, *aa):
            actor(self, chunk, *aa)
            fix.append(hashlib.sha256(chunk["fixation"].tobytes()).hexdigest()[:16])

        with patch.object(TR.Controller, "prepare", looks):
            logger = Trace(a.profile)
            last_update = [0.0]
            # Avoid counting graph capture in profiled calls. The wrapper surrounds the
            # logger's own data read so that a stage closes before the next one starts.
            with logger.profile():
                first = TR.D.Streams.next

                def wall(self, *x, **kw):
                    if last_update[0]:
                        traces.append(logger.finish())
                        durations.append(time.monotonic() - last_update[0])
                    last_update[0] = time.monotonic()
                    return first(self, *x, **kw)

                with patch.object(TR.D.Streams, "next", wall):
                    g.reset_peak_memory_stats()
                    with open(OUT / f"{a.name}.log", "a") as log, contextlib.redirect_stdout(log):
                        start = time.monotonic()
                        mm = TR.p1(
                            cfg,
                            a.seed,
                            Path(tmp),
                            updates=n,
                            log_every=1,
                            steps=None if a.actual and length == 64 else length,
                            checkpoints=False,
                        )
                    traces.append(logger.finish())
                    durations.append(time.monotonic() - last_update[0])
                    total = time.monotonic() - start
            logs = [json.loads(t) for t in (Path(tmp) / "log.jsonl").read_text().splitlines()]
            gaze = [json.loads(t) for t in (Path(tmp) / "predictive_gaze.jsonl").read_text().splitlines()]
            assert len(durations) == len(logs) == len(gaze) == len(fix) == n
            assert np.allclose([x["learned_fraction"] for x in gaze[a.warm :]], 0.8 if force else 0)
            assert all(np.isfinite(value) for x in logs for value in x.values() if isinstance(value, float))
            c = sum(x["chunk_frames"] for x in gaze)
            assert c == length * 16 * n
            peak = g.max_memory_allocated() / 2**30
            reserve = g.max_memory_reserved() / 2**30
            del mm
        timing = np.asarray(durations[a.warm :])
        result = dict(
            arm=arm,
            n=n,
            seconds=durations,
            logged=[x["sec_per_update"] for x in logs],
            g1=[x["g1"] for x in logs],
            norm=[x["grad_norm"] for x in logs],
            fix=fix,
            mean=timing.mean(),
            median=np.median(timing),
            stdev=timing.std(),
            peak=peak,
            reserve=reserve,
            labels=gaze[-1].get("labelled"),
            elapsed=total,
            load=total - sum(durations),
            rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20,
        )
        if a.profile:
            cost = defaultdict(float)
            for row in traces[a.warm :]:
                for k, v in row.items():
                    cost[k] += v / len(timing)
            result["ms"] = dict(sorted(cost.items(), key=lambda p: -p[1]))
            result["detail"] = traces[a.warm :]
        print(
            a.stage,
            arm,
            "seconds",
            round(timing.mean(), 4),
            "median",
            round(float(np.median(timing)), 4),
            "peak",
            round(peak, 3),
            "elapsed",
            round(time.monotonic() - t0, 1),
            flush=True,
        )
        return result


def main(a):
    meta = check()
    if a.check:
        return
    assert os.environ.get("MAMBA_DETERMINISTIC") == "1"
    torch.cuda.set_per_process_memory_fraction(0.868)
    info = dict(settings=vars(a), sources=meta, fast=FAST, torch=torch.__version__, runs=[])
    for tag in a.arm:
        cfg, length, force = phase(a.stage)
        n = a.warm + a.count
        prior = device()
        with telemetry(a.telemetry) as log:
            result = time_arm(cfg, a, tag, n, length, force)
        result["telemetry"] = log
        result.update(before=prior, after=device())
        info["runs"].append(result)
        save(a.name, info)
        if a.profile:
            print(list(result["ms"].items())[:24])
        import gc

        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("stage")
    p.add_argument("arm", nargs="+")
    p.add_argument(
        "--actual", action="store_true", help="Use the full-run 1265-row allocation even at 64 steps."
    )
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--warm", type=int, default=8)
    p.add_argument("--count", type=int, default=8)
    p.add_argument("--profile", action="store_true")
    p.add_argument("--telemetry", action="store_true")
    p.add_argument("--check", action="store_true")
    main(p.parse_args())
