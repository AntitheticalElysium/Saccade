"""Trace a single warmed training update, CUDA activity only. Never use its wall time."""

import collections
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

from runtime import D, TR, install, FAST, torch, phase, optimized, serve, check, save


def collect(n, kind, arm):
    check()
    torch.cuda.set_per_process_memory_fraction(0.86)
    cfg, width, active = phase(kind)
    raw = D.Streams.next
    trace = torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CUDA],
        record_shapes=False,
        profile_memory=False,
        with_stack=False,
    )
    count = 0

    def before(st, *args):
        nonlocal count
        count += 1
        if count == n:
            torch.cuda.synchronize()
            trace.start()
        return raw(st, *args)

    with (
        tempfile.TemporaryDirectory(prefix="ap16-profile-") as out,
        install(FAST),
        optimized(arm),
        serve(active),
        patch.object(D.Streams, "next", before),
    ):
        TR.p1(cfg, 1, Path(out), updates=n, log_every=4, steps=width, checkpoints=False)
        torch.cuda.synchronize()
        trace.stop()
    assert count == n
    items = collections.defaultdict(lambda: [0.0, 0])
    times = []
    for e in trace.events():
        if e.device_type == torch.autograd.DeviceType.CUDA:
            row = items[e.name[:440]]
            row[0] += e.time_range.elapsed_us() / 1000
            row[1] += 1
            times.append([e.time_range.start, e.time_range.end])
    last, active = 0.0, 0.0
    for a, b in sorted(times):
        active += max(0.0, b - max(last, a))
        last = max(last, b)
    ranked = sorted([[k, *v] for k, v in items.items()], key=lambda row: -row[1])
    result = dict(
        arm=arm,
        n=n,
        stage=kind,
        count=len(times),
        busy_ms=active / 1000,
        range_ms=(last - min(a for a, b in times)) / 1000,
        kernels=ranked,
    )
    return result


if __name__ == "__main__":
    logs = collect(int(sys.argv[2]), sys.argv[3], sys.argv[4])
    save(sys.argv[1], logs)
    print("times", logs["count"], logs["busy_ms"], logs["range_ms"])
    for k, v, c in logs["kernels"][:10]:
        print(round(v, 1), c, k[:85])
