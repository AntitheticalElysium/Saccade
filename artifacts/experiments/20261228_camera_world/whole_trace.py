"""Record the device work for one dense, active step. Profiled times are not used as price quotes."""

from collections import defaultdict
import json
import sys
import torch
from pathlib import Path
from unittest.mock import patch
import end_check as E


def run(label, n, steps, kind):
    trace = torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CUDA],
        record_shapes=False,
        profile_memory=False,
        with_stack=False,
    )
    step = E.chronology_step

    def past(*args):
        if args[9] == n - 1:
            torch.cuda.synchronize()
            trace.start()
            result = step(*args)
            torch.cuda.synchronize()
            trace.stop()
            return result
        return step(*args)

    with patch.object(E, "chronology_step", past):
        E.run(label + "_work", steps, n, 4, kind)
    use = defaultdict(lambda: [0.0, 0])
    spans = []
    for event in trace.events():
        if event.device_type != torch.autograd.DeviceType.CUDA:
            continue
        row = use[event.name[:360]]
        row[0] += event.time_range.elapsed_us() / 1e3
        row[1] += 1
        spans.append([event.time_range.start, event.time_range.end])
    ordered = sorted(([k, *v] for k, v in use.items()), key=lambda q: -q[1])
    elapsed = active = 0.0
    for a, b in sorted(spans):
        active += max(0.0, b - max(a, elapsed))
        elapsed = max(elapsed, b)
    row = dict(
        script=label,
        steps=steps,
        n=n,
        method=kind,
        kernels=len(spans),
        active=active / 1.0e3,
        runtime=(elapsed - min(a for a, b in spans)) / 1e3,
        ranked=ordered,
    )
    print(row["runtime"], row["active"], row["kernels"])
    for f, t, m in ordered[:30]:
        print(f[:52], round(t, 1), m)
    Path(__file__).with_name(label + ".json").write_text(json.dumps(row, indent=1) + "\n")


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4])
