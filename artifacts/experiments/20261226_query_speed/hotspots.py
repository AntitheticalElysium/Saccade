"""Attribute CUDA time on a single warm private update. Do not use this for wall time."""

from base import torch, DIR
from torch.profiler import profile, ProfilerActivity
from unittest.mock import patch
import timing
import collections, json


class Capture(timing.Trial):
    def begin(self, S, u):
        self.watched = len(self.rows) == self.args.n - 1
        if self.watched:
            torch.cuda.synchronize()
            self.prof = profile(activities=[ProfilerActivity.CUDA], record_shapes=False, profile_memory=False, with_stack=False)
            self.prof.start()
        return super().begin(S, u)

    def finish(self, *args):
        super().finish(*args)
        if self.watched:
            self.prof.stop()
            items = collections.defaultdict(lambda: [0, 0])
            times = []
            for q in self.prof.events():
                if q.device_type != torch.autograd.DeviceType.CUDA:
                    continue
                z = items[q.name[:380]]
                z[0] += q.time_range.elapsed_us()
                z[1] += 1
                times.append((q.time_range.start, q.time_range.end))
            occupied = 0
            prev = 0
            for start, stop in sorted(times):
                occupied += max(0, stop - max(start, prev))
                prev = max(stop, prev)
            entries = sorted([(name, round(tm / 1000, 3), count) for name, (tm, count) in items.items()], key=lambda x: -x[1])
            total = round(sum(t for n, t, c in entries), 3)
            print("traces", len(times), "active ms", round(occupied / 1000, 2), "sum", total, "step", self.rows[-1]["seconds"])
            for name, tm, count in entries[:17]:
                print(f"{tm:.2f}ms {count}x", name[:115])
            (DIR / (self.args.out + "_trace.json")).write_text(
                json.dumps(dict(view=self.mode, kernels=entries, sum_ms=total, device_ms=occupied / 1000), indent=1) + "\n"
            )


if __name__ == "__main__":
    with patch.object(timing, "Trial", Capture):
        timing.main()
