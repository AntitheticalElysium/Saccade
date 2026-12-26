"""Largest materialized tensor movements in a single warm update, grouped by shapes and caller.

Allocation counts, not a wall clock. Does not count arbitrary fused kernels.
"""

from base import torch, DIR
from torch.utils._python_dispatch import TorchDispatchMode
from unittest.mock import patch
import timing, sys, json, collections


class Traffic(TorchDispatchMode):
    def __init__(self):
        self.events = collections.defaultdict(lambda: [0, 0])

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        if not torch.is_tensor(out) or not out.is_cuda or out.numel() < 500000:
            return out
        tag = func.__name__.split(".")[0]
        if tag not in (
            "_to_copy",
            "clone",
            "copy_",
            "cat",
            "zeros",
            "zeros_like",
            "fill_",
            "add",
            "add_",
            "sub",
            "mul",
            "mul_",
            "index",
            "index_select",
            "index_add_",
            "slice_backward",
            "select_backward",
            "sum",
            "stack",
            "scatter",
            "gather",
            "repeat",
            "repeat_interleave",
            "masked_fill_",
            "contiguous",
            "to",
            "where",
            "zero_",
        ):
            return out
        who = []
        u = sys._getframe(1)
        while u and len(who) < 3:
            path = u.f_code.co_filename
            if ("/202612" in path or path.startswith("<")) and "<frozen" not in path:
                leaf = path.rsplit("/", 1)[-1]
                who.append(f"{leaf}:{u.f_lineno}.{u.f_code.co_name}")
            u = u.f_back
        group = tag, str(out.dtype)[6:], str(tuple(out.shape)), ">".join(who)
        s = self.events[group]
        s[0] += out.numel() * out.element_size()
        s[1] += 1
        return out


class Trial(timing.Trial):
    def begin(self, S, u):
        self.selected = len(self.rows) == self.args.n - 1
        if self.selected:
            self.traffic = Traffic()
            self.traffic.__enter__()
        return super().begin(S, u)

    def finish(self, *a):
        if self.selected:
            self.traffic.__exit__(None, None, None)
            data = sorted([(round(bytes / 2**20, 1), n, *k) for k, (bytes, n) in self.traffic.events.items()], reverse=True)
            print("aggregate writes MiB", sum(d[0] for d in data))
            for q in data[:22]:
                print(*q)
            (DIR / (self.args.out + "_writes.json")).write_text(json.dumps(data, indent=1) + "\n")
        super().finish(*a)


if __name__ == "__main__":
    with patch.object(timing, "Trial", Trial):
        timing.main()
