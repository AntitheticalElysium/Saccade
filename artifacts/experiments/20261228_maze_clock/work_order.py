"""Schedule the same independent questions by list size.
No sorting of the candidate *within* any softmax. The same order can be reused by every read.
"""

import hashlib
import ctypes as C
import functools
import subprocess
import os
from unittest.mock import patch
import contextlib
import torch
from runtime import AS, HERE, OUT
from warp import supported, checked
from sight import Operator as Current


class Order(C.Structure):
    _fields_ = [
        ("ptr", C.c_void_p * 25),
        ("total", C.c_int),
        ("length", C.c_int),
        ("steps", C.c_int),
        ("ranking", C.c_void_p),
    ]


@functools.lru_cache(maxsize=1)
def load():
    source = (HERE / "sight.cu").read_text()
    assert source.count("if(i>=p.total)return;") == 1
    source = source.replace("if(i>=p.total)return;", "if(i>=p.total)return; i=p.ranking[i];")
    source = source.replace("int total,length,steps;", "int total,length,steps;const int* ranking;")
    digest = hashlib.sha256(source.encode()).hexdigest()[:20]
    raw = OUT / ("ordered-" + digest + ".cu")
    target = raw.with_suffix(".cubin")
    if not target.exists():
        raw.write_text(source)
        subprocess.run(
            [
                "nvcc",
                "-std=c++17",
                "-O3",
                "--cubin",
                "--fmad=false",
                "-arch=sm_86",
                str(raw),
                "-o",
                str(target),
            ],
            check=True,
        )
    lib = C.CDLL("libcuda.so.1")
    mod = C.c_void_p()
    checked(lib.cuModuleLoad(C.byref(mod), C.c_char_p(os.fsencode(target))))
    fwd, rev = C.c_void_p(), C.c_void_p()
    checked(lib.cuModuleGetFunction(C.byref(fwd), mod, b"candidate"))
    checked(lib.cuModuleGetFunction(C.byref(rev), mod, b"derivative"))
    lib.cuLaunchKernel.argtypes = [C.c_void_p] + [C.c_uint] * 7 + [C.c_void_p] * 3
    return lib, mod, fwd, rev


class Schedule:
    def __init__(self, style, threads=64, fallback=None):
        self.style = style
        self.threads = threads
        self.backup = fallback
        self.last = None

    def arrange(self, x):
        if (
            self.last is not None
            and self.last.data_ptr() == x.data_ptr()
            and x.shape == self.last.shape
            and not x.is_inference()
            and self.revision == x._version
        ):
            return self.order
        k = x[:, 1]
        if self.style == "bucket":
            k = torch.floor(torch.log2(1 + k.float())).int()
        elif self.style == "heavy":
            k = (k >= 384).int()
        elif self.style == "local":
            k = (torch.arange(len(k), device=k.device, dtype=torch.int32) // 2048) * 65536 + k
        elif self.style == "tiled":
            n = len(k)
            padded = torch.nn.functional.pad(k, (0, (-n) % 16))
            k = padded.view(-1, 16).amax(1)
        elif self.style != "global":
            raise ValueError(self.style)
        self.last = x.detach()
        self.revision = -1 if x.is_inference() else x._version
        result = k.argsort(descending=True, stable=True).int()
        if self.style == "tiled":
            # The staged shapes are multiples of 16, except for partial tails.
            assert n % 16 == 0
            result = (result[:, None] * 16 + torch.arange(16, device=k.device, dtype=torch.int32)).reshape(-1)
        self.order = result
        return result

    def __getitem__(self, grid):
        def dispatch(*args, **kw):
            n = grid[0]
            if (
                kw["TABLE"]
                or not supported(args, kw)
                or torch.cuda.get_device_capability(args[0].device) != (8, 6)
                or (self.style == "tiled" and n % 16)
            ):
                assert self.backup is not None
                return self.backup[grid](*args, **kw)
            lib, module, fwd, back = load()
            data = (C.c_void_p * 25)(*(v.data_ptr() if v is not None else 0 for v in args))
            ranking = self.arrange(args[10])
            assert ranking.shape == (n,) and ranking.is_contiguous()
            inp = Order(data, n, kw["TLEN"], kw["NEW"], ranking.data_ptr())
            params = (C.c_void_p * 1)(C.addressof(inp))
            stream = C.c_void_p(torch.cuda.current_stream(args[0].device).cuda_stream)
            fn = back if kw["BACK"] else fwd
            t = self.threads
            checked(lib.cuLaunchKernel(fn, (n * 32 + t - 1) // t, 1, 1, t, 1, 1, 0, stream, params, None))

        return dispatch


@contextlib.contextmanager
def active(style="global"):
    if style is None:
        yield
        return
    with patch.object(AS, "_recall", Schedule(style, fallback=AS._recall)):
        yield


if __name__ == "__main__":
    import sys
    import address_time

    kinds = [("unsorted", Current(64, 64))] + [
        (s, Schedule(s)) for s in ("global", "heavy", "bucket", "local", "tiled")
    ]
    address_time.run(sys.argv[1], kinds)
