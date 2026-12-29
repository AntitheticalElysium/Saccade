"""Private CUDA operator for the staged moving-camera layout only."""

import ctypes as C
import hashlib
import functools
import os
import subprocess

import torch
from runtime import HERE, OUT
from warp import Args, supported, checked


@functools.lru_cache(maxsize=1)
def load():
    src = HERE / "sight.cu"
    code = hashlib.sha256(src.read_bytes()).hexdigest()[:24]
    label = OUT / ("sight-" + code + ".cubin")
    if not label.exists():
        subprocess.run(
            [
                "nvcc",
                "-O3",
                "--cubin",
                "-arch=sm_86",
                "-std=c++17",
                "--fmad=false",
                str(src),
                "-o",
                str(label),
            ],
            check=True,
        )
    lib = C.CDLL("libcuda.so.1")
    module = C.c_void_p()
    checked(lib.cuModuleLoad(C.byref(module), C.c_char_p(os.fsencode(label))))
    fwd, back = C.c_void_p(), C.c_void_p()
    checked(lib.cuModuleGetFunction(C.byref(fwd), module, b"candidate"))
    checked(lib.cuModuleGetFunction(C.byref(back), module, b"derivative"))
    lib.cuLaunchKernel.argtypes = [C.c_void_p] + [C.c_uint] * 7 + [C.c_void_p] * 3
    return lib, module, fwd, back


class Operator:
    def __init__(self, fwd_threads=128, back_threads=128, legacy=None):
        self.threads = (fwd_threads, back_threads)
        self.legacy = legacy
        self.count = [0, 0]

    def __getitem__(self, grid):
        n = grid[0]

        def call(*args, **kw):
            if (
                kw["TABLE"]
                or not supported(args, kw)
                or torch.cuda.get_device_capability(args[0].device) != (8, 6)
            ):
                assert self.legacy is not None
                return self.legacy[grid](*args, **kw)
            backward = kw["BACK"]
            lib, mod, fwd, back = load()
            fn = back if backward else fwd
            threads = self.threads[int(backward)]
            assert threads in (32, 64, 128, 256) and args[0].shape[0] == n
            data = (C.c_void_p * 25)(*(x.data_ptr() if x is not None else 0 for x in args))
            inp = Args(data, n, kw["TLEN"], kw["NEW"])
            params = (C.c_void_p * 1)(C.addressof(inp))
            stream = C.c_void_p(torch.cuda.current_stream(args[0].device).cuda_stream)
            checked(
                lib.cuLaunchKernel(
                    fn, (n * 32 + threads - 1) // threads, 1, 1, threads, 1, 1, 0, stream, params, None
                )
            )
            self.count[int(backward)] += 1

        return call
