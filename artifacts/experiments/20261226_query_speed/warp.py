"""Optional CUDA mapping of one sighting list to a warp, for the pilot shapes.
Build locally with nvcc and load only the generated binary for this device.
Unsupported shapes and dtypes use the pilot implementation.
"""

import ctypes as C
import functools, os, subprocess
from base import DIR, torch
import hashlib


class Args(C.Structure):
    _fields_ = [("ptr", C.c_void_p * 25), ("total", C.c_int), ("length", C.c_int), ("steps", C.c_int)]


assert C.sizeof(Args) == 216


def checked(err):
    if err:
        raise RuntimeError(f"CUDA driver returned {err}")


def compile_module():
    path = DIR / "warp.cu"
    tag = hashlib.sha256(path.read_bytes()).hexdigest()[:16]
    out = DIR / "run" / ("query86_" + tag + ".cubin")
    if not out.exists():
        subprocess.run(
            ["nvcc", "-O3", "-std=c++17", "--fmad=false", "--cubin", "-arch=sm_86", "-Xptxas=-v", str(path), "-o", str(out)],
            check=True,
        )
    return out


@functools.lru_cache(None)
def load(device):
    assert torch.cuda.get_device_capability(device) == (8, 6)
    path = compile_module()
    lib = C.CDLL("libcuda.so.1")
    module = C.c_void_p()
    checked(lib.cuModuleLoad(C.byref(module), C.c_char_p(os.fsencode(path))))
    fns = {}
    for scene in ("grid", "camera"):
        for direction in ("read", "diff"):
            fn = C.c_void_p()
            name = direction + "_" + scene
            checked(lib.cuModuleGetFunction(C.byref(fn), module, name.encode()))
            fns[name] = fn
    lib.cuLaunchKernel.argtypes = [
        C.c_void_p,
        C.c_uint,
        C.c_uint,
        C.c_uint,
        C.c_uint,
        C.c_uint,
        C.c_uint,
        C.c_uint,
        C.c_void_p,
        C.POINTER(C.c_void_p),
        C.c_void_p,
    ]
    return lib, module, fns


def supported(tensors, a):
    if a["H"] != 4 or a["D"] != 16 or a["NT"] != 4 or a["NM"] != 16 or a["M"] != 128 or a["T"] != 64:
        return False
    if (a["TABLE"], a["NS"], a["PAIR"], a["WIDE"]) not in ((True, 62, 3, 8), (False, 81, 10, 16)):
        return False
    f, l, b = torch.float32, torch.int32, torch.float16
    return all(
        t is None or (t.is_cuda and t.dtype == d and t.is_contiguous())
        for t, d in zip(tensors, [f] * 5 + [b] * 3 + [l] * 3 + [f] * 13 + [l], strict=True)
    )


def execute(tensors, n, args, back, threads):
    dev = tensors[0].device
    stream = C.c_void_p(torch.cuda.current_stream(dev).cuda_stream)
    lib, module, fns = load(dev)
    name = ("diff_" if back else "read_") + ("grid" if args["TABLE"] else "camera")
    ps = (C.c_void_p * 25)(*[x.data_ptr() if x is not None else 0 for x in tensors])
    a = Args(ps, n, args["TLEN"], args["NEW"])
    p = (C.c_void_p * 1)(C.addressof(a))
    checked(lib.cuLaunchKernel(fns[name], (n * 32 + threads - 1) // threads, 1, 1, threads, 1, 1, 0, stream, p, None))


class Run:
    def __init__(self, legacy):
        self.legacy = legacy
        self.uses = [0, 0]
        self.other = 0

    def __getitem__(self, grid):
        def go(*args, **kw):
            if not supported(args, kw):
                self.other += 1
                return self.legacy[grid](*args, **kw)
            back = kw["BACK"]
            self.uses[int(back)] += 1
            t = int(os.environ.get("QS_THREADS", 128))
            assert t in (32, 64, 128, 256)
            return execute(args, grid[0], kw, back, t)

        return go
