"""Offline compilation for Ampere sm_86. No CUDA context, no measurements of runtime."""

import os, tempfile, sys, subprocess, json, re
from pathlib import Path
import triton
from triton.compiler import ASTSource
from triton.backends.compiler import GPUTarget
from base import DIR, AS, MAZE, torch, WORLD

assert os.environ.get("CUDA_VISIBLE_DEVICES") == ""
target = GPUTarget("cuda", 86, 32)


def compile_one(fn, ptrs, static, warps=4, stages=2, dump=False, **options):
    assert not torch.cuda.is_initialized()
    ts = dict(zip(fn.arg_names[: len(ptrs)], ptrs, strict=True))
    kw = dict(zip(fn.arg_names[len(ptrs) :], static, strict=True))
    attrs = {(i,): [["tt.divisibility", 16]] for i, k in enumerate(ptrs) if k.startswith("*")}
    src = ASTSource(fn, signature=ts | dict.fromkeys(kw, "constexpr"), constexprs=kw, attrs=attrs)
    cu = triton.compile(src, target=target, options=dict(num_warps=warps, num_stages=stages, enable_fp_fusion=False) | options)
    with tempfile.TemporaryDirectory() as tmp:
        f = Path(tmp) / "compiled.cubin"
        f.write_bytes(cu.asm["cubin"])
        result = subprocess.check_output(["/opt/cuda/bin/cuobjdump", "-res-usage", str(f)], text=True)
    sizes = {k: int(n) for k, n in re.findall(r"([A-Z]+):(\d+)", result)}
    if dump:
        (DIR / "run" / (fn.__name__ + ".ptx")).write_text(cu.asm["ptx"])
    print(fn.__name__, warps, static, dict(reg=sizes.get("REG"), stack=sizes.get("STACK"), smem=cu.metadata.shared), flush=True)
    return dict(
        name=fn.__name__, signature=list(ts.values()), kw=kw, num_warps=warps, stages=stages, sizes=sizes, smem=cu.metadata.shared
    )


f, i, l, c, b, h = "*fp32", "*i32", "*i64", "*i8", "*bf16", "*fp16"


def geometry():
    import projection as m, rotating as a

    for v in [False, True]:
        yield compile_one(a._turn, [b, f, f, b, "i32"], [95, 4, 5, v, 8])
    yield compile_one(m._find, [f, f, l, l, l, l, l, l, i, c, i, "i32", "i32"], [81, 4, 0, 256])
    yield compile_one(m._pack, [c, i, l, i, i, "i32", "i32"], [81, 256])
    yield compile_one(m._terms, [f, f, f, f, i, i, l, f, i, f, "i32"], [81, 0, 128])


def recall():
    for block, warps in [(16, 4), (8, 2), (8, 4), (16, 2), (16, 8), (32, 8), (32, 4), (64, 8)]:
        for bk in [False, True]:
            par = [72, 64, 81 if MAZE else 62, 4, 64, 4, 128, 16, 16, 10 if MAZE else 3, 16 if MAZE else 8, not MAZE, bk, block]
            yield compile_one(AS._recall, [f] * 5 + [h] * 3 + [i] * 3 + [f] * 13 + [i], par, warps)
        yield compile_one(AS._sources, [f, f, f, f, i, f, f, f], [64, 81 if MAZE else 62, 4, 64, 4, 128, 16, 16, block], warps)


def pack():
    import packing

    yield compile_one(packing._write, [f, f, b, b, b, l, l, b, b, b, b, "i32"], [5120, 8])


def best():
    import visual_focus as v

    for hm in [True, False]:
        yield compile_one(
            v._winner, [f] * 5 + [h, h, i, i, i, f, f, i, f, f], [62 if hm else 81, 3 if hm else 10, 8 if hm else 16, hm, 16]
        )


def adjoint():
    import compact as s

    for dim, nw in [(32, 2), (32, 4), (64, 4), (64, 8), (128, 8)]:
        yield compile_one(s._adjoint, [b, b, b, b, f, f, b, b], [5120, dim, 64, 32], warps=nw)


def fold():
    import temporal as s

    for flag in [True, False]:
        yield compile_one(s._fold, [b, b, f, f, f, "i32"], [95, 4, 5, flag, 8])


def forming():
    import form

    for back in (False, True):
        for side in (0, 1):
            yield compile_one(form._normch, [f] * 5 + ["i32"], [324, side, back, 8])
        yield compile_one(form._coeff, [f, f, "*i1"] + [f] * 10 + ["i32"], [324, 10, 16, back, 8])


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        with tempfile.TemporaryDirectory(dir=DIR / "run") as tmp:
            os.environ["TRITON_CACHE_DIR"] = tmp
            if hasattr(triton, "knobs"):
                triton.knobs.cache.dir = tmp
            out = list(globals()[arg]())
            (DIR / f"{arg}_compile_{WORLD}.json").write_text(json.dumps(out, indent=1) + "\n")
    assert not torch.cuda.is_initialized()
