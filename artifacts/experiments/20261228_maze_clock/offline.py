"""GPU-free syntax and resource checks for this laptop's Ampere target."""

from triton.compiler import ASTSource
from triton.backends.compiler import GPUTarget
import triton
import panel
import heads
import sweep
import frame
import evidence_kernel


def make(f, desc, values, warps=4, stages=2):
    assert len(f.arg_names) == len(desc) + len(values), (f.arg_names, desc, values)
    conv = {"f": "*fp32", "b": "*bf16", "m": "*i8", "t": "i32", "s": "*i32"}
    sig = dict(zip(f.arg_names, [conv[k] for k in desc] + ["constexpr"] * len(values)))
    attrs = {(i,): [["tt.divisibility", 16]] for i, k in enumerate(desc) if k != "t"}
    src = ASTSource(f, sig, dict(zip(f.arg_names[len(desc) :], values)), attrs=attrs)
    kernel = triton.compile(
        src,
        target=GPUTarget("cuda", 86, 32),
        options=dict(num_warps=warps, num_stages=stages, enable_fp_fusion=False),
    )
    print(f.__name__, values, "shared", kernel.metadata.shared, "bytes", len(kernel.asm["cubin"]))


if __name__ == "__main__":
    for b in (False, True):
        make(
            heads._joint,
            "bffffbbbbbbbft",
            [95, 32, b, 86 * 256, 64, 256, 9 * 256, 64, 256, 95 * 256, 64, 256],
        )
        make(panel._ahead, "bbffffbfbft", [95, 32, b])
        make(panel._time, "bbbmbfbbft", [95, 64, 64, b])
    make(panel._backwards, "bbbmfbffffbt", [95, 32, 64])
    for width in (2, 8):
        for backward in (False, True):
            make(sweep._walk, "ffffmfffffft", [width, backward], 1, 1)
    for active, age in [(False, False), (True, False), (True, True)]:
        make(evidence_kernel._weight, "ffffmffffffffff" + "t", [2048, 2048, active, True, age])
    for back in (False, True):
        make(frame._project, "bffffbbft", [95, 32, back])
    for mode in (0, 1, 2):
        make(frame._frame, "bbfbb", [95, 64 if not mode else 32, mode])
