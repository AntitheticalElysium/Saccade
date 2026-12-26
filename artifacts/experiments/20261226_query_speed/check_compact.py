"""Gradient and runtime references for the optional narrow adjoint."""

from base import torch, DIR
import torch.nn.functional as F
from check_local import rel
from gpu_checks import interval
from compact import Active
import os, sys, json


def problem(b, n, dev, dtype, regime):
    q = torch.randn(b, 64, 256, device=dev) / 3.0
    x = torch.randn(b, n + 1, 256, device=dev) / 4.0
    v = torch.randn_like(x)
    q[:, :, 244] = 1.0
    if regime in ("peaked", "mixed"):
        q[:, :, :243] *= 8.0
    if regime == "mixed":
        q[:, :, 245] = torch.linspace(-20, 36, 64, device=dev)
    x[:, :, 244] = 0.0
    x[:, :, 245:] = 0.0
    v[:, :, 212:] = 0.0
    if regime == "masked":
        x[:, :, 244] = -1e4
    x[:, 0] = 0
    x[:, 0, 245] = 1
    v[:, 0] = 0
    grad = torch.randn_like(q).to(dtype)
    return *(z.to(dtype).requires_grad_() for z in (q, x, v)), grad


def check(b, n, dtype, dev, regime):
    q, k, v, dy = problem(b, n, dev, dtype, regime)
    link = q.new_zeros(()).expand(b, n, 288).detach().requires_grad_()

    def call(ref):
        if ref:
            y = F.scaled_dot_product_attention(q[:, None], k[:, None], v[:, None], scale=1.0)[:, 0]
            dq, dk, dv = torch.autograd.grad(y, (q, k, v), dy)
            return y.detach(), dq, dk[:, 1:, :192], dv[:, 1:, 80:176]
        y = Active.apply(q, k.detach(), v.detach(), link)
        dq, ds = torch.autograd.grad(y, (q, link), dy)
        return y.detach(), dq, ds[:, :, :192], ds[:, :, 192:]

    exact = call(True)
    alt = call(False)
    scores = {s: rel(x, z) for x, z, s in zip(exact, alt, ("fwd", "dq", "dk", "dv"))}
    if dtype == torch.float32:
        assert all(v["rel"] < 1.0e-4 for v in scores.values() if v["max"] > 1.0e-6)
    if dev == "cuda":
        assert all(torch.isfinite(x).all() for x in alt)
        if b >= 32:
            scores["bench"] = {}
            for args in [(0, 0), (32, 2), (32, 4), (64, 4), (64, 8)]:
                os.environ["QS_E"], os.environ["QS_W"] = map(str, args)
                scores["bench"][str(args)] = interval(lambda: call(not args[0]), n=30, m=5)
    print(regime, b, n, dtype, {k: round(v["rel"], 7) for k, v in scores.items() if k != "bench"}, scores.get("bench", ""))
    return scores


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.manual_seed(1226)
    dev = sys.argv[1]
    cases = [
        (3, 256, dt, regime)
        for dt in ([torch.float32, torch.bfloat16] if dev == "cpu" else [torch.bfloat16])
        for regime in ("broad", "peaked", "mixed", "masked")
    ]
    if dev == "cuda":
        cases.append((64, 5120, torch.bfloat16, "mixed"))
    res = {str(case): check(*case[:3], dev, case[-1]) for case in cases}
    (DIR / ("compact_" + dev + ".json")).write_text(json.dumps(res, allow_nan=False, indent=1) + "\n")
