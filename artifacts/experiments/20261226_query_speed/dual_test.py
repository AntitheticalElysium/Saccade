"""Two downstream consumers and repeated observations, including edge positions."""

from base import M, torch, DIR
import temporal
import rotating
import torch.nn.functional as F
import sys, json
from check_local import rel


def turn(b, t, h, n, w, cam, dev):
    key = torch.randn(b, t, n, h, 64, device=dev).transpose(2, 3).requires_grad_()
    own = torch.randn(b, t, n, 32, device=dev) if cam else None
    old = torch.randn(b, t, w, n, 32, device=dev) if cam else None

    def dense():
        pad = F.pad(key.transpose(1, 2), (0, 0, 0, 0, w, 0))
        if cam:
            prev = pad.unfold(2, w, 1)[:, :, :t].movedim(-1, 3)
            kw = torch.cat([M.rope(prev, old[:, None]).flatten(3, 4), M.rope(key, own.unsqueeze(-3)).transpose(1, 2)], 3).flatten(
                0, 1
            )
        else:
            kw = pad.unfold(2, w + 1, 1).movedim(-1, 3).flatten(3, 4).flatten(0, 1)
        return kw.bfloat16(), kw.bfloat16()

    val = dense()
    ref = torch.randn_like(val[0]), torch.randn_like(val[1])
    if temporal.STRIDED:
        ref = tuple(q.transpose(1, 2).contiguous().transpose(1, 2) for q in ref)
    base = torch.autograd.grad(val, key, ref)[0]
    pair = temporal.Pair.apply(key, w, own, old)
    # Triton's interpreter truncates implicit float-to-bfloat16 stores.
    # Use the checked fp32 output plus an explicit round only for this emulator.
    if cam and dev == "cpu":
        assert torch.equal(rotating.CameraKeys.apply(key, own, old).bfloat16(), val[0])
    else:
        assert all(torch.equal(x, y) for x, y in zip(pair, val))
    new = torch.autograd.grad(pair, key, ref)[0]
    info = rel(base, new)
    print("camera" if cam else "grid", t, n, info)
    torch.testing.assert_close(new, base, atol=3e-6, rtol=1e-6)
    return info


def compare(dev):
    torch.manual_seed(1226)
    out = {}
    for cam in [False, True]:
        for trial in [(2, 3, 2, 9, 4), (1, 7, 1, 8, 4)] if dev == "cpu" else [(3, 11, 2, 95, 4), (2, 72, 4, 95, 4)]:
            out[f"{cam}_{trial}"] = turn(*trial, cam, dev)
    (DIR / ("dual_" + dev + ("_stride" if temporal.STRIDED else "") + ".json")).write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    if "stride" in sys.argv:
        temporal.STRIDED = True
    compare(sys.argv[1])
