"""Independent autodiff for the terminal rotary key. Both packed and regular batches."""

import torch
import json
from pathlib import Path
import ordered
from runtime import check


def run(n, dtype, pack, g=1):
    device = "cuda"
    H, D, W, T = 4, 64, 16, 128
    lengths = [17 + 9 * j for j in range(n)] if pack else [T] * n
    b, L = (1, sum(lengths)) if pack else (n, T)

    def x(*shape):
        return torch.randn(*shape, device=device, dtype=dtype)

    offsets = torch.tensor([0, *lengths], device=device, dtype=torch.int32).cumsum(0, dtype=torch.int32)
    last = offsets[1:].long() - 1
    up = x(n, H, D)
    a, k, bias = x(b, L, H, W), x(b, L, g, D), x(H, D).float()
    old = tuple(torch.randn_like(v) for v in (k, bias, a))
    values = [q.double().requires_grad_() for q in (k, bias, a)]
    keys, add, angle = values
    z = keys.flatten(0, 1)[last].repeat_interleave(H // g, 1) + add
    theta = torch.nn.functional.pad(angle.flatten(0, 1)[last], (0, D // 2 - W))
    pairs = z.unflatten(-1, (-1, 2))
    r, j = pairs.unbind(-1)
    output = torch.stack([r * theta.cos() - j * theta.sin(), r * theta.sin() + j * theta.cos()], -1).flatten(
        -2
    )
    exact = torch.autograd.grad((output * up.double()).sum(), values)
    answer = [p.double() + q for p, q in zip(old, exact)]

    def trial(fn):
        buf = [v.clone() for v in old]
        fn(up, a, k, bias, *buf, offsets if pack else None)
        return buf

    def error(actual):
        return [float((p.double() - q).norm() / q.norm()) for p, q in zip(actual, answer)]

    first = trial(ordered.apply)
    baseline = trial(ordered.ops.apply_dk_state_post)
    ref = error(first)
    result = dict(
        groups=g,
        packed=pack,
        lanes=n,
        dtype=str(dtype),
        error=ref,
        stock=error(baseline),
        repeat_new=all(torch.equal(v, w) for _ in range(12) for v, w in zip(first, trial(ordered.apply))),
        repeat_old=all(
            torch.equal(v, w)
            for _ in range(12)
            for v, w in zip(baseline, trial(ordered.ops.apply_dk_state_post))
        ),
    )
    print(result, flush=True)
    assert result["repeat_new"] and max(ref) < (0.005 if dtype == torch.bfloat16 else 0.000001)
    return result


if __name__ == "__main__":
    check()
    torch.manual_seed(1131)
    cases = [
        run(n, d, p, g)
        for n, p in ((4, False), (7, True))
        for d in (torch.bfloat16, torch.float32)
        for g in (1, 2)
    ]
    Path(__file__).with_name("terminal.json").write_text(json.dumps(cases, indent=1) + "\n")
