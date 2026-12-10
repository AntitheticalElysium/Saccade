import math
import torch
from saccade.model import M0
from scipy.signal import lfilter

torch.set_num_threads(2)
ck = torch.load(
    "artifacts/experiments/20261113_p1f6/run/ckpt_10.pt",
    map_location="cpu",
    weights_only=False,
    mmap=True,
)
m = M0(ck["cfg"]).belief.mixers[0]
n = 49
t = torch.Generator().manual_seed(527)
p = torch.randn(n, 81, generator=t) * 0.2
x = torch.zeros(1, n, m.core.nheads, m.core.headdim)
b, c = torch.zeros(1, n, m.core.d_state), torch.zeros(1, n, m.core.d_state)
b[:, :, 0] = c[:, :, 0] = 1
dt = torch.zeros(1, n, m.core.nheads)
init = m.initial(1).ssm
width = m.core.headdim
num_parts = -(-p.shape[-1] // width)
assert 2 * num_parts <= m.core.nheads
with torch.no_grad():
    expected = []
    for s, tau in enumerate((8, 32)):
        delta = 1 - math.exp(-1.0 / tau)
        for k in range(num_parts):
            h = s * num_parts + k
            values = p[:, k * width : (k + 1) * width]
            x[0, :, h, : values.shape[-1]] = values
            init[0, h, : values.shape[-1], 0] = values[0]
            m.core.dt_bias[h] = math.log(math.expm1(delta))
            m.core.A_log[h] = math.log((1 / tau) / delta)
            m.core.D[h] = 0
            v = values.numpy()
            expected.append(lfilter([delta], [1, delta - 1], v - v[:1], axis=0) + v[:1])
    out, _ = m._reference_ssm(x, b, c, dt, init, None)
    delta = []
    for h, ref in enumerate(expected):
        lhs = out[0, :, h, : ref.shape[-1]].double()
        rhs = torch.from_numpy(ref)
        assert torch.allclose(lhs, rhs, atol=2e-7, rtol=2e-5)
        delta.append(float((lhs - rhs).abs().max()))
    print(
        "actual shape",
        tuple(init.shape),
        "head width",
        width,
        "used heads",
        len(expected),
        "active feature channels",
        2 * p.shape[-1],
        "max abs",
        max(delta),
    )
