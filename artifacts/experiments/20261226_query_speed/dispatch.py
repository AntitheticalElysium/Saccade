"""Identify the actual kernels on the two sides of the row-count boundary."""

import torch, json
from torch.profiler import profile, ProfilerActivity
from base import DIR
import torch.nn.functional as F

torch.manual_seed(1226)
q, k, v = [torch.randn(256, 1, n, 256, device="cuda", dtype=torch.bfloat16) for n in (64, 5121, 5121)]


def run(n):
    return F.scaled_dot_product_attention(q[:n], k[:n], v[:n], scale=1.0)


res = dict(sms=torch.cuda.get_device_properties(0).multi_processor_count, torch=torch.__version__)
target = run(256)
for n in (256, 64, 48, 47, 32, 16):
    z = run(n)
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as trace:
        a = run(n)
        torch.cuda.synchronize()
    assert torch.equal(z, a)
    info = res[str(n)] = dict(
        exact=torch.equal(a, target[:n]),
        different=int((a != target[:n]).sum()),
        kernels=[e.name for e in trace.events() if e.device_type == torch.autograd.DeviceType.CUDA],
    )
    print(n, info["exact"], [name[:64] for name in info["kernels"]])
(DIR / "sdpa_dispatch.json").write_text(json.dumps(res, indent=1) + "\n")
