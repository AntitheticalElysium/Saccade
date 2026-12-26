"""The same real spatial blocks under the pilot and fused physical/fine split, same derivatives."""

from base import M, torch, BASE, DIR, WORLD
from variants import install
from gpu_checks import interval
from check_local import rel
import json


def check(den, b, t, i):
    k = den.blocks[i]
    assert not k.temporal
    n = M.NT + den.K
    x = torch.randn((b, t, n, 256), device="cuda", requires_grad=True)
    z = torch.randn_like(x)
    cond = den.conds(torch.ones(b, t, device="cuda", dtype=torch.long), torch.ones(b, t, device="cuda", dtype=torch.long))
    cond = tuple(a.detach().requires_grad_() for a in cond)
    ang = torch.randn((b, t, n, 32), device="cuda")

    def forward():
        with torch.autocast("cuda", torch.bfloat16):
            y = k(x, cond, ang, None, None, den.phys)[0]
        return y.detach(), torch.autograd.grad(y, (x, *cond, *k.parameters()), z)

    a, g = forward()
    c, h = forward()
    log = {"before": interval(forward, n=12, m=3)}
    with install("spatial"):
        v, u = forward()
        log["after"] = interval(forward, n=12, m=3)
    diff = lambda ga, gb: rel(torch.cat([y.flatten().float() for y in ga]), torch.cat([y.flatten().float() for y in gb]))
    log.update(normal_out=rel(a, c), new_out=rel(a, v), normal_grad=diff(g, h), new_grad=diff(g, u))
    print(b, t, log, flush=True)
    assert log["new_out"]["changed"] == 0 and log["new_grad"]["rel"] < max(3 * log["normal_grad"]["rel"], 0.001)
    return log


if __name__ == "__main__":
    torch.manual_seed(702)
    ck = torch.load(BASE / "ckpt_02.pt", map_location="cpu", mmap=True, weights_only=False)
    m = M.M0(ck["cfg"])
    m.load_state_dict(ck["model"])
    net = m.denoiser.cuda()
    results = {}
    for i, (b, t) in enumerate([(2, 17), (8, 72), (2, 264)]):
        results[str(t)] = check(net, b, t, i)
        (DIR / f"spatial_{WORLD}.json").write_text(json.dumps(results, indent=1, allow_nan=False) + "\n")
