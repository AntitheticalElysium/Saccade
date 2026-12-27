"""Per-block comparisons on the card. The query effects must be active and the current glimpse masked."""

import sys
import torch
import numpy as np
import gc
from runtime import M, TR, check, save, configuration, FAST, install, optimized


def gap(y, x):
    e = y.float() - x.float()
    return [float(e.norm() / x.float().norm().clamp(min=1e-10)), float(e.abs().max())]


def compare(m, mode, b, t, loops=6):
    device = torch.device("cuda")
    temporal = "panel" in mode or "jointtime" in mode
    layer = m.denoiser.blocks[3 if temporal else 0]
    torch.manual_seed(37)
    with torch.no_grad():
        layer.mod.weight.normal_(std=0.035)
        layer.mod.bias.normal_(std=0.1)
        x = torch.randn(b, t, 95, 256, device=device, requires_grad=True)
        c = tuple(torch.randn(b, t, 256, device=device, requires_grad=True) for _ in range(2))
        g = torch.randn_like(x)
        if temporal:
            episode = torch.arange(t, device=device).expand(b, -1).contiguous().clone()
            episode = (episode + torch.arange(b, device=device)[:, None] * 5) // 43
            window = m.denoiser._window(
                t,
                episode,
                torch.arange(t, device=device)[None] > torch.arange(b, device=device)[:, None],
                device,
            )
            a = tuple(torch.randn(b, t, *s, device=device) for s in [(95, 32), (4, 95, 32), (95, 4)])
        else:
            a = torch.randn(b, t, 95, 32, device=device)
            window = None
        x_alt = x.detach().clone()
        x_alt[:, t // 2, 81:90].neg_()
        phys = m.denoiser.phys
    result = []
    db = None
    with install(FAST):
        for tag in ["reference", mode, "reference"]:
            with optimized(tag):

                def run():
                    for q in (x, *c):
                        q.grad = None
                    layer.zero_grad(set_to_none=True)
                    with TR.autocast(device, m.cfg):
                        y = layer(x, c, a, window, None, phys)[0]
                    y.backward(g)
                    return y

                with torch.no_grad(), TR.autocast(device, m.cfg):
                    a0, a1 = [layer(z, c, a, window, None, phys)[0] for z in (x, x_alt)]
                    earlier = (a0[:, : t // 2] - a1[:, : t // 2]).abs().max().item()
                    present = (a0[:, t // 2, phys] - a1[:, t // 2, phys]).abs().max().item()
                    later = (a0[:, t // 2 + 1 :] - a1[:, t // 2 + 1 :]).abs().max().item()
                    del a0, a1
                y = run()
                obs = {
                    "out": y.detach().cpu(),
                    "input": x.grad.cpu(),
                    "condition": torch.cat([v.grad.flatten().cpu() for v in c]),
                }
                obs.update({n: p.grad.cpu() for n, p in layer.named_parameters() if p.grad is not None})
                del y
                assert all(v.isfinite().all() for v in obs.values())
                if db is None:
                    db = obs
                drift = {k: gap(obs[k], db[k]) for k in db}
                assert not earlier and not present and (not temporal or later > 0)
                torch.cuda.reset_peak_memory_stats()
                for _ in range(2):
                    run()
                ev = [torch.cuda.Event(enable_timing=True) for _ in range(loops + 1)]
                ev[0].record()
                for i in range(loops):
                    run()
                    ev[i + 1].record()
                torch.cuda.synchronize()
                ms = [u.elapsed_time(v) for u, v in zip(ev, ev[1:])]
                record = dict(
                    mode=tag,
                    median=np.median(ms),
                    cost=ms,
                    peak=torch.cuda.max_memory_allocated() / 2**30,
                    diff=drift,
                    earlier=earlier,
                    present=present,
                    later=later,
                )
                result.append(record)
                print(
                    mode,
                    b,
                    t,
                    tag,
                    round(np.median(ms), 4),
                    round(record["peak"], 3),
                    {k: round(v[0], 5) for k, v in drift.items()},
                    flush=True,
                )
    return result


def run(args):
    check()
    torch.cuda.set_per_process_memory_fraction(0.81)
    torch.manual_seed(9)
    net = M.M0(configuration()).cuda().train()
    for mode in args:
        log = {}
        for n, t in [(2, 32), (8, 72), (2, 264)]:
            gc.collect()
            torch.cuda.empty_cache()
            log[str(t)] = compare(net, mode, n, t, 16 if t > 32 else 5)
            save("layers_" + mode, log)


if __name__ == "__main__":
    run(sys.argv[1:])
