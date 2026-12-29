"""Retrieval clock and derivative checks on real sighting lists.
Random query state and loss seeds, no model predictions measured here.
"""

import sys
import gc
import torch
import numpy as np
from runtime import AS, M, TR, configuration, check, save, FAST, install
from gpu_checks import fresh, camera
import card
import sight


def test(m, data, stop, b, t, variants):
    st, args = camera(m.denoiser.place, data[:b, :stop], list(range(stop - t, stop)), b)
    src, when, span, pair = st.candidates(*args)
    q = t * b * 81
    r = b * (t - 8) * 81
    size = st.world.numel()
    device = "cuda"

    def rand(*a):
        return torch.randn(*a, device=device)

    def half(*a):
        return torch.randn(*a, dtype=torch.float16, device=device)

    hidden = rand(q, 256)
    heads = tuple(v.detach().contiguous() for v in m.denoiser.place.ask(hidden))
    saved = (
        *heads,
        half(size * 81, 64),
        half(size, 128),
        half(size * 81, 16),
        src,
        when,
        span,
        pair,
        rand(size),
    )
    y, c, recent, empty, lie = heads
    main = {
        k: v
        for k, v in dict(
            TLEN=t,
            NEW=t - 8,
            NS=81,
            H=4,
            T=64,
            NT=4,
            M=128,
            NM=16,
            D=16,
            PAIR=10,
            WIDE=16,
            TABLE=False,
            BLOCK=4,
            num_warps=1,
            num_stages=2,
            enable_fp_fusion=False,
        ).items()
    }
    checks = tuple(rand(*shape) for shape in [(q, 4, 16), (q, 4, 16), (q, 4)])
    nod = rand(q, 4, 16)
    what = rand(q, 4, 16)
    what[..., 12:] = 0
    grad = [torch.empty_like(q0) for q0 in heads]
    ref = {}
    info = dict(
        stop=stop,
        shape=[b, t],
        pairs=len(src),
        average=len(src) / q,
        max=int(span[:, 1].max()),
        zero=int((span[:, 1] == 0).sum()),
        rows={},
    )
    for k, op in [("reference", AS._recall), *variants, ("end", AS._recall)]:
        gc.collect()

        def fwd(op=op):
            op[(q,)](*saved, *checks, *([None] * 9), **main, BACK=False)

        edges = torch.zeros((r, t - 8, 8), device=device)
        dest = torch.full((r, t - 8), -1, dtype=torch.int32, device=device)

        def back(op=op, edges=edges, dest=dest):
            op[(q,)](*saved, *checks, nod, what, *grad, edges, dest, **main, BACK=True)

        log = info["rows"][k] = {}
        for mode, fn, measure in [("forward", fwd, checks), ("transpose", back, grad)]:
            fn()
            if k == "reference":
                ref[mode] = [v.detach().clone() for v in measure]
                if mode == "transpose":
                    redev, redges = dest.clone(), edges.clone()
            d = {
                str(j): float((a - bb).norm() / bb.norm().clamp(min=1e-10))
                for j, (a, bb) in enumerate(zip(measure, ref[mode]))
            }
            if mode == "transpose":
                assert torch.equal(dest, redev)
                d["edge"] = float((edges - redges).norm() / redges.norm().clamp(min=1e-8))
            events = [torch.cuda.Event(enable_timing=True) for _ in range(8)]
            events[0].record()
            for e in events[1:]:
                fn()
                e.record()
            torch.cuda.synchronize()
            times = [v.elapsed_time(z) for v, z in zip(events, events[1:])]
            log[mode] = dict(ms=times, median=np.median(times), gradient=d)
        print(
            k,
            "/".join(f"{a['median']:.2f}" for a in log.values()),
            "error",
            round(max(max(a["gradient"].values()) for a in log.values()), 7),
            flush=True,
        )
        del back, fn, edges, dest
    return info


@torch.no_grad()
def run(name, variants):
    check()
    torch.cuda.set_per_process_memory_fraction(0.83)
    TR.pin_kernels()
    torch.manual_seed(931)
    net = M.M0(configuration())
    card.lend(net)
    net.cuda().eval().requires_grad_(False)
    net.denoiser.place.fields.join(25_600_000)
    facts = fresh(8)
    results = []
    with install(FAST):
        for group in [(512, 6, 72), (938, 2, 264), (98, 8, 72)]:
            gc.collect()
            torch.cuda.empty_cache()
            results.append(test(net, facts, *group, variants))
            save(name, results)


if __name__ == "__main__":
    run(sys.argv[1], [(str(t), sight.Operator(t, t)) for t in (32, 64, 128, 256)])
