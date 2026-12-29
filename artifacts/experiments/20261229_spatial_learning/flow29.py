"""The four worlds have the same forecasts at initialization. Check the direct and indirect derivatives separately."""

import sys, json, time, gc
from dataclasses import replace
from base29 import torch, TR, np, GPU, save, RUN, HERE
from core29 import Engine, DEV, Arm, block, P, zeros, section, settle
import belief29 as B


def trace(result):
    def take(bridge, terms, obj):
        g = bridge.head
        net = bridge.model
        named = dict(
            placement=bridge.shift,
            variance=bridge.var,
            write=g.change[-1].weight,
            scale=g.mass[-1].weight,
            comparisons=g.compare[0].weight,
            messages=g.listen.weight,
            state=bridge.heard,
            layer3=net.belief.mixers[2].core.in_proj.weight,
            layer4=net.belief.mixers[3].core.in_proj.weight,
            layer6=net.belief.mixers[5].core.in_proj.weight,
            issued=bridge.update.h,
        )
        live = {k: v for k, v in named.items() if v.requires_grad}

        def trace_one(f):
            v = torch.autograd.grad(f, tuple(live.values()), retain_graph=True, allow_unused=True)
            return {k: 0.0 if t is None else float(t.norm()) for k, t in zip(live, v)}

        result["avg"] = {k: float(terms[k].detach()) for k in ("space", "tsp", "g1", "reward_forecast")}
        result["groups"] = {k: trace_one(v) for k, v in TR.groups(terms).items()}
        result["space"] = trace_one(terms["space"])
        result["total"] = trace_one(obj)
        result["scale"] = float(bridge.update.risk.detach().mean())
        print("signals", bridge.arm.name, result["avg"], result["groups"]["G1"], flush=True)

    return take


def common(size, mode="poor"):
    return block([(10, k, mode, 28439) for k in range(size)], total=128)


def compare():
    """Equal weights, prior state, noise and a common update before cutting credit."""
    b = 2
    l = 16
    data = common(b)
    arm = Arm("joint", border=0.2)
    eng = Engine(arm)
    model = eng.net
    ctx = zeros(b, 128, model, DEV)
    boot = np.array([False, True])
    torch.manual_seed(87)
    info = {}
    # The ordinary parent, including the original second pass.
    sample = section(data[0], 0, l + P)
    mem, carry, cache, state, _ = zeros(b, 128, model, DEV)
    with torch.no_grad():
        base = TR.p1_losses(model, sample, carry, cache, eng.cfg, boot, 15625, state, mem)[0]
        torch.manual_seed(87)
        raw = eng.forward(ctx, data, 0, l, 0, boot, intervention="file", backward=False)[1]
        gap = {k: float((raw[k] - v).abs()) for k, v in base.items()}
        assert max(gap.values()) < (0.0005 if GPU else 3e-6), gap
        info["base"] = gap
    ctx = zeros(b, 128, model, DEV)
    torch.manual_seed(238)
    for j in range(2):
        ctx, _ = eng.forward(ctx, data, l * j, l, j, boot)
        n = eng.step()
        assert np.isfinite([float(t) for t in n]).all()
    seed = 723
    mem, carry, cache, state, S = ctx
    v = {}
    for name, visual, teach in (
        ("joint", True, True),
        ("blocked", False, True),
        ("ordinary", True, False),
        ("neither", False, False),
    ):
        eng.arm = replace(arm, name=name, visual=visual, teach=teach)
        torch.manual_seed(seed)
        branch = (mem.clone(), carry, cache, state, S)
        info[name] = {}
        _, e = eng.forward(branch, data, 2 * l, l, 2, boot, backward=False, tap=trace(info[name]))
        v[name] = e["g1"]
    assert all(torch.equal(v["joint"], val) for val in v.values())
    a = info["joint"]
    for k in ["write", "scale"]:
        assert a["groups"]["G1"][k] > 0 and info["blocked"]["groups"]["G1"][k] == 0
        assert a["space"][k] > 0 and info["neither"]["total"][k] == 0
        assert all(a["groups"][s][k] == 0 for s in ("G2", "G3", "G4"))
    for k in ["layer3", "layer4", "layer6"]:
        assert min(a["space"][k], info["blocked"]["groups"]["G1"][k]) > 0
    assert a["groups"]["G1"]["placement"] > 0 and a["groups"]["G1"]["variance"] > 0
    save("flow_" + DEV.type, info)
    print("exact forward with blocked derivative", info["base"]["g1"])


def bench(b, length, cycles, blend):
    rng = np.random.default_rng(56)
    arm = Arm("joint", border=blend)
    eng = Engine(arm)
    data = block([(10, i, "poor", 28439) for i in range(b)])
    ctx = zeros(b, 1001, eng.net, DEV)
    rows = []
    from sharing29 import check

    for i in range(cycles):
        check()
        boot = np.arange(b) < round(b * 0.25)
        rng.shuffle(boot)
        if GPU:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        start = time.monotonic()
        ctx, v = eng.forward(ctx, data, length * i, length, i, boot)
        w, a = eng.step()
        if GPU:
            torch.cuda.synchronize()
        row = dict(
            step=i,
            length=length,
            batch=b,
            sec=time.monotonic() - start,
            peak=round(torch.cuda.max_memory_allocated() / 1e6, 2) if GPU else 0,
            reserved=round(torch.cuda.max_memory_reserved() / 1e6, 2) if GPU else 0,
            norm=float(w),
            head=float(a),
            **{
                k: float(v[k])
                for k in ("g1", "reward_forecast", "space", "change", "scale", "size", "field", "lrms")
            },
        )
        print(row, flush=True)
        rows.append(row)
        save("bench_%s_%d_%d_%d" % (DEV.type, b, length, int(100 * blend)), rows)
        if not np.isfinite(list(row.values())).all():
            raise ValueError(row)
        if i % 5 == 4:
            gc.collect()


if __name__ == "__main__":
    from contextlib import nullcontext

    if GPU:
        import stable
        import os

        torch.cuda.set_per_process_memory_fraction(float(os.environ.get("SACC_TEST_FRACTION", ".30")))
        TR.pin_kernels()
        torch.use_deterministic_algorithms(True)
    with stable.use() if GPU else nullcontext():
        if sys.argv[1] == "check":
            compare()
        else:
            bench(*map(int, sys.argv[1:4]), float(sys.argv[4]))
