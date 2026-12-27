"""Marginal clock of the experimental localization path. Does not change the baseline cost.
Match geometry, offer counts, timing and both gradient roots of the CPU prototype.
"""

import inspect
from unittest.mock import patch
import sys
import gc
import numpy as np
import torch
from runtime import B, check, save, variants, HERE
import sweep

sys.path.insert(0, str(HERE.parent / "20261228_sensed_place"))
import bridge as J
import data_view as D
import optics as O

assert J.B is B
ORIGINAL = J.Where.forward


def fast_pose():
    code = inspect.getsource(ORIGINAL)
    prior = code.index("        current = x0")
    tail = code.index("        previous = torch.cat", prior)
    return variants.replacement(
        ORIGINAL,
        [(code[prior:tail], "        self.current = sweep.Walk.apply(x0,u,estimate,gate,f.first)\n")],
        sweep=sweep,
    )


def motion(b, t, dev):
    # Count legal observations only. Stored positions are placeholders in this
    # kernel clock. Their count and layout match the moving camera test.
    torch.manual_seed(91)
    model, cfg = J.construct()
    state = torch.load(D.OUT / "residual_2401_2400.pt", map_location="cpu", weights_only=True)
    model.sensor.local.load_state_dict(state["state"])
    model = model.to(dev)
    fields = model.denoiser.place.fields
    fields.watching = False
    store = model.denoiser.place.store(b, 1024, dev, blank=8)
    eps = torch.load(
        D.ROOT / "artifacts/maze_v2/shard-000010.pt", map_location="cpu", weights_only=False, mmap=True
    )["episodes"]
    stage = slice(256 - 8, 256 + t)
    frames = torch.stack([x["observations"][stage, ..., :3] for x in eps[:b]]).to(dev)
    command = torch.stack([x["actions_taken"][255 - 8 : 255 + t] for x in eps[:b]]).long().to(dev)
    c = dict(
        first=torch.zeros((b, t + 8), device=dev, dtype=torch.bool),
        valid=torch.ones((b, t + 8), device=dev, dtype=torch.bool),
        frames=frames,
        prev_action=command,
        world=torch.ones((b, t + 8), device=dev, dtype=torch.long),
    )
    # Synthetic stored codes and points isolate the additional operations.
    store.t = 264
    store.world[:, 8 : store.t] = 1
    store.look[:, 8 : store.t].normal_()
    store.point[:, 8 : store.t].normal_()
    memory = model.sensor.blank(b, dev)
    with torch.no_grad():
        q, _ = model.perception.periphery(frames[:, 8:])
    context = torch.randn((3, b, t, 256), device=dev)
    reward = torch.randn_like(context)
    read = model.sensor.where

    def execute(steps, paired):
        model.zero_grad(set_to_none=True)
        f = model.sensor.observe(c, memory, store, 15)
        if steps == "sensor":
            f.local_loss.backward()
            return f.local_loss.detach(), f.steps, f.depth
        read.frame = f
        seed = 0.0
        ask = 0.0
        for trial in range(2):
            read.tape = []
            if trial and paired:
                # In the packed version Mamba has the same hidden signal in
                # each branch. This estimates the price if matches are reused.
                ask = ask + seed
                break
            hidden = context.detach().requires_grad_()
            for r in range(3):
                y = read(hidden[r], r, fields, q, c["world"][:, 8:]).float()
                seed = seed + (y * reward[r]).sum() * 0.01
            ask = ask + seed
            seed = 0.0 if not paired else seed
        pose = read.current.detach()
        prior = O.compose(torch.cat([memory[0][:, None], pose[:, :-1]], 1), f.prior_steps)
        packet = O.pack(pose, f.depth, f.steps, prior)
        O.pack(pose, f.depth, f.steps)
        (ask + f.local_loss).backward()
        read.tape = []
        del read.frame
        return f.local_loss.detach(), pose, packet

    return execute, model


def bench(name):
    check()
    torch.cuda.set_per_process_memory_fraction(0.86)
    record = {"sweep": sweep.inspect_walk(), "shape": {}}
    for b, t in [(2, 64), (8, 64)]:
        fn, model = motion(b, t, "cuda")
        items = record["shape"][b] = {}

        def snap(model=model):
            return torch.cat(
                [
                    p.grad.detach().float().reshape(-1).cpu()
                    for p in model.sensor.parameters()
                    if p.grad is not None
                ]
            )

        for variant in ["sensor", "loop", "scan", "reuse"]:
            torch.cuda.reset_peak_memory_stats()
            with patch.object(J.Where, "forward", fast_pose() if variant in ("scan", "reuse") else ORIGINAL):

                def action(fn=fn, variant=variant):
                    return fn(variant, variant == "reuse")

                cost, out, xyz = action()
                observed = snap()
                delta = {}
                if variant == "loop":
                    ref = out.detach()
                    gradients = observed
                elif variant not in ("sensor", "loop"):
                    delta = {
                        "pose": float((out - ref).abs().max()),
                        "gradient": float((observed - gradients).norm() / gradients.norm()),
                    }
                for _ in range(2):
                    action()
                ev = [torch.cuda.Event(enable_timing=True) for _ in range(7)]
                ev[0].record()
                for i in range(6):
                    action()
                    ev[i + 1].record()
                torch.cuda.synchronize()
                times = [x.elapsed_time(y) for x, y in zip(ev, ev[1:])]
                items[variant] = dict(
                    median=np.median(times),
                    ms=times,
                    peak=torch.cuda.max_memory_allocated() / 2**30,
                    cost=cost.item(),
                    delta=delta,
                    per_update=np.median(times) * 16 / b * (4 if b == 2 else 1),
                )
                print(b, variant, items[variant], flush=True)
                save(name, record)
        del fn, model, snap, action
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    bench(sys.argv[1])
