"""Step timings for the additional integrated optics and Mamba position reads.
A continuous stream measures the camera-dependent change to real microbatches.
Does not price gaze acquisition, the 256-step optimizer or checkpoint tests.
"""

from pathlib import Path
import sys
import time
import gc
import json
import numpy as np
import torch
import exercise_time as A
from runtime import TR, M, check, FAST, install, optimized
from measure import telemetry
import contextlib
import replay

here = Path(__file__).parent.resolve()


def plain(net, cfg, opt, state, raw, i):
    c = dict(raw, frames=raw["frames"][..., :3].copy())
    st = state["store"]
    with torch.no_grad(), TR.autocast(torch.device("cuda"), cfg):
        right = {
            k: torch.as_tensor(v[:, 7:9], device="cuda")
            for k, v in c.items()
            if k in ("reward", "terminated", "first", "valid", "prev_action")
        }
        net.denoiser.place.settle(
            st,
            right,
            1,
            net.outcome.surprise(state["cache"][:, -1], right["reward"][:, 1], right["terminated"][:, 1]),
        )
    torch.manual_seed(14171 + i)
    opt.zero_grad(set_to_none=True)
    term, next_, cache, rst = TR.p1_losses(
        net,
        c,
        state["carry"],
        state["cache"],
        cfg,
        np.arange(len(c["first"])) % 4 == i % 4,
        i + 6000,
        state["record"],
        st,
    )
    loss = net.harmoniser(TR.groups(term)) + term["noise"] + term["movement"] + term["distance"]
    loss.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
    opt.step()
    st.t += c["first"].shape[1] - 8
    M.carry_put(state["carry"], slice(None), next_)
    state.update(cache=cache.detach(), record=rst.detach())
    net.denoiser.place.fields.felt.clear()
    return loss.detach()


def price(mode, n, length, warm, count):
    assert length in (64, 256)
    net, cfg, optim, state, streams = A.build("cuda", n, cap=1265)
    costs = []
    values = []
    torch.cuda.reset_peak_memory_stats()
    with telemetry(True) as trace:
        if mode != "base":
            with (
                A.context("cuda"),
                replay.use(shared=mode == "share")
                if mode in ("share", "graph")
                else contextlib.nullcontext(),
            ):
                for i in range(warm + count):
                    c = streams.next(length)
                    st = state["store"]
                    if st.t + length > 1265:
                        st.room(length, 8)
                        st.first_observation = 0
                    torch.cuda.synchronize()
                    t = time.monotonic()
                    loss = A.step(
                        net,
                        cfg,
                        optim,
                        state,
                        c,
                        i,
                        bootstrap=True,
                        chronology=mode in ("revise", "graph", "share"),
                    )
                    torch.cuda.synchronize()
                    costs.append(time.monotonic() - t)
                    values.append(loss.item())
        else:
            with install(FAST), optimized(A.GROUP):
                for i in range(warm + count):
                    c = streams.next(length)
                    st = state["store"]
                    if st.t + length > 1265:
                        st.room(length, 8)
                        st.first_observation = 0
                    torch.cuda.synchronize()
                    t = time.monotonic()
                    loss = plain(net, cfg, optim, state, c, i)
                    torch.cuda.synchronize()
                    costs.append(time.monotonic() - t)
                    values.append(loss.item())
    assert np.isfinite(values).all()
    log = dict(
        arm=mode,
        streams=n,
        width=length,
        ms=costs,
        objectives=values,
        warm=warm,
        total=count,
        mean=float(np.mean(costs[warm:])),
        median=float(np.median(costs[warm:])),
        allocation=torch.cuda.max_memory_allocated() / 2**30,
        reserved=torch.cuda.max_memory_reserved() / 2**30,
        telemetry=trace,
    )
    log["seconds"] = log.pop("ms")
    print(mode, n, round(log["mean"], 5), round(log["allocation"], 2), flush=True)
    return log


def main(name, n=8, warm=4, count=10, *arms):
    check()
    torch.cuda.set_per_process_memory_fraction(0.868)
    TR.pin_kernels()
    logs = []
    for mode in arms or ("base", "sensor", "base"):
        logs.append(price(mode, int(n), 256 if "long" in name else 64, int(warm), int(count)))
        (here / (name + ".json")).write_text(json.dumps(logs, allow_nan=False, indent=1) + "\n")
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main(*sys.argv[1:])
