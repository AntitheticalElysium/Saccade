"""Isolated timings of the precise three-round spatial reader and the settlement proposed for AP1.6."""

import gc
import sys
import torch
import json
from pathlib import Path
import quiet
from place_ref import C, choice, fixture, calc, timed, probe
import walk3
from filter_checks import relative

HERE = Path(__file__).resolve().parent


def snapshots(net, x, back):
    net.zero_grad(set_to_none=True)
    with torch.set_grad_enabled(back):
        done = calc(net, x)
        if back:
            target = x["true"]
            loss = sum((C.miss(o[0], o[1], target) + C.miss(o[2], o[3], target)).mean() for o in done) / len(
                done
            )
            loss.backward()
        else:
            loss = done[-1][0].square().mean()
    return loss.detach(), done


def single(net, x, mode, back):
    torch.cuda.reset_peak_memory_stats()
    loss, out = snapshots(net, x, back)
    grads = {k: p.grad.detach().cpu().flatten() for k, p in net.named_parameters() if p.grad is not None}
    if back:
        grads["all"] = torch.cat([p for p in grads.values()])
    values = {"time": [s.detach().cpu() for s in out[-1]], "loss": loss.cpu()[None], "grad": grads}
    del loss, out

    def fn():
        snapshots(net, x, back)

    cost = timed(fn)
    return cost, values


def test(dev, name):
    torch.manual_seed(51)
    if dev == "cpu":
        net, x = fixture(dev, size=6, lines=2048, rays=12, t=64)
        item = probe(net, x)
        print(item, flush=True)
        (HERE / (name + ".json")).write_text(json.dumps(item, indent=1) + "\n")
        return
    quiet.start()
    torch.cuda.set_per_process_memory_fraction(0.86)
    allrows = {}
    for n in (2, 8, 16):
        net, x = fixture(dev, n)
        net.train()
        record = allrows[n] = {}
        for case in ["reference", "fast", "score", "path"]:
            with choice(case):
                if n == 16 and case not in ("fast", "reference"):
                    continue
                item = record[case] = {}
                for back in (True, False):
                    cost, arrays = single(net, x, case, back)
                    if back:
                        if case == "reference":
                            ref = arrays
                        item.update(
                            output=[relative(p, q) for p, q in zip(arrays["time"], ref["time"])],
                            objective=relative(arrays["loss"], ref["loss"]),
                            grads={k: relative(y, ref["grad"][k]) for k, y in arrays["grad"].items()},
                        )
                    item["train" if back else "forward"] = cost
                    del arrays
                if n == 2:
                    item["probe"] = probe(net, x)
                print(
                    n,
                    case,
                    round(item["train"]["median"], 2),
                    round(item["forward"]["median"], 2),
                    round(item["train"]["peak"], 3),
                    "g",
                    item["grads"]["all"][0],
                    flush=True,
                )
                (HERE / (name + ".json")).write_text(json.dumps(allrows, indent=1, allow_nan=False) + "\n")
        with torch.no_grad(), choice("fast"):
            os = calc(net, x)[-1]
            torch.cuda.reset_peak_memory_stats()
            packed = [torch.cat([q, q], dim=1) for q in (*os[:4], x["u"])]
            record["settle"] = timed(lambda packed=packed: walk3.settle(*packed))
            del packed, os
        del net, x
        gc.collect()
        torch.cuda.empty_cache()
    (HERE / (name + ".json")).write_text(json.dumps(allrows, indent=1, allow_nan=False) + "\n")


if __name__ == "__main__":
    test(*sys.argv[1:])
