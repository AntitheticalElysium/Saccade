"""Sensitivity to the spatial writer at the same forecast architecture. No reselection."""

from .core import torch, write, log, measure, restore, sys
from . import sweep
from .grades import metrics
from .dataset import branch

names = [k + ":forecast_detach" for k in ["sight", "store", "new", "mean", "old"]]


def score():
    results = {}
    for tag in ["old", "5", "7"]:
        z = {k: v.numpy() for k, v in branch("dev", tag).items()}
        e, _, kind = z["rows"].T
        reg = {}
        for key in names:
            y = restore(f"pred_old_{tag}_{key}")
            reg[key] = {k: metrics(v, z)["value"] for k, v in y.items() if k not in ("move", "rewards")}
        results[tag] = {}
        for name, arm in reg.items():
            val = arm["full"].mean(0)
            use = kind == 0
            cols = dict(
                seeds=arm["full"][:, use].mean(1),
                versus_sight=measure(e, val, use, reg[names[0]]["full"].mean(0)),
                versus_store=measure(e, val, use, reg[names[1]]["full"].mean(0)),
                effects={k: measure(e, val, use, v.mean(0)) for k, v in arm.items() if k != "full"},
            )
            results[tag][name] = cols
            log(tag, name, cols["versus_sight"])
    write("strong", results)


if __name__ == "__main__":
    if "--read" not in sys.argv:
        torch.cuda.set_per_process_memory_fraction(0.225)
        sweep.run("old", names, "cuda")
        sweep.evaluate("old", names, "cuda")
    score()
