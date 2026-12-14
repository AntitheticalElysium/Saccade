"""Reuse the exact original evaluator, adding two new generative arms to every path."""

import sys, inspect
from pathlib import Path
import torch
from .core import OUT, R, World

ORDER = ("native", "spatial", "correction", "learned", "rope")


def code():
    source = inspect.getsource(R.rollout)
    before = 'base["correction"] = base["native"]'
    assert source.count(before) == 1
    source = source.replace(
        before, before + '\n        base["learned"]=base["native"]\n        base["rope"]=base["spatial"]'
    )
    env = dict(vars(R), OUT=OUT, ARMS=ORDER)
    exec(compile(source, "<same parent replay, two new arms>", "exec"), env)
    return env["rollout"]


def main(seed, variant, panels):
    torch.set_num_threads(2)
    free, total = torch.cuda.mem_get_info()
    torch.cuda.set_per_process_memory_fraction(min(2.15 * 2**30 / total, 0.38))
    ws = {arm: World(seed, arm) for arm in ORDER[:3]}
    ws["learned"] = World(seed, "native", variant)
    ws["rope"] = World(seed, "spatial", variant)
    for base, arm in [("native", "learned"), ("spatial", "rope")]:
        for module in ("m", "motion", "reader"):
            left, right = (getattr(ws[k], module).state_dict() for k in (base, arm))
            assert all(torch.equal(x, right[key]) for key, x in left.items())
    replay = code()
    for name in panels:
        replay(ws, seed, name)


if __name__ == "__main__":
    main(int(sys.argv[1]), sys.argv[2], sys.argv[3:] or ("ordinary", "load", "replicate"))
