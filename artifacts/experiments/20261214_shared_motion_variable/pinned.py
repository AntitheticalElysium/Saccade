"""Independent exact-control replay. Kernel choice is made on native parent output alone, before treatment scoring."""

import sys, inspect, json
import torch
from . import matched
from .core import OUT
from .reproduce import configure


def main(seed, siso, angle, stage, ast):
    free, total = torch.cuda.mem_get_info()
    print("Free MiB", free / 2**20, flush=True)
    if free < 2000 * 2**20:
        raise RuntimeError("Insufficient safe free space")
    configure(siso, angle, stage, ast)
    wd = OUT / "pinned"
    wd.mkdir(exist_ok=True)
    matched.OUT = wd
    f = inspect.getsource(matched.main)
    assert f.count("2.15") == 1
    env = vars(matched).copy()
    exec(compile(f.replace("2.15", "1.44"), "<capped replay>", "exec"), env)
    (wd / f"{seed}.json").write_text(
        json.dumps(dict(siso=siso, angle=angle, stage=stage, angle_stage=ast)) + "\n"
    )
    env["main"](seed, "anchor", ("ordinary", "load", "replicate"))


if __name__ == "__main__":
    main(*map(int, sys.argv[1:]))
