"""Replay the fixed AP1 acquisition for all comparisons, without precomputing memory."""

from importlib import import_module
from pathlib import Path
import time, inspect, numpy as np, torch

root = Path(__file__).resolve().parent
enc = import_module("artifacts.experiments.20261218_phase2.encode")
enc.RUN = root / "run" / "data"


@torch.no_grad()
def run():
    model, ck = enc.init()
    ev = enc.EV.Evaluation(ck, enc.RUN / "unused", True, enc.DEV)
    assert ev.version == 3521
    eye = ev.rollout(model)
    code = inspect.getsource(enc.batch)
    a = code.index("        # Store basis")
    b = code.index("        for name, tensor")
    code = (
        code[:a]
        + """        save=dict(p=p.half(),g=sharp.half(),v=v.half(),fix=fix.byte(),crop=M.crop(frames,fix))
"""
        + code[b:]
    )
    for g in [*range(28, 37), *range(4)]:
        if (enc.RUN / f"enc{g}.json").exists():
            continue
        start = time.monotonic()
        while not (enc.RUN / f"batch{g}.json").exists():
            if time.monotonic() - start > 480:
                raise TimeoutError(g)
            time.sleep(4)
        edit = code
        if g < 4:
            edit = edit.replace("718311 + g", "591381").replace(
                'int(meta["length"].max())', 'int(meta["valid"].shape[1])'
            )
        else:
            oldlen = int(
                np.load(Path.home() / f".cache/saccade_runs/20261220_law_demand/data/meta{g}.npz")[
                    "length"
                ].max()
            )
            edit = code.replace(
                "uniform = torch.rand(b, L, dtype=torch.float64, device=DEV, generator=rng)",
                f"""uniform = torch.rand(b,{oldlen},dtype=torch.float64,device=DEV,generator=rng)
    if L>{oldlen}:
        uniform=torch.cat([uniform,torch.rand(b,L-{oldlen},dtype=torch.float64,device=DEV,generator=EV.generator(DEV,881819+g))],1)""",
            )
        env = vars(enc).copy()
        exec(compile(edit, "<AP1 gaze>", "exec"), env)
        env["batch"](model, eye, g, False)
    print("acquired all histories")


if __name__ == "__main__":
    run()
