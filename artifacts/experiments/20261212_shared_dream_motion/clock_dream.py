"""Time complete learned-eye dream steps, excluding evaluation heads and file I/O."""

import json
import time

import torch

from saccade import data as D

from .common import OUT
from .live import World, gather


@torch.no_grad()
def main():
    torch.set_num_threads(2)
    kind = json.load(open(OUT / "selected.json"))["candidate"]
    raw = {}
    for n in (1, 4):
        for w in ("ridge", "mub_min"):
            variants = {k: World(w, 73034, k) for k in ("none", kind)}
            choices = [e for e in D.load_split(variants[kind].cfg)["dev"] if e.T >= 160][:n]
            data = gather(variants[kind], choices, [0] * n, 160, 83161)
            states = {k: world.prefix(data, 128, 45713) for k, world in variants.items()}
            for k in ("none", kind, kind, "none"):
                world = variants[k]
                st = states[k].fork()
                torch.cuda.synchronize()
                begin = time.perf_counter()
                for h in range(32):
                    t = 128 + h
                    seed = 134169 + h
                    d = world.sampled_step(st, data["prev_action"][:, t : t + 1], seed)
                    world.generate(st, data, t, d, seed, diagnostics=False)
                torch.cuda.synchronize()
                elapsed = (time.perf_counter() - begin) * 1000 / 32
                raw.setdefault(f"{w}_{k}_{n}", []).append(elapsed)
                print(n, w, k, elapsed, flush=True)
                (OUT / "clock_partial.json").write_text(json.dumps(raw, indent=2) + "\n")
    (OUT / "clock_dream.json").write_text(json.dumps(raw, indent=2) + "\n")
    (OUT / "clock_partial.json").unlink(missing_ok=True)
    print(raw, flush=True)


if __name__ == "__main__":
    main()
