"""Matched T3 training timings, including carry copies and bank adjoint work."""

from collections import defaultdict
from contextlib import contextmanager
import importlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

ARGS = sys.argv[1:]
if __name__ == '__main__':
    sys.argv = sys.argv[:1]
P = importlib.import_module('artifacts.experiments.20261129_t3_aligned_cost.train_cost')
T3 = P.T3
OUT = Path(__file__).resolve().parent


class DetachedBanks(P.CompactCarry):
    def layer(self, i, h, run):
        with torch.no_grad():
            return super().layer(i, h, run)


def main(steps, arm):
    label = f'{arm}_{steps}'
    T3.OUT = OUT/'profile_runs'
    old = T3.context_pass
    T3.context_pass = lambda *a, **kw: P.timed(old, P.CONTEXT, *a, **kw)
    records = defaultdict(list)

    @contextmanager
    def section(name):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        try:
            yield
        finally:
            b.record()
            records[name].append((a,b))

    def install(model, cfg):
        factory = DetachedBanks if arm == 'detached' else P.CompactCarry
        return P.install_compact(model, cfg, memory_factory=factory)

    n = 4
    wall = T3.train(updates=n, steps=steps, saves=[], label=label,
                    memory_on=(arm != 'off'), install_fn=install, profile_section=section)
    records['context'] = P.CONTEXT
    records['bank_forward'] = P.LAYERS
    sec = {k: sum(a.elapsed_time(b) for a,b in v[len(v)//n:])/1000/(n-1) for k,v in records.items()}
    output = dict(steps=steps, arm=arm, seconds_per_update=float(np.mean(wall[1:])),
                  phases_seconds=sec, all_wall=wall, peak_gib=torch.cuda.max_memory_allocated()/2**30)
    (OUT/f'profile_{label}.json').write_text(json.dumps(output, indent=2)+'\n')
    print(json.dumps(output), flush=True)


if __name__ == '__main__':
    main(int(ARGS[0]), ARGS[1])
