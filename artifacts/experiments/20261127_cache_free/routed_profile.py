"""Where the routed read's training time goes (test 2): 12 updates of each arm in one session from the same start,
with CUDA-synchronized timers around the router's scoring and the whole expansion (scoring + picks + union gather).

    MAMBA_DETERMINISTIC=1 LOC_DEVICE=cuda JAX_PLATFORMS=cpu PYTHONPATH=$PWD .venv/bin/python -m \
        artifacts.experiments.20261127_cache_free.routed_profile
"""
import json
import time

import numpy as np
import torch

from . import cache_free as C
from . import routed as RT

UPDATES = 12


def timed(fn, acc, key):
    def wrapper(*a, **kw):
        torch.cuda.synchronize(); t0 = time.perf_counter()
        out = fn(*a, **kw)
        torch.cuda.synchronize(); acc[key] = acc.get(key, 0.) + time.perf_counter() - t0
        return out
    return wrapper


def main():
    acc = {}
    scores0, expand0 = RT.Router.scores, RT.Router.expand
    RT.Router.scores = timed(scores0, acc, 'scores')
    RT.Router.expand = timed(expand0, acc, 'expand')
    out = {}
    try:
        for focus, routed in (('profile_routed', True), ('profile_rule', False)):
            acc.clear()
            undo = RT.patch(routed, RT.P_SUB, {})
            try:
                C.train(UPDATES, 600, focus, RT.GR.WEIGHTS, reserve=2, total=4)
            finally:
                undo()
            st = json.loads((C.OUT / focus / 'train.json').read_text())
            sec = np.diff([0.] + [s['seconds'] for s in st])
            out[focus] = {'median_s_per_update_after_2': float(np.median(sec[2:])),
                          'router_scores_s_per_update': acc.get('scores', 0.) / UPDATES,
                          'router_expand_s_per_update': acc.get('expand', 0.) / UPDATES}
            print(focus, out[focus], flush=True)
    finally:
        RT.Router.scores, RT.Router.expand = scores0, expand0
    (C.OUT / 'routed_profile.json').write_text(json.dumps(out, indent=1) + '\n')


if __name__ == '__main__':
    main()
