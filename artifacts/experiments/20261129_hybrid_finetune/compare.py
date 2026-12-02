"""Paired hybrid vs T3 summary on the original matched DEV requests."""

import importlib
import json
from pathlib import Path
import sys

import numpy as np


T3 = importlib.import_module('artifacts.experiments.20261128_t3_finetune.t3')
HERE = Path(__file__).resolve().parent


def compare(label):
    hybrid_file = HERE / 'run' / f'eval_{label}.npz'
    t3_file = T3.HERE / 'run' / f'eval_{label}.npz'
    with np.load(hybrid_file) as hybrid, np.load(t3_file) as t3:
        for key in t3.files:
            if key in ('ep', 'ts') or key.startswith('count_'):
                np.testing.assert_array_equal(hybrid[key], t3[key], err_msg=key)
        ep = hybrid['ep']
        draws = np.random.default_rng(21128).integers(1 << 30, size=(T3.CFG['eval']['bootstrap'], len(np.unique(ep))))
        kinds = [key.removeprefix('memory/') for key in t3.files if key.startswith('memory/')]
        result = {'label': label, 'requests': len(ep), 'episodes': len(np.unique(ep)),
                  'hybrid_vs_t3': {k: T3.paired(hybrid[f'memory/{k}'], t3[f'memory/{k}'], ep, draws)
                                   for k in kinds},
                  'hybrid_vs_own_empty': {k: T3.paired(hybrid[f'memory/{k}'], hybrid[f'empty/{k}'], ep, draws)
                                          for k in kinds}}
    (HERE / 'run' / f'compare_{label}.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    compare(sys.argv[1])
