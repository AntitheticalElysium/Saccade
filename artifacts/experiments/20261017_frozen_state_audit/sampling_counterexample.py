"""Sampler-only CPU falsifier: correct marginals need not give coherent samples.

AST-extract the existing step function; no encoder/checkpoint/model training.
The toy candidates are two perfectly valid alternatives for one object's
location, with exact .5/.5 marginal probabilities at the two possible cells.
"""
import ast
import hashlib
import json
import os
from pathlib import Path

os.environ['CUDA_VISIBLE_DEVICES'] = ''
import torch

ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / 'artifacts/experiments/20261016_spatial_encoder/tierb_eval.py'
OUT = ROOT / 'artifacts/eda/frozen_state_audit_v1/sampling_counterexample.json'


class ToyCandidates:
    def __call__(self, prev, cur, acts):
        # Global alternative 0 puts the object left; alternative 1 puts it right.
        cand = torch.tensor([[[1.], [0.]], [[0.], [1.]]]).expand(len(prev), -1, -1, -1)
        return cand, torch.zeros(len(prev), 2, 2)


def main():
    torch.set_num_threads(2)
    tree = ast.parse(SOURCE.read_text())
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'step')
    ns = {'torch': torch, 'DEV': 'cpu'}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(SOURCE), 'exec'), ns)
    n = 10000
    x = torch.zeros(n, 2, 1)
    expected, sampled, _, _ = ns['step'](ToyCandidates(), x, x, torch.zeros(n, dtype=torch.long),
                                       torch.Generator().manual_seed(20261017))
    count = sampled.sum((1, 2)).long()
    result = {
        'device': 'cpu', 'synthetic_only': True, 'samples': n,
        'expected_presence': expected[0, :, 0].tolist(),
        'sampled_counts': {str(i): int((count == i).sum()) for i in (0, 1, 2)},
        'invalid_count_fraction': float((count != 1).float().mean()),
        'exact_invalid_probability_for_this_toy': .5,
        'interpretation': 'Correct per-cell marginals and valid candidate alternatives do not establish joint coherence when the existing sampler draws heads independently per patch. This is not a measured defect rate of any trained checkpoint.',
        'sources_sha256': {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                           for p in (SOURCE, Path(__file__).resolve())},
    }
    OUT.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
