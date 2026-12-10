"""CPU-only linear algebra for R58's saved patch projectors; no data adaptation.

Reads immutable 2k/10k checkpoints and reports affine conditioning, BN buffer and
parameter ranges, and a GELU-bypassed matrix control. Weights alone do not reveal
GELU saturation on real frames or prove information loss/recoverability.
"""
import hashlib
import json
import os
from pathlib import Path

os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ.setdefault('OMP_NUM_THREADS', '2')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '2')
import torch

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / 'artifacts/eda/spatial_bn_audit_v1/projector_weights.json'
PATHS = {
    'stage1_mop_sig_2k': ROOT / 'artifacts/eda/spatial_encoder_v1/mop_sig_s1/step-002000.pt',
    'stage2_mop_sig_s1_2k': ROOT / 'artifacts/eda/spatial_encoder_v1/stage2_mop_sig_s1/step-002000.pt',
    'stage2_mop_sig_s1_10k': ROOT / 'artifacts/eda/spatial_encoder_v1/stage2_mop_sig_s1/step-010000.pt',
}
EPS = 1e-5


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def summary(x):
    x = x.detach().cpu().double().flatten()
    return {
        'count': x.numel(), 'mean': float(x.mean()), 'std_population': float(x.std(unbiased=False)),
        'rms': float(x.square().mean().sqrt()),
        'quantiles': {str(q): float(x.quantile(q)) for q in (0., .01, .05, .25, .5, .75, .95, .99, 1.)},
        'abs_below_1e-8': int((x.abs() < 1e-8).sum()),
    }


def matrix_summary(x):
    x = x.double()
    s = torch.linalg.svdvals(x)
    relative = s / s[0]
    p = s / s.sum()
    return {
        'shape': list(x.shape), 'rank_default_float64': int(torch.linalg.matrix_rank(x)),
        'singular_max': float(s[0]), 'singular_min': float(s[-1]),
        'condition_2': float(s[0] / s[-1]),
        'effective_rank_singular_entropy': float((-(p * p.clamp_min(1e-300).log()).sum()).exp()),
        'stable_rank': float(s.square().sum() / s[0].square()),
        'relative_singular_below_1e-2': int((relative < 1e-2).sum()),
        'relative_singular_below_1e-3': int((relative < 1e-3).sum()),
        'singular_values': s.tolist(),
    }


def inspect(sd):
    sd = {key: value.detach().cpu().double() for key, value in sd.items()}
    w1, b1, w2, b2 = sd['0.weight'], sd['0.bias'], sd['3.weight'], sd['3.bias']
    gamma, beta = sd['1.weight'], sd['1.bias']
    mean, var = sd['1.running_mean'], sd['1.running_var']
    scale = gamma / (var + EPS).sqrt()
    # Eval BN is exactly affine: u=A*t+c. GELU is NOT folded through.
    affine = scale[:, None] * w1
    offset = scale * (b1 - mean) + beta
    bypass = w2 @ affine
    return {
        'bn_epsilon': EPS, 'num_batches_tracked': int(sd['1.num_batches_tracked']),
        'bn_gamma': summary(gamma), 'bn_beta': summary(beta),
        'bn_running_mean': summary(mean), 'bn_running_variance': summary(var),
        'bn_running_std': summary(var.sqrt()), 'bn_effective_scale': summary(scale),
        'bn_effective_abs_scale': summary(scale.abs()),
        'bn_scale_nonzero_all': bool((scale != 0).all()),
        'bn_positive_running_variance_all': bool((var > 0).all()),
        'linear1_bias': summary(b1), 'linear2_bias': summary(b2),
        'folded_pre_gelu_offset': summary(offset),
        'linear1': matrix_summary(w1),
        'linear1_after_eval_bn_affine': matrix_summary(affine),
        'linear2': matrix_summary(w2),
        'gelu_bypassed_composite_W2_BNscale_W1': matrix_summary(bypass),
        'linear1_row_norm': summary(w1.norm(dim=1)),
        'folded_affine_row_norm': summary(affine.norm(dim=1)),
        'linear2_column_norm': summary(w2.norm(dim=0)),
        'bn_gamma_abs_below_0.01': int((gamma.abs() < .01).sum()),
        'bn_gamma_abs_below_0.1': int((gamma.abs() < .1).sum()),
        'bn_gamma_negative_count': int((gamma < 0).sum()),
        'interpretation_limits': [
            'Linear1 full column rank implies an injective affine map of its 192-d input, not new task information.',
            'Nonzero BN gamma with positive variance makes eval BN affine-invertible in hidden space.',
            'The GELU-bypassed composite is a separating affine control, not the actual nonlinear projector.',
            'Actual GELU saturation, local Jacobian conditioning, and decoding require empirical feature distributions.',
            'GELU is nonmonotone on its negative branch; theoretical noninjectivity does not establish information loss on the feature manifold.',
            'LayerNorm substitution would change the learned interface and require a new matched training control.',
        ],
    }


def main():
    torch.set_num_threads(2)
    result = {'device': 'cpu', 'threads': torch.get_num_threads(), 'no_features_extracted': True,
              'sources': {str(path.relative_to(ROOT)): sha256(path) for path in
                          (Path(__file__), ROOT / 'd4mj/lewm.py', ROOT / 'd4mj/recipes/lewm_mamba_raw.json')},
              'checkpoints': {}, 'parameter_changes': {}}
    projectors = {}
    for name, path in PATHS.items():
        ck = torch.load(path, map_location='cpu', weights_only=False, mmap=True)
        sd = ck['patch_proj']
        result['checkpoints'][name] = {'path': str(path.relative_to(ROOT)), 'sha256': sha256(path),
                                       'update': ck['update'], 'seed': ck['seed'], **inspect(sd)}
        projectors[name] = {key: value.detach().cpu().double().clone() for key, value in sd.items()}
        print(json.dumps({'checkpoint': name,
                          'linear1_condition': result['checkpoints'][name]['linear1']['condition_2'],
                          'linear1_bn_condition': result['checkpoints'][name]['linear1_after_eval_bn_affine']['condition_2'],
                          'bypassed_composite_condition': result['checkpoints'][name]['gelu_bypassed_composite_W2_BNscale_W1']['condition_2']}), flush=True)
        del ck
    pairs = [('stage1_mop_sig_2k', 'stage2_mop_sig_s1_2k'),
             ('stage2_mop_sig_s1_2k', 'stage2_mop_sig_s1_10k')]
    for left, right in pairs:
        changes = {}
        for key, x in projectors[left].items():
            delta = projectors[right][key] - x
            changes[key] = {'max_abs': float(delta.abs().max()),
                            'rms': float(delta.square().mean().sqrt()),
                            'relative_norm': float(delta.norm() / x.norm().clamp_min(1e-30))}
        result['parameter_changes'][left + '__to__' + right] = changes
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2) + '\n')
    print(str(OUT), flush=True)


if __name__ == '__main__':
    main()
