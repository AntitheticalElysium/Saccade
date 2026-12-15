"""Post-hoc saved-output audit and exact analytical controls; no world inference."""
import os
os.environ.setdefault('JAX_PLATFORMS', 'cpu')
import importlib, json, math
from pathlib import Path
import numpy as np
import torch
from scipy.special import ndtr, expit, logit
from scipy.stats import pearsonr

R = importlib.import_module('artifacts.experiments.20261106_determinant_routes.routes')
HERE = Path(__file__).resolve().parent

def corr(a, b):
    return float(pearsonr(a, b).statistic) if np.std(a) > 1e-12 and np.std(b) > 1e-12 else None

def saved_check():
    run = torch.load(R.HERE / 'readings/run.pt', map_location='cpu', weights_only=False)
    out, allf, ally, alle = {}, [], [], []
    for kind in R.KINDS:
        rows = [r for r in run['pairs'] if r['kind'] == kind]
        F = np.array([r['f'] for r in rows])
        if kind in R.SLOT:
            Y = np.array([[(x['slot'] == r['truth']['count'][1] + 1).mean() for x in r['gen']] for r in rows])
            F = 1 - F
        else:
            Y = np.array([[(x['asleep'] < .5).mean() for x in r['gen']] for r in rows])
        residual_f, residual_y = F - F.mean(0), Y - Y.mean(0)
        out[kind] = {'pairs': len(rows), 'r': corr(F.ravel(), Y.ravel()),
                     'r_after_removing_cell_mean': corr(residual_f.ravel(), residual_y.ravel()),
                     'mae': float(abs(F - Y).mean()), 'f_range': [float(F.min()), float(F.max())],
                     'f_outside_0_1': float(((F < 0) | (F > 1)).mean()),
                     'f_cell_means': F.mean(0).tolist(), 'event_cell_means': Y.mean(0).tolist(),
                     'r_per_cell': [corr(F[:, i], Y[:, i]) for i in range(4)]}
        allf.extend(F.ravel()); ally.extend(Y.ravel())
        alle.extend([(kind, i) for _ in rows for i in range(4)])
    fa, ya = np.asarray(allf), np.asarray(ally)
    fr, yr = fa.copy(), ya.copy()
    for group in set(alle):
        ix = np.array([g == group for g in alle]); fr[ix] -= fa[ix].mean(); yr[ix] -= ya[ix].mean()
    return {'by_kind': out, 'all_points': len(fa), 'pooled_r': corr(fa, ya),
            'r_after_removing_kind_cell_means': corr(fr, yr),
            'production_seed': 'j, batch 8', 'separate_first_call_seed': 'j+1, batch 1',
            'same_trajectory': False}

def mixture_counterexample():
    # Exact denoiser of a two-atom conditional distribution: target -a or +a, P(+a | context)=q.
    # Probability-flow Euler integration with an almost-noise initial marginal (sigma=80 >> a=1).
    rng = np.random.default_rng(110607)
    z = rng.standard_normal(100000)
    q, a, start, n = .1, 1., 80., 1024
    sig = np.geomspace(start, .002, n).tolist() + [0.]
    x = start * z
    f0 = expit(logit(q) + 2 * a * x / start ** 2)
    for s, sn in zip(sig[:-1], sig[1:]):
        p = expit(logit(q) + 2 * a * x / s ** 2)
        den = a * (2 * p - 1)
        x = x + (sn - s) * (x - den) / s
    event = x > 0
    # Final branches are monotonically selected by z even though the condition's .1 probability is respected.
    from sklearn.metrics import roc_auc_score
    return {'conditional_true_probability': q, 'generated_probability': float(event.mean()),
            'initial_noise_branch_auc': float(roc_auc_score(event, z)),
            'first_estimate_probability_quantiles': np.quantile(f0, [.01, .5, .99]).tolist(),
            'interpretation': 'A correct conditional diffusion field can have near-constant first means and noise-selected final branches.'}

def main():
    torch.set_num_threads(2)
    cfg = torch.load(R.TR.ROOT / R.CV.CKPT, map_location='cpu', weights_only=False)['cfg']
    sd = cfg['edm']['train_sigma']; sampler = cfg['edm']['sampler']
    tail = lambda v: float(ndtr(-(math.log(v) - sd['lognormal_loc']) / sd['lognormal_scale']))
    res = {'saved': saved_check(), 'train_sigma_tail': {str(v): tail(v) for v in (5, 5 * 1.0625, 10, 20)},
           'first_actual_sigma_at_16': sampler['sigma_max'] * (1 + min(sampler['s_churn']/16, math.sqrt(2)-1)),
           'first_euler_estimate_weight_16': float(1-(5**(1/7)+(1/15)*(.002**(1/7)-5**(1/7)))**7/(5*1.0625)),
           'pairwise_gaussian_discrimination': {str(s): float(ndtr(29/(2*s))) for s in (5, 5.3125, 10, 20)},
           'exact_conditional_diffusion_counterexample': mixture_counterexample()}
    (HERE / 'CPU.json').write_text(json.dumps(res, indent=2, allow_nan=False) + '\n')
    print(json.dumps(res, indent=2), flush=True)

if __name__ == '__main__': main()
