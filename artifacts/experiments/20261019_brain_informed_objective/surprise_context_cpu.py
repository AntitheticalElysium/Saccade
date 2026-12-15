"""Registered generic Bayesian diagnostic, not training or a PI experiment."""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
import datetime
import hashlib
import itertools
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ALPHA = np.array([.08, .02])
BETA = np.array([.02, .08])
N = 8192
T = 160
SEED = 2026101907
CONTEXTS = (1, 15, 63, 159)


def posterior(history):
    """Joint posterior over context and latest hidden bit, using past only."""
    p = np.full((len(history), 2, 2), .25)
    for obs in history.T:
        p = (1 - ALPHA[None, :, None]) * p + ALPHA[None, :, None] * p[..., ::-1]
        match = obs[:, None, None] == np.arange(2)[None, None, :]
        p *= np.where(match, 1 - BETA[None, :, None], BETA[None, :, None])
        p /= p.sum((1, 2), keepdims=True)
    return p


def future(p):
    after = (1 - ALPHA[None, :, None]) * p + ALPHA[None, :, None] * p[..., ::-1]
    hidden = after[..., 1].sum(1)
    visible = (BETA[None] * after[..., 0] + (1 - BETA[None]) * after[..., 1]).sum(1)
    return hidden, visible


def enumeration_check():
    # Independently enumerate all hidden paths for all observed length-three histories.
    biggest = 0.
    for obs in itertools.product((0, 1), repeat=3):
        brute = np.zeros((2, 2))
        for r in (0, 1):
            for states in itertools.product((0, 1), repeat=3):
                prob = .25
                for j, (s, x) in enumerate(zip(states, obs)):
                    if j:
                        prob *= ALPHA[r] if s != states[j - 1] else 1 - ALPHA[r]
                    prob *= 1 - BETA[r] if s == x else BETA[r]
                brute[r, states[-1]] += prob
        brute /= brute.sum()
        biggest = max(biggest, float(np.max(np.abs(brute - posterior(np.array([obs]))[0]))))
    assert biggest < 1e-12
    return biggest


def bootstrap(a):
    rng = np.random.default_rng(SEED + 1)
    values = []
    for _ in range(40):
        ix = rng.integers(len(a), size=(50, len(a)))
        values.extend(a[ix].mean(1).tolist())
    return dict(mean=float(a.mean()), low=float(np.quantile(values, .025)),
                high=float(np.quantile(values, .975)), episode_bootstraps=2000)


def scores(p, truth):
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return {'Brier': (p - truth) ** 2,
            'log_loss_nats': -(truth * np.log(p) + (1 - truth) * np.log1p(-p))}


def main():
    checks = {'enumerated_posterior_maxabs': enumeration_check()}
    surprise = ALPHA * (1 - BETA) + (1 - ALPHA) * BETA
    state_after = ALPHA * (1 - BETA) / surprise
    next_hidden = ALPHA + (1 - 2 * ALPHA) * state_after
    next_observed = BETA + (1 - 2 * BETA) * next_hidden
    assert abs(surprise[0] - surprise[1]) < 1e-12
    exact = dict(known_previous_state=0, surprising_observation=1,
                 surprise_probability=surprise.tolist(), posterior_state_one=state_after.tolist(),
                 next_observation_one=next_observed.tolist(),
                 unavoidable_worst_context_forecast_error=float(abs(np.diff(next_observed)[0]) / 2))

    rng = np.random.default_rng(SEED)
    regime = rng.integers(2, size=N)
    hidden = np.empty((N, T), dtype=np.int8)
    hidden[:, 0] = rng.integers(2, size=N)
    for j in range(1, T):
        hidden[:, j] = hidden[:, j - 1] ^ (rng.random(N) < ALPHA[regime])
    observed = hidden ^ (rng.random((N, T)) < BETA[regime, None])
    truth = {'hidden': hidden[:, -1], 'observation': observed[:, -1]}
    forecasts = {}
    errors = {}
    rows = {}
    for k in CONTEXTS:
        p = posterior(observed[:, T - 1 - k:T - 1])
        regime_prob = p[:, 1].sum(1)
        selected = p[np.arange(N), regime]
        selected /= selected.sum(1, keepdims=True)
        oracle = np.zeros_like(p)
        oracle[np.arange(N), regime] = selected
        forecasts[str(k)] = {'mixture': future(p), 'known_regime': future(oracle)}
        row = {'regime_accuracy': float(((regime_prob > .5) == regime).mean()),
               'regime_Brier': float(((regime_prob - regime) ** 2).mean()), 'predictions': {}}
        for arm, pair in forecasts[str(k)].items():
            row['predictions'][arm] = {}
            for index, target in enumerate(('hidden', 'observation')):
                err = scores(pair[index], truth[target])
                errors[k, arm, target] = err
                row['predictions'][arm][target] = {metric: bootstrap(v) for metric, v in err.items()}
        rows[str(k)] = row
    contrasts = {}
    for k in CONTEXTS:
        for target in ('hidden', 'observation'):
            contrasts[f'context{k}_minus_context1_{target}'] = {
                metric: bootstrap(errors[k, 'mixture', target][metric] - errors[1, 'mixture', target][metric])
                for metric in ('Brier', 'log_loss_nats')}
            contrasts[f'mixture_minus_known_regime_context{k}_{target}'] = {
                metric: bootstrap(errors[k, 'mixture', target][metric] - errors[k, 'known_regime', target][metric])
                for metric in ('Brier', 'log_loss_nats')}
    arrays = {'regime': regime, 'hidden': hidden, 'observed': observed}
    for k, arms in forecasts.items():
        for arm, pair in arms.items():
            for target, pred in zip(('hidden', 'observation'), pair):
                arrays[f'{k}_{arm}_{target}'] = pred
    data = HERE / 'surprise_context_arrays.npz'
    np.savez_compressed(data, **arrays)
    identity = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    result = dict(complete=True, kind='generic_known_model_exact_inference_not_neural_training',
                  timestamp=datetime.datetime.now(datetime.timezone.utc).isoformat(), seed=SEED,
                  independent_episodes=N, observations_per_episode=T,
                  no_fitting=True, no_Craftax_data=True, parameters=dict(flip=ALPHA.tolist(), noise=BETA.tolist()),
                  checks=checks, exact=exact, context_results=rows, contrasts=contrasts,
                  fair_coin={'Brier': .25, 'log_loss_nats': float(np.log(2))},
                  source_sha256={str(p.relative_to(HERE)): identity(p)
                                 for p in (Path(__file__), HERE / 'PLAN.md', data)})
    (HERE / 'surprise_context_results.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({'exact': exact, 'context_results': {
        k: {'regime_accuracy': r['regime_accuracy'], 'observation_Brier': r['predictions']['mixture']['observation']['Brier'],
            'hidden_Brier': r['predictions']['mixture']['hidden']['Brier']} for k, r in rows.items()}}), flush=True)


if __name__ == '__main__':
    main()
